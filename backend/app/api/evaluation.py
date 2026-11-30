from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from app.models.schemas import AblationRunRequest, DepthLevel, GenerationConfig
from app.pipeline.stage2_fusion.engine import (
    run_naive_concatenation_baseline,
    run_stage2_fusion,
)
from app.pipeline.stage3_knowledge.graph_builder import build_knowledge_graph
from app.pipeline.stage4_agents.critic import (
    compute_dag_prerequisite_violation_rate,
    verify_and_guard_turns,
)
from app.pipeline.stage4_agents.planner import plan_podcast_episode
from app.pipeline.stage4_agents.writer import write_chapter_dialogue
from app.services.llm_client import LLMConfigurationError, qwen_client
from app.storage.db import db
from app.storage.vector_store import vector_store

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/dashboard")
async def get_evaluation_dashboard() -> dict:
    """
    Aggregates quantitative evaluation metrics across all saved episodes and
    ablation studies for the Evaluation Dashboard UI.
    """
    episodes = db.list_episodes()
    ablations = db.list_ablation_runs()

    if episodes:
        avg_g = round(
            sum(e.metrics.mean_groundedness_score for e in episodes) / len(episodes), 4
        )
        avg_comp = round(
            sum(e.metrics.compression_ratio for e in episodes) / len(episodes), 4
        )
        avg_mci = round(
            sum(e.metrics.modality_coverage_index for e in episodes) / len(episodes), 4
        )
        avg_ucr = round(
            sum(e.metrics.unsupported_claim_rate for e in episodes) / len(episodes), 4
        )
        avg_dag_viol = round(
            sum(e.metrics.dag_prerequisite_violation_rate for e in episodes) / len(episodes), 4
        )
        total_regens = sum(e.metrics.total_regenerations for e in episodes)
    else:
        avg_g = avg_comp = avg_mci = avg_ucr = avg_dag_viol = 0.0
        total_regens = 0

    return {
        "summary": {
            "total_episodes": len(episodes),
            "mean_groundedness_score": avg_g,
            "mean_compression_ratio": avg_comp,
            "mean_modality_coverage_index": avg_mci,
            "mean_unsupported_claim_rate": avg_ucr,
            "mean_dag_violation_rate": avg_dag_viol,
            "total_critic_regenerations": total_regens,
        },
        "episodes": [
            {
                "episode_id": e.episode_id,
                "course_id": e.course_id,
                "title": e.title,
                "language": e.language.value,
                "depth": e.depth.value,
                "total_duration": e.total_duration,
                "created_at": e.created_at,
                "metrics": e.metrics.model_dump(),
            }
            for e in episodes
        ],
        "ablations": ablations,
    }


@router.post("/ablations/run")
async def run_course_ablations(req: AblationRunRequest) -> Dict[str, Any]:
    """
    Executes reproducible ablations on a course:
      1. Naive Concatenation vs. Stage 2 Semantic Fusion (local BGE-M3 + NLI, no LLM needed)
      2. Without Critic vs. With Critic Guardrail (requires configured Qwen LLM)
      3. Source-Order vs. Stage 3 DAG Planner (requires configured Qwen LLM)
    """
    course = db.get_course(req.course_id)
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    units = db.get_extracted_units(req.course_id)
    if not units:
        raise HTTPException(status_code=400, detail="Course has no Stage 1 extracted units.")

    run_id = f"abl_{uuid.uuid4().hex[:10]}"
    results: Dict[str, Any] = {
        "run_id": run_id,
        "course_id": req.course_id,
        "course_title": course.title,
        "language": req.language.value,
        "ablations": {},
    }

    # Ablation 1: Naive Concatenation vs Stage 2 Semantic Fusion
    clusters, centroids, fusion_m = run_stage2_fusion(req.course_id, units, detect_contradictions=True)
    if req.run_fusion_ablation:
        _, naive_m = run_naive_concatenation_baseline(req.course_id, units)
        results["ablations"]["fusion_vs_naive"] = {
            "naive_concatenation": naive_m.model_dump(),
            "stage2_semantic_fusion": fusion_m.model_dump(),
            "token_reduction_pct": round(fusion_m.compression_ratio * 100, 2),
            "unit_reduction": naive_m.fused_cluster_count - fusion_m.fused_cluster_count,
        }

    vector_store.index_clusters(req.course_id, clusters, embeddings=centroids)

    # Ablations 2 & 3 require real Qwen LLM inference
    if (req.run_critic_ablation or req.run_dag_ablation) and qwen_client.is_llm_configured():
        try:
            kg = await build_knowledge_graph(req.course_id, course.title, clusters)
            clusters_by_id = {c.cluster_id: c for c in clusters}

            if req.run_dag_ablation:
                plan_raw = await plan_podcast_episode(
                    kg, req.language, DepthLevel.OVERVIEW, 2.5, enable_dag_ordering=False
                )
                plan_dag = await plan_podcast_episode(
                    kg, req.language, DepthLevel.OVERVIEW, 2.5, enable_dag_ordering=True
                )
                turns_raw = []
                for ch in plan_raw.chapters[:2]:
                    turns_raw.extend(await write_chapter_dialogue(plan_raw, ch, kg, clusters_by_id))
                turns_dag = []
                for ch in plan_dag.chapters[:2]:
                    turns_dag.extend(await write_chapter_dialogue(plan_dag, ch, kg, clusters_by_id))

                results["ablations"]["dag_vs_unordered"] = {
                    "unordered_violation_rate": compute_dag_prerequisite_violation_rate(turns_raw, kg),
                    "dag_planner_violation_rate": compute_dag_prerequisite_violation_rate(turns_dag, kg),
                    "dag_cycles_broken": kg.cycles_broken,
                }
            else:
                plan_dag = await plan_podcast_episode(
                    kg, req.language, DepthLevel.OVERVIEW, 2.5, enable_dag_ordering=True
                )
                turns_dag = await write_chapter_dialogue(plan_dag, plan_dag.chapters[0], kg, clusters_by_id)

            if req.run_critic_ablation and turns_dag:
                no_critic = await verify_and_guard_turns(
                    req.course_id,
                    [t.model_copy(deep=True) for t in turns_dag],
                    kg,
                    clusters_by_id,
                    req.language,
                    enable_regeneration=False,
                )
                with_critic = await verify_and_guard_turns(
                    req.course_id,
                    [t.model_copy(deep=True) for t in turns_dag],
                    kg,
                    clusters_by_id,
                    req.language,
                    enable_regeneration=True,
                )

                def _agg(ts):
                    g = round(sum(t.groundedness_score for t in ts) / max(len(ts), 1), 4)
                    claims = [cv for t in ts for cv in t.claim_verifications]
                    ucr = round(
                        sum(1 for c in claims if c.combined_score < 0.65) / max(len(claims), 1), 4
                    ) if claims else 0.0
                    return {
                        "mean_groundedness": g,
                        "unsupported_claim_rate": ucr,
                        "regenerations": sum(t.regeneration_attempts for t in ts),
                    }

                results["ablations"]["critic_vs_no_critic"] = {
                    "without_critic": _agg(no_critic),
                    "with_critic": _agg(with_critic),
                }
        except LLMConfigurationError as exc:
            results["ablations"]["llm_note"] = str(exc)

    db.save_ablation_run(run_id, req.course_id, results)
    return results
