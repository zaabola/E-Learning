from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List

from app.models.schemas import (
    EpisodeManifest,
    GenerationConfig,
    PipelineProgressEvent,
    VerifiedDialogueTurn,
)
from app.pipeline.stage1_perception.dispatcher import run_stage1_for_source
from app.pipeline.stage2_fusion.engine import (
    run_naive_concatenation_baseline,
    run_stage2_fusion,
)
from app.pipeline.stage3_knowledge.graph_builder import build_knowledge_graph
from app.pipeline.stage4_agents.critic import verify_and_guard_turns
from app.pipeline.stage4_agents.planner import plan_podcast_episode
from app.pipeline.stage4_agents.writer import write_chapter_dialogue
from app.pipeline.stage5_tts.synthesizer import synthesize_episode_turns
from app.pipeline.stage6_sync.manifest import build_episode_manifest
from app.services.job_manager import job_manager
from app.services.model_lifecycle import model_lifecycle
from app.storage.db import db
from app.storage.vector_store import vector_store

logger = logging.getLogger(__name__)


async def run_full_pipeline(
    job_id: str,
    course_id: str,
    config: GenerationConfig,
    save_episode: bool = True,
) -> EpisodeManifest:
    """
    Executes the complete 6-stage EduCast AI Multimodal Agentic Pipeline
    with real-time SSE progress events and sequential model memory management.
    """
    stage_timings: Dict[str, float] = {}

    def emit(stage: int, name: str, status: str, pct: float, msg: str, episode_id: str | None = None, details: dict | None = None) -> None:
        job_manager.emit(
            PipelineProgressEvent(
                job_id=job_id,
                course_id=course_id,
                stage=stage,
                stage_name=name,
                status=status,  # type: ignore[arg-type]
                progress_pct=pct,
                message=msg,
                episode_id=episode_id,
                details=details or {},
            )
        )

    try:
        course = db.get_course(course_id)
        if not course:
            raise ValueError(f"Course '{course_id}' not found")
        if not course.sources:
            raise ValueError("Please upload at least one learning material or note before generating.")

        # ------------------------------------------------------------------
        # STAGE 1: Modality-Specific Perception & Extraction
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        emit(1, "Stage 1: Multimodal Perception", "running", 8.0, "Inspecting and extracting multimodal sources...")

        existing_units = db.get_extracted_units(course_id)
        extracted_source_ids = {u.provenance.source_id for u in existing_units}

        for src in course.sources:
            if src.source_id in extracted_source_ids:
                continue
            emit(1, "Stage 1: Multimodal Perception", "running", 12.0, f"Extracting {src.filename} ({src.modality.value})...")
            units = await run_stage1_for_source(
                course_id=course_id,
                source_id=src.source_id,
                file_path=Path(src.file_path),
                source_file=src.filename,
                modality=src.modality,
            )
            db.save_extracted_units(course_id, src.source_id, units)

        all_units = db.get_extracted_units(course_id)
        if not all_units:
            raise ValueError("No extractable content was produced by Stage 1 perception.")
        model_lifecycle.release()
        stage_timings["stage1_perception"] = round(time.perf_counter() - t0, 2)
        emit(
            1,
            "Stage 1: Multimodal Perception",
            "completed",
            18.0,
            f"Extracted {len(all_units)} provenance-linked units across {len(course.sources)} sources.",
            details={"unit_count": len(all_units)},
        )

        # ------------------------------------------------------------------
        # STAGE 2: Cross-Modal Semantic Alignment & Fusion Engine
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        emit(2, "Stage 2: Semantic Fusion Engine", "running", 24.0, "Running BGE-M3 embeddings, cross-modal alignment & deduplication...")

        stage2_reused = False
        cached_fusion = db.get_fusion_output(course_id) if config.enable_fusion else None
        if cached_fusion and cached_fusion[1].raw_unit_count == len(all_units):
            clusters, fusion_metrics = cached_fusion
            stage2_reused = True
            stage2_msg = (
                f"Reused cached Stage 2 fusion clusters (0 new units; "
                f"{fusion_metrics.fused_cluster_count} clusters)."
            )
        elif config.enable_fusion:
            clusters, centroids, fusion_metrics = run_stage2_fusion(
                course_id=course_id,
                units=all_units,
                detect_contradictions=True,
            )
            vector_store.index_clusters(course_id, clusters, embeddings=centroids)
            db.save_fusion_output(course_id, clusters, fusion_metrics)
            stage2_msg = (
                f"Fused {fusion_metrics.raw_unit_count} units -> {fusion_metrics.fused_cluster_count} clusters "
                f"(compression={fusion_metrics.compression_ratio * 100:.1f}%, alignments={fusion_metrics.cross_modal_alignments}, "
                f"contradictions={fusion_metrics.contradictions_flagged})."
            )
        else:
            clusters, fusion_metrics = run_naive_concatenation_baseline(course_id, all_units)
            vector_store.index_clusters(course_id, clusters)
            db.save_fusion_output(course_id, clusters, fusion_metrics)
            stage2_msg = (
                f"Naive concatenation baseline ({fusion_metrics.raw_unit_count} units -> "
                f"{fusion_metrics.fused_cluster_count} clusters)."
            )

        model_lifecycle.release()
        stage_timings["stage2_fusion"] = round(time.perf_counter() - t0, 2)
        emit(
            2,
            "Stage 2: Semantic Fusion Engine",
            "completed",
            36.0,
            stage2_msg,
            details=fusion_metrics.model_dump(),
        )

        # ------------------------------------------------------------------
        # STAGE 3: Structured Educational Knowledge Graph (DAG)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        emit(3, "Stage 3: Educational Knowledge Graph", "running", 42.0, "Building concept DAG, formulas, examples & prerequisites...")

        cached_kg = db.get_knowledge_graph(course_id) if (stage2_reused and not config.focus_prompt) else None
        if cached_kg and len(cached_kg.concepts) >= 3:
            kg = cached_kg
            stage3_msg = f"Reused cached Knowledge Graph DAG ({len(kg.concepts)} concepts, {len(kg.edges)} edges)."
        else:
            kg = await build_knowledge_graph(
                course_id=course_id,
                course_title=course.title,
                clusters=clusters,
                focus_prompt=config.focus_prompt,
            )
            db.save_knowledge_graph(kg)
            stage3_msg = f"Constructed DAG with {len(kg.concepts)} concepts and {len(kg.edges)} prerequisite edges."

        stage_timings["stage3_knowledge_graph"] = round(time.perf_counter() - t0, 2)
        emit(
            3,
            "Stage 3: Educational Knowledge Graph",
            "completed",
            52.0,
            stage3_msg,
            details={"concepts": len(kg.concepts), "edges": len(kg.edges), "cycles_broken": kg.cycles_broken},
        )

        # ------------------------------------------------------------------
        # STAGE 4: Agentic Script Generation & Hallucination Guardrail
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        emit(4, "Stage 4: Agentic Script & Critic", "running", 58.0, "Planner Agent sequencing chapters pedagogically...")

        plan = await plan_podcast_episode(
            kg=kg,
            language=config.language,
            depth=config.depth,
            target_duration_min=config.target_duration_min,
            focus_prompt=config.focus_prompt,
            enable_dag_ordering=config.enable_dag_planner,
        )

        clusters_by_id = {c.cluster_id: c for c in clusters}
        draft_turns: List[VerifiedDialogueTurn] = []
        prior_summary = ""
        total_plan_turns = max(sum(ch.target_turns for ch in plan.chapters), 1)
        total_plan_words = max(sum(ch.target_words for ch in plan.chapters), 1)

        for idx, ch in enumerate(plan.chapters):
            pct = 60.0 + (idx / max(len(plan.chapters), 1)) * 12.0
            emit(
                4,
                "Stage 4: Agentic Script & Critic",
                "running",
                round(pct, 1),
                f"Dialogue Writer crafting Chapter {ch.chapter_index}/{len(plan.chapters)}: {ch.title}...",
            )

            def _round_cb(ch_turns_n: int, ch_target_n: int, ch_words: int, ch_target_w: int) -> None:
                so_far_turns = len(draft_turns) + ch_turns_n
                so_far_words = sum(len(t.text.split()) for t in draft_turns) + ch_words
                est_min = round(so_far_words / 145.0, 1)
                sub_pct = 60.0 + min(1.0, so_far_turns / total_plan_turns) * 13.0
                emit(
                    4,
                    "Stage 4: Agentic Script & Critic",
                    "running",
                    round(sub_pct, 1),
                    f"Chapter {ch.chapter_index}/{len(plan.chapters)} — {so_far_turns}/{total_plan_turns} turns "
                    f"(~{est_min} / {config.target_duration_min:.1f} min)...",
                )

            ch_turns = await write_chapter_dialogue(
                plan=plan,
                chapter=ch,
                kg=kg,
                clusters_by_id=clusters_by_id,
                prior_summary=prior_summary,
                all_course_clusters=clusters,
                on_round_progress=_round_cb,
            )
            draft_turns.extend(ch_turns)
            if ch_turns:
                prior_summary = f"Just completed '{ch.title}' ending with: {ch_turns[-1].text[:180]}"

        emit(4, "Stage 4: Agentic Script & Critic", "running", 74.0, f"Critic Agent verifying {len(draft_turns)} turns via NLI + BGE-M3 + symbolic fidelity...")
        verified_turns = await verify_and_guard_turns(
            course_id=course_id,
            turns=draft_turns,
            kg=kg,
            clusters_by_id=clusters_by_id,
            language=config.language,
            enable_regeneration=config.enable_critic,
        )
        model_lifecycle.release()
        stage_timings["stage4_agents_critic"] = round(time.perf_counter() - t0, 2)
        avg_g = sum(t.groundedness_score for t in verified_turns) / max(len(verified_turns), 1)
        emit(
            4,
            "Stage 4: Agentic Script & Critic",
            "completed",
            80.0,
            f"Verified {len(verified_turns)} dialogue turns (mean groundedness={avg_g:.2f}).",
            details={"turn_count": len(verified_turns), "mean_groundedness": round(avg_g, 4)},
        )

        # ------------------------------------------------------------------
        # STAGE 5: Multilingual Expressive Speech Synthesis
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        episode_id = f"ep_{uuid.uuid4().hex[:10]}"
        emit(5, "Stage 5: Multilingual Speech Synthesis", "running", 84.0, f"Synthesizing expressive {config.language.value.upper()} voices for Teacher & Student...")

        def _tts_progress(done: int, total: int) -> None:
            pct = 84.0 + (done / max(total, 1)) * 10.0
            emit(
                5,
                "Stage 5: Multilingual Speech Synthesis",
                "running",
                round(pct, 1),
                f"Synthesized {done}/{total} audio turns ({config.language.value.upper()})...",
            )

        synthesized = await synthesize_episode_turns(
            episode_id=episode_id,
            turns=verified_turns,
            language=config.language,
            teacher_voice=config.teacher_voice,
            student_voice=config.student_voice,
            on_progress=_tts_progress,
        )
        stage_timings["stage5_tts"] = round(time.perf_counter() - t0, 2)
        emit(5, "Stage 5: Multilingual Speech Synthesis", "completed", 94.0, f"Synthesized {len(synthesized)} audio segments.")

        # ------------------------------------------------------------------
        # STAGE 6: Audio-Visual Synchronization Payload
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        emit(6, "Stage 6: Audio-Visual Sync Manifest", "running", 96.0, "Compiling GBA player timeline manifest and evaluation telemetry...")

        manifest = build_episode_manifest(
            episode_id=episode_id,
            course_id=course_id,
            title=plan.episode_title,
            language=config.language,
            depth=config.depth,
            synthesized_turns=synthesized,
            kg=kg,
            fusion_metrics=fusion_metrics,
            stage_timings_sec=stage_timings,
        )
        stage_timings["stage6_sync"] = round(time.perf_counter() - t0, 2)
        manifest.metrics.stage_timings_sec = stage_timings

        if save_episode:
            db.save_episode(manifest)

        emit(
            6,
            "Stage 6: Audio-Visual Sync Manifest",
            "completed",
            100.0,
            f"Episode '{manifest.title}' ready ({manifest.total_duration:.1f}s, groundedness={manifest.metrics.mean_groundedness_score:.2f}).",
            episode_id=episode_id,
            details=manifest.metrics.model_dump(),
        )
        return manifest

    except Exception as exc:
        logger.exception("Pipeline failed for job %s: %s", job_id, exc)
        emit(0, "Pipeline Error", "failed", 0.0, str(exc))
        raise
