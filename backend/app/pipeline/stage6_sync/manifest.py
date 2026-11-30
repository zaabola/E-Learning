from __future__ import annotations

from typing import Dict, List, Tuple

from app.models.schemas import (
    ChapterMarker,
    CitationSummary,
    DepthLevel,
    EducationalKnowledgeGraph,
    EpisodeManifest,
    EpisodeMetrics,
    EpisodeTurn,
    FusionMetrics,
    LanguageCode,
    ProvenancePointer,
    VerifiedDialogueTurn,
)
from app.pipeline.stage4_agents.critic import compute_dag_prerequisite_violation_rate


def provenance_to_citation_summary(p: ProvenancePointer) -> CitationSummary:
    kf_url = None
    if p.keyframe_path and p.keyframe_path.startswith("/media/"):
        kf_url = p.keyframe_path
    return CitationSummary(
        source_id=p.source_id,
        source_file=p.source_file,
        modality=p.modality,
        page=p.page_number,
        slide=p.slide_number,
        timestamp=p.timestamp_start,
        timestamp_end=p.timestamp_end,
        bounding_box=p.bounding_box,
        keyframe_url=kf_url,
    )


def build_episode_manifest(
    episode_id: str,
    course_id: str,
    title: str,
    language: LanguageCode,
    depth: DepthLevel,
    synthesized_turns: List[Tuple[VerifiedDialogueTurn, str, float]],
    kg: EducationalKnowledgeGraph,
    fusion_metrics: FusionMetrics,
    stage_timings_sec: Dict[str, float],
    inter_turn_pause_sec: float = 0.35,
) -> EpisodeManifest:
    """
    Stage 6: Compiles the unified Audio-Visual Synchronization Payload driving
    the GBA 240x160 HTML5 Canvas player, synchronized transcript, Source Drawer,
    and quantitative Evaluation Dashboard.
    """
    cursor = 0.0
    episode_turns: List[EpisodeTurn] = []
    chapters: List[ChapterMarker] = []
    current_chapter: ChapterMarker | None = None

    for idx, (vturn, audio_url, duration) in enumerate(synthesized_turns):
        start_t = round(cursor, 3)
        end_t = round(start_t + duration, 3)
        cursor = end_t + inter_turn_pause_sec

        citations = [provenance_to_citation_summary(p) for p in vturn.citations]
        ep_turn = EpisodeTurn(
            turn_id=vturn.turn_id,
            speaker=vturn.speaker,
            emotion=vturn.emotion,
            text=vturn.text,
            audio_url=audio_url,
            start_time=start_t,
            end_time=end_t,
            duration=duration,
            chapter=vturn.chapter,
            groundedness_score=vturn.groundedness_score,
            regeneration_attempts=vturn.regeneration_attempts,
            trigger_emote=vturn.trigger_emote,
            citations=citations,
        )
        episode_turns.append(ep_turn)

        if current_chapter is None or current_chapter.title != vturn.chapter:
            if current_chapter is not None:
                chapters.append(current_chapter)
            current_chapter = ChapterMarker(
                title=vturn.chapter,
                start_time=start_t,
                end_time=end_t,
                turn_start_index=idx,
                turn_end_index=idx,
            )
        else:
            current_chapter.end_time = end_t
            current_chapter.turn_end_index = idx

    if current_chapter is not None:
        chapters.append(current_chapter)

    total_duration = round(episode_turns[-1].end_time if episode_turns else 0.0, 3)

    # Quantitative Episode Metrics
    verified_only = [vt for vt, _, _ in synthesized_turns]
    factual_turns = [t for t in verified_only if t.claim_verifications]
    mean_g = (
        round(sum(t.groundedness_score for t in factual_turns) / len(factual_turns), 4)
        if factual_turns
        else round(
            sum(t.groundedness_score for t in verified_only) / max(len(verified_only), 1), 4
        )
    )

    all_claims = [cv for t in verified_only for cv in t.claim_verifications]
    unsupported_claims = [
        cv for cv in all_claims if cv.combined_score < 0.65 or cv.contradiction_prob >= 0.50
    ]
    ucr = round(len(unsupported_claims) / max(len(all_claims), 1), 4) if all_claims else 0.0

    cited_turns = [t for t in verified_only if t.citations]
    grounded_cited = [t for t in cited_turns if t.groundedness_score >= 0.70]
    ctp = round(len(grounded_cited) / max(len(cited_turns), 1), 4) if cited_turns else 0.0

    cited_modalities = {c.modality.value for t in episode_turns for c in t.citations}
    ingested_mods = set(fusion_metrics.ingested_modalities)
    mci = round(len(cited_modalities & ingested_mods) / max(len(ingested_mods), 1), 4) if ingested_mods else 0.0

    dag_viol = compute_dag_prerequisite_violation_rate(verified_only, kg)
    total_regens = sum(t.regeneration_attempts for t in verified_only)

    metrics = EpisodeMetrics(
        mean_groundedness_score=mean_g,
        unsupported_claim_rate=ucr,
        citation_traceability_precision=ctp,
        compression_ratio=fusion_metrics.compression_ratio,
        modality_coverage_index=mci,
        dag_prerequisite_violation_rate=dag_viol,
        total_regenerations=total_regens,
        total_turns=len(episode_turns),
        total_duration_sec=total_duration,
        stage_timings_sec=stage_timings_sec,
    )

    kg_summary = {
        "concept_count": len(kg.concepts),
        "edge_count": len(kg.edges),
        "cycles_broken": kg.cycles_broken,
        "topological_order": [
            next((c.name for c in kg.concepts if c.concept_id == cid), cid)
            for cid in kg.topological_order
        ],
    }

    return EpisodeManifest(
        episode_id=episode_id,
        course_id=course_id,
        title=title,
        language=language,
        depth=depth,
        total_duration=total_duration,
        chapters=chapters,
        turns=episode_turns,
        metrics=metrics,
        knowledge_graph_summary=kg_summary,
    )
