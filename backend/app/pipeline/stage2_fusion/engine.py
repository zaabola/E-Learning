from __future__ import annotations

import uuid
from typing import List, Tuple

import numpy as np

from app.models.schemas import ExtractedUnit, FusedKnowledgeCluster, FusionMetrics
from app.pipeline.stage2_fusion.aligner import align_speech_to_visuals
from app.pipeline.stage2_fusion.contradiction import detect_cross_source_contradictions
from app.pipeline.stage2_fusion.deduplicator import cluster_and_deduplicate
from app.pipeline.stage2_fusion.embeddings import encode_texts
from app.pipeline.stage2_fusion.importance import score_pedagogical_importance


def run_stage2_fusion(
    course_id: str,
    units: List[ExtractedUnit],
    detect_contradictions: bool = True,
) -> Tuple[List[FusedKnowledgeCluster], np.ndarray, FusionMetrics]:
    """
    Full Stage 2: Original Cross-Modal Semantic Alignment & Fusion Engine.
    Steps:
      1. Encode all units with dense multilingual embeddings (BGE-M3)
      2. Align spoken lecture segments to visual anchors (slides/keyframes/diagrams)
      3. Cluster & deduplicate overlapping explanations with richness synthesis
      4. Detect cross-source factual contradictions via multilingual NLI
      5. Compute Pedagogical Importance (PageRank + Cross-Modal Rep + Emphasis)
    """
    if not units:
        empty_metrics = FusionMetrics(
            raw_unit_count=0,
            fused_cluster_count=0,
            raw_token_count=0,
            fused_token_count=0,
            compression_ratio=0.0,
            cross_modal_alignments=0,
            contradictions_flagged=0,
            ingested_modalities=[],
            modality_coverage_index=0.0,
        )
        return [], np.zeros((0, 1), dtype=np.float32), empty_metrics

    texts = [u.text for u in units]
    embeddings = encode_texts(texts)

    # 1. Cross-modal alignment (speech <-> visual)
    alignments = align_speech_to_visuals(units, embeddings)
    total_alignments = sum(len(v) for v in alignments.values())

    # 2. Semantic clustering & richness-weighted deduplication
    clusters, centroids = cluster_and_deduplicate(course_id, units, embeddings, alignments)

    # 3. Cross-source contradiction detection (sequentially unloads BGE-M3 before NLI!)
    contradictions = []
    if detect_contradictions and len(units) >= 2:
        distinct_sources = {u.provenance.source_id for u in units}
        if len(distinct_sources) >= 2:
            contradictions = detect_cross_source_contradictions(units, embeddings, clusters)

    # 4. Pedagogical importance scoring
    ingested_modalities = sorted({u.modality.value for u in units})
    units_by_id = {u.unit_id: u for u in units}
    clusters = score_pedagogical_importance(
        clusters=clusters,
        centroids=centroids,
        units_by_id=units_by_id,
        ingested_modalities_count=len(ingested_modalities),
    )

    # Metrics
    raw_tokens = sum(max(u.token_count, 1) for u in units)
    fused_tokens = sum(max(c.token_count, 1) for c in clusters)
    compression_ratio = round(max(0.0, 1.0 - (fused_tokens / max(raw_tokens, 1))), 4)
    covered_modalities = {m.value for c in clusters for m in c.modalities}
    mci = round(len(covered_modalities) / max(len(ingested_modalities), 1), 4)

    metrics = FusionMetrics(
        raw_unit_count=len(units),
        fused_cluster_count=len(clusters),
        raw_token_count=raw_tokens,
        fused_token_count=fused_tokens,
        compression_ratio=compression_ratio,
        cross_modal_alignments=total_alignments,
        contradictions_flagged=len(contradictions),
        ingested_modalities=ingested_modalities,
        modality_coverage_index=mci,
    )
    return clusters, centroids, metrics


def run_naive_concatenation_baseline(
    course_id: str,
    units: List[ExtractedUnit],
) -> Tuple[List[FusedKnowledgeCluster], FusionMetrics]:
    """
    Control baseline for Ablation 1 (Naive Concatenation vs. Semantic Fusion):
    Passes raw Stage 1 units directly without alignment, deduplication, or
    importance ranking so ablation metrics reflect exact gains of Stage 2.
    """
    clusters = [
        FusedKnowledgeCluster(
            cluster_id=f"naive_{uuid.uuid4().hex[:10]}",
            course_id=course_id,
            canonical_text=u.text,
            synthesized_text=u.text,
            member_unit_ids=[u.unit_id],
            modalities=[u.modality],
            provenance_pointers=[u.provenance],
            importance_score=0.5,
            token_count=u.token_count,
        )
        for u in units
    ]
    raw_tokens = sum(max(u.token_count, 1) for u in units)
    ingested_modalities = sorted({u.modality.value for u in units})
    metrics = FusionMetrics(
        raw_unit_count=len(units),
        fused_cluster_count=len(clusters),
        raw_token_count=raw_tokens,
        fused_token_count=raw_tokens,
        compression_ratio=0.0,
        cross_modal_alignments=0,
        contradictions_flagged=0,
        ingested_modalities=ingested_modalities,
        modality_coverage_index=1.0 if ingested_modalities else 0.0,
    )
    return clusters, metrics
