from __future__ import annotations

import math
import re
import uuid
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from app.config import settings
from app.models.schemas import (
    AlignedVisualAnchor,
    ExtractedUnit,
    FusedKnowledgeCluster,
    Modality,
    ProvenancePointer,
)
from app.pipeline.stage1_perception.common import estimate_token_count
from app.pipeline.stage2_fusion.embeddings import encode_texts


def _lexical_density(text: str) -> float:
    words = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    if not words:
        return 0.0
    content_words = [w for w in words if len(w) >= 4]
    return len(set(content_words)) / max(len(words), 1)


def compute_richness_score(unit: ExtractedUnit, has_visual_anchor: bool) -> float:
    """
    Information Richness Score R(u_i):
      R(u_i) = w1 * log(1 + tokens) + w2 * I_formula + w3 * I_visual + w4 * LexDensity
    """
    w1, w2, w3, w4 = 0.40, 0.25, 0.20, 0.15
    tok_term = math.log1p(max(unit.token_count, 1)) / 6.0  # normalized around ~400 tokens
    formula_term = 1.0 if unit.has_formula else 0.0
    visual_term = 1.0 if (
        has_visual_anchor
        or unit.modality in (Modality.IMAGE, Modality.VIDEO_KEYFRAME)
        or bool(unit.vlm_description)
    ) else 0.0
    lex_term = _lexical_density(unit.text)
    return round(w1 * tok_term + w2 * formula_term + w3 * visual_term + w4 * lex_term, 4)


def _split_sentences(text: str) -> List[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?؟\n])\s+", text) if s.strip()]
    return [s for s in sents if len(s.split()) >= 4]


def _synthesize_cluster_text(
    canonical: ExtractedUnit,
    others: List[ExtractedUnit],
) -> str:
    """
    Keeps the richest canonical unit intact and appends only novel complementary
    sentences from duplicate/overlapping sources whose max cosine similarity to
    canonical sentences is below FUSION_NOVEL_THRESHOLD.
    """
    if not others:
        return canonical.text

    canon_sents = _split_sentences(canonical.text)
    if not canon_sents:
        canon_sents = [canonical.text]

    candidate_sents: List[str] = []
    for u in others:
        candidate_sents.extend(_split_sentences(u.text))

    if not candidate_sents:
        return canonical.text

    all_sents = canon_sents + candidate_sents
    embs = encode_texts(all_sents)
    canon_embs = embs[: len(canon_sents)]
    cand_embs = embs[len(canon_sents) :]

    # Similarity of each candidate sentence to canonical sentences
    sim_matrix = cand_embs @ canon_embs.T
    max_sims = sim_matrix.max(axis=1)

    novel_added: List[str] = []
    added_embs: List[np.ndarray] = []
    novel_thresh = settings.fusion_novel_threshold

    for idx, sent in enumerate(candidate_sents):
        if float(max_sims[idx]) >= novel_thresh:
            continue
        # Also avoid duplicating among newly added complementary sentences
        if added_embs:
            prev = np.vstack(added_embs)
            if float((prev @ cand_embs[idx]).max()) >= novel_thresh:
                continue
        novel_added.append(sent)
        added_embs.append(cand_embs[idx])
        if len(novel_added) >= 4:
            break

    if not novel_added:
        return canonical.text

    return canonical.text.strip() + "\n[Complementary Source Details] " + " ".join(novel_added)


def cluster_and_deduplicate(
    course_id: str,
    units: List[ExtractedUnit],
    embeddings: np.ndarray,
    alignments: Dict[str, List[AlignedVisualAnchor]],
) -> Tuple[List[FusedKnowledgeCluster], np.ndarray]:
    """
    Partitions Stage 1 units via Average-Linkage Agglomerative Clustering over
    cosine distance, deduplicates overlapping explanations while preserving the
    richest version + novel complementary facts + complete union of citations.
    """
    n = len(units)
    if n == 0:
        return [], np.zeros((0, 1), dtype=np.float32)

    if n == 1:
        labels = np.array([0])
    else:
        sim = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        distance_threshold = max(0.01, 1.0 - settings.fusion_dedup_threshold)

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=distance_threshold,
        )
        labels = clustering.fit_predict(dist)

    groups: Dict[int, List[int]] = {}
    for idx, lbl in enumerate(labels):
        groups.setdefault(int(lbl), []).append(idx)

    # Sort clusters by earliest normalized source progression for deterministic order
    ordered_group_ids = sorted(
        groups.keys(),
        key=lambda g: min(units[i].normalized_position for i in groups[g]),
    )

    clusters: List[FusedKnowledgeCluster] = []
    centroids: List[np.ndarray] = []

    for g_id in ordered_group_ids:
        member_indices = groups[g_id]
        member_units = [units[i] for i in member_indices]

        # Collect aligned visual anchors linked to any member speech unit
        cluster_visuals: List[AlignedVisualAnchor] = []
        for u in member_units:
            cluster_visuals.extend(alignments.get(u.unit_id, []))

        # Rank members by Information Richness Score
        scored = [
            (compute_richness_score(u, bool(alignments.get(u.unit_id))), u)
            for u in member_units
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        best_richness, canonical = scored[0]
        others = [u for _, u in scored[1:]]

        synthesized = _synthesize_cluster_text(canonical, others)

        # Preserve every provenance pointer across all merged sources & aligned visuals
        provenances: List[ProvenancePointer] = [u.provenance for u in member_units]
        seen_keys = {
            (p.source_id, p.page_number, p.slide_number, p.timestamp_start)
            for p in provenances
        }
        for va in cluster_visuals:
            p = va.visual_provenance
            key = (p.source_id, p.page_number, p.slide_number, p.timestamp_start)
            if key not in seen_keys:
                provenances.append(p)
                seen_keys.add(key)

        modalities = sorted({p.modality for p in provenances}, key=lambda m: m.value)

        # Centroid embedding (L2-normalized)
        centroid = embeddings[member_indices].mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-12:
            centroid = centroid / norm
        centroids.append(centroid)

        clusters.append(
            FusedKnowledgeCluster(
                cluster_id=f"cl_{uuid.uuid4().hex[:10]}",
                course_id=course_id,
                canonical_text=canonical.text,
                synthesized_text=synthesized,
                member_unit_ids=[u.unit_id for u in member_units],
                modalities=modalities,
                provenance_pointers=provenances,
                aligned_visuals=cluster_visuals,
                richness_score=best_richness,
                token_count=estimate_token_count(synthesized),
            )
        )

    centroid_matrix = np.vstack(centroids).astype(np.float32)
    return clusters, centroid_matrix
