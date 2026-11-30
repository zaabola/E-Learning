from __future__ import annotations

import re
from typing import Dict, List

import networkx as nx
import numpy as np

from app.models.schemas import ExtractedUnit, FusedKnowledgeCluster

EMPHASIS_PATTERNS = [
    # English
    r"\b(?:key takeaway|important|crucial|remember|note that|exam|theorem|definition|formula|fundamental|core principle)\b",
    # French
    r"\b(?:important|essentiel|retenir|remarque|théorème|définition|formule|fondamental|examen|point clé)\b",
    # Arabic
    r"(?:مهم|أساسي|تذكر|ملاحظة|نظرية|تعريف|معادلة|قانون|امتحان)",
]
_EMPHASIS_RE = re.compile("|".join(EMPHASIS_PATTERNS), flags=re.IGNORECASE | re.UNICODE)


def score_pedagogical_importance(
    clusters: List[FusedKnowledgeCluster],
    centroids: np.ndarray,
    units_by_id: Dict[str, ExtractedUnit],
    ingested_modalities_count: int,
) -> List[FusedKnowledgeCluster]:
    """
    Computes Pedagogical Importance Score I(C_k):
      I(C_k) = 0.40 * PR(C_k) + 0.35 * M(C_k) + 0.25 * E(C_k)
    where:
      - PR(C_k): Normalized Weighted PageRank over the cluster cosine graph
      - M(C_k):  Cross-modal repetition ratio across course modalities
      - E(C_k):  Instructional emphasis (headings, formulas, multilingual cues)
    """
    k = len(clusters)
    if k == 0:
        return clusters

    # 1. Structural Centrality via Weighted PageRank
    g = nx.Graph()
    for i in range(k):
        g.add_node(i)
    if k > 1:
        sim = centroids @ centroids.T
        for i in range(k):
            for j in range(i + 1, k):
                w = float(sim[i, j])
                if w > 0.55:
                    g.add_edge(i, j, weight=w)
        try:
            pr = nx.pagerank(g, weight="weight")
        except Exception:
            pr = {i: 1.0 / k for i in range(k)}
        vals = list(pr.values())
        min_v, max_v = min(vals), max(vals)
        span = max(max_v - min_v, 1e-9)
        pr_norm = {i: (pr[i] - min_v) / span if max_v > min_v else 0.5 for i in range(k)}
    else:
        pr_norm = {0: 1.0}

    denom_modalities = max(ingested_modalities_count, 1)

    for i, cl in enumerate(clusters):
        members = [units_by_id[uid] for uid in cl.member_unit_ids if uid in units_by_id]

        # 2. Cross-modal repetition
        m_score = min(1.0, len(cl.modalities) / denom_modalities)

        # 3. Instructional emphasis
        has_heading = any(u.heading_level in (1, 2) for u in members)
        has_formula = any(u.has_formula for u in members)
        cue_hits = len(_EMPHASIS_RE.findall(cl.synthesized_text))
        cue_term = min(1.0, cue_hits / 3.0)
        e_score = min(
            1.0,
            (0.35 if has_heading else 0.0)
            + (0.35 if has_formula else 0.0)
            + 0.30 * cue_term,
        )

        centrality = pr_norm[i]
        importance = 0.40 * centrality + 0.35 * m_score + 0.25 * e_score

        cl.structural_centrality = round(centrality, 4)
        cl.cross_modal_repetition = round(m_score, 4)
        cl.instructional_emphasis = round(e_score, 4)
        cl.importance_score = round(importance, 4)

    return clusters
