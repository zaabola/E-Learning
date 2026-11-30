from __future__ import annotations

import math
import re
from typing import Dict, List, Set, Tuple

import numpy as np

from app.config import settings
from app.models.schemas import AlignedVisualAnchor, ExtractedUnit, Modality

SPEECH_MODALITIES = {Modality.AUDIO, Modality.VIDEO}
VISUAL_MODALITIES = {Modality.VIDEO_KEYFRAME, Modality.IMAGE, Modality.PPTX, Modality.PDF}

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have",
    "les", "des", "une", "dans", "pour", "avec", "sur", "est", "sont", "par", "que",
    "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "التي", "الذي",
}


def _extract_key_tokens(text: str) -> Set[str]:
    # Extract technical terms (len >= 3), numbers, and LaTeX command tokens
    raw_tokens = re.findall(r"\\[A-Za-z]+|[A-Za-z0-9_]+|[\u0600-\u06FF]{3,}", text.lower())
    return {t for t in raw_tokens if len(t) >= 3 and t not in _STOPWORDS}


def _lexical_jaccard(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return inter / max(union, 1)


def _proximity_kernel(u_speech: ExtractedUnit, u_vis: ExtractedUnit) -> float:
    """
    Temporal Gaussian kernel (sigma_t = 25s) for same-source video speech <-> keyframes,
    or structural progression Gaussian kernel (sigma_s = 0.15) across distinct sources.
    """
    p_s = u_speech.provenance
    p_v = u_vis.provenance

    if (
        p_s.source_id == p_v.source_id
        and p_s.timestamp_start is not None
        and p_v.timestamp_start is not None
    ):
        t_s = 0.5 * (p_s.timestamp_start + (p_s.timestamp_end or p_s.timestamp_start))
        t_v = p_v.timestamp_start
        sigma_t = 25.0
        return math.exp(-((t_s - t_v) ** 2) / (2.0 * sigma_t * sigma_t))

    sigma_s = 0.15
    diff = u_speech.normalized_position - u_vis.normalized_position
    return math.exp(-(diff * diff) / (2.0 * sigma_s * sigma_s))


def align_speech_to_visuals(
    units: List[ExtractedUnit],
    embeddings: np.ndarray,
) -> Dict[str, List[AlignedVisualAnchor]]:
    """
    Core R&D Cross-Modal Alignment:
    Maps spoken lecture segments to the exact slide, keyframe, diagram, or formula
    being discussed via hybrid affinity:
        A_ij = alpha * max(0, cos(e_i, e_j)) + beta * K_prox(i, j) + gamma * L_ij
    """
    speech_indices = [i for i, u in enumerate(units) if u.modality in SPEECH_MODALITIES]
    visual_indices = [i for i, u in enumerate(units) if u.modality in VISUAL_MODALITIES]

    if not speech_indices or not visual_indices:
        return {}

    alpha = settings.fusion_alpha_semantic
    beta = settings.fusion_beta_proximity
    gamma = settings.fusion_gamma_lexical
    threshold = settings.fusion_align_threshold

    token_sets = [_extract_key_tokens(u.text) for u in units]
    alignments: Dict[str, List[AlignedVisualAnchor]] = {}

    for si in speech_indices:
        u_speech = units[si]
        e_s = embeddings[si]

        best: Tuple[float, int, float, float, float] | None = None
        for vi in visual_indices:
            u_vis = units[vi]
            sem = float(max(0.0, np.dot(e_s, embeddings[vi])))
            prox = _proximity_kernel(u_speech, u_vis)
            lex = _lexical_jaccard(token_sets[si], token_sets[vi])
            affinity = alpha * sem + beta * prox + gamma * lex

            if best is None or affinity > best[0]:
                best = (affinity, vi, sem, prox, lex)

        if best is not None and best[0] >= threshold:
            aff, vi, sem, prox, lex = best
            u_vis = units[vi]
            alignments.setdefault(u_speech.unit_id, []).append(
                AlignedVisualAnchor(
                    speech_unit_id=u_speech.unit_id,
                    visual_unit_id=u_vis.unit_id,
                    affinity_score=round(aff, 4),
                    semantic_similarity=round(sem, 4),
                    proximity_score=round(prox, 4),
                    lexical_overlap=round(lex, 4),
                    visual_provenance=u_vis.provenance,
                )
            )

    return alignments
