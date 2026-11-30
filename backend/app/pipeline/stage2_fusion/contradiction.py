from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np

from app.config import settings
from app.models.schemas import ContradictionFlag, ExtractedUnit, FusedKnowledgeCluster
from app.services.model_lifecycle import model_lifecycle

logger = logging.getLogger(__name__)


def _load_nli_bundle() -> Tuple[Any, Any, int, int]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = settings.resolve_torch_device()
    if device == "cpu":
        torch.set_num_threads(6)

    logger.info("Loading multilingual NLI model %s on %s", settings.nli_model, device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(settings.nli_model, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(settings.nli_model, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(settings.nli_model)
        model = AutoModelForSequenceClassification.from_pretrained(settings.nli_model)
    model.eval()
    model.to(device)

    # Resolve entailment and contradiction label indices robustly
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    ent_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 0)
    con_idx = next((i for i, lbl in id2label.items() if "contra" in lbl), 2)
    return tokenizer, model, ent_idx, con_idx


def score_nli_pairs(
    pairs: List[Tuple[str, str]],
    batch_size: int = 8,
) -> List[Tuple[float, float]]:
    """
    Evaluates multilingual NLI (EN/FR/AR) for (premise, hypothesis) pairs.
    Returns list of (entailment_prob, contradiction_prob).
    """
    if not pairs:
        return []

    import torch

    tokenizer, model, ent_idx, con_idx = model_lifecycle.acquire(
        f"nli:{settings.nli_model}", _load_nli_bundle
    )
    device = next(model.parameters()).device
    results: List[Tuple[float, float]] = []

    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            premises = [p[:420] for p, _ in batch]
            hypotheses = [h[:200] for _, h in batch]
            enc = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=224,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            for row in probs:
                results.append((float(row[ent_idx]), float(row[con_idx])))

    return results


def detect_cross_source_contradictions(
    units: List[ExtractedUnit],
    embeddings: np.ndarray,
    clusters: List[FusedKnowledgeCluster],
    max_pairs: int = 40,
) -> List[ContradictionFlag]:
    """
    Identifies topically aligned unit pairs from distinct sources and runs
    bidirectional multilingual NLI to flag factual contradictions across
    lectures, slides, textbooks, and notes.
    """
    n = len(units)
    if n < 2:
        return []

    sim = embeddings @ embeddings.T
    candidates: List[Tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if units[i].provenance.source_id == units[j].provenance.source_id:
                continue
            s = float(sim[i, j])
            if 0.62 <= s <= 0.96:
                candidates.append((s, i, j))

    if not candidates:
        return []

    # Prioritize topically closest cross-source pairs to bound inference cost
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:max_pairs]

    # Bidirectional NLI pairs: (u_i -> u_j) and (u_j -> u_i)
    nli_inputs: List[Tuple[str, str]] = []
    for _, i, j in selected:
        nli_inputs.append((units[i].text, units[j].text))
        nli_inputs.append((units[j].text, units[i].text))

    scores = score_nli_pairs(nli_inputs)
    threshold = settings.fusion_contradiction_threshold

    unit_to_cluster: Dict[str, FusedKnowledgeCluster] = {}
    for cl in clusters:
        for uid in cl.member_unit_ids:
            unit_to_cluster[uid] = cl

    flags: List[ContradictionFlag] = []
    for idx, (_, i, j) in enumerate(selected):
        _, con_ab = scores[2 * idx]
        _, con_ba = scores[2 * idx + 1]
        con_score = 0.5 * (con_ab + con_ba)
        if con_score >= threshold:
            ua, ub = units[i], units[j]
            flag = ContradictionFlag(
                unit_a_id=ua.unit_id,
                unit_b_id=ub.unit_id,
                source_a=ua.provenance.source_file,
                source_b=ub.provenance.source_file,
                text_a=ua.text[:350],
                text_b=ub.text[:350],
                contradiction_score=round(con_score, 4),
                provenance_a=ua.provenance,
                provenance_b=ub.provenance,
            )
            flags.append(flag)
            cl = unit_to_cluster.get(ua.unit_id) or unit_to_cluster.get(ub.unit_id)
            if cl is not None:
                cl.contradictions.append(flag)

    return flags
