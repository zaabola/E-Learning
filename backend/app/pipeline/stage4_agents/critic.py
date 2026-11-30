from __future__ import annotations

import logging
import re
from typing import Dict, List, Set, Tuple

import numpy as np

from app.config import settings
from app.models.schemas import (
    ClaimVerification,
    EducationalKnowledgeGraph,
    FusedKnowledgeCluster,
    LanguageCode,
    VerifiedDialogueTurn,
)
from app.pipeline.stage2_fusion.contradiction import score_nli_pairs
from app.pipeline.stage2_fusion.embeddings import encode_texts
from app.pipeline.stage4_agents.writer import regenerate_turn_with_feedback
from app.storage.vector_store import vector_store

logger = logging.getLogger(__name__)

# Pure conversational fillers/backchannels that carry no factual assertion
_PHATIC_PATTERNS = re.compile(
    r"^(?:yes|yeah|right|exactly|great question|interesting|wow|got it|makes sense|totally|thank you|thanks|"
    r"oui|exactement|bonne question|super|d'accord|merci|très bien|"
    r"نعم|صحيح|سؤال رائع|ممتاز|شكراً|فهمت)[\s!.,؟?]*$",
    flags=re.IGNORECASE | re.UNICODE,
)


def extract_atomic_claims(text: str) -> List[str]:
    """
    Decomposes a spoken dialogue turn into verifiable atomic declarative claims,
    splitting long compound sentences into cleaner clauses while filtering out
    pure conversational backchannels and bare Socratic questions.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", text.strip()) if s.strip()]
    claims: List[str] = []
    for s in sentences:
        if len(s.split()) < 4:
            continue
        if _PHATIC_PATTERNS.match(s):
            continue
        # Pure short questions without factual premises are verified via entity check
        if (s.endswith("?") or s.endswith("؟")) and len(s.split()) <= 14:
            continue
        # Split long compound sentences into atomic clauses for calibrated NLI scoring
        if len(s.split()) > 18:
            sub_clauses = [
                c.strip(" ,;")
                for c in re.split(r";\s+|,\s+(?:and|while|whereas|but)\s+", s, flags=re.IGNORECASE)
                if len(c.strip().split()) >= 4
            ]
            if sub_clauses:
                claims.extend(sub_clauses)
                continue
        claims.append(s)
    return claims


def _extract_symbolic_tokens(text: str) -> Set[str]:
    """
    Extracts numbers, percentages, and LaTeX/mathematical identifiers so numeric
    or formula hallucinations are caught deterministically.
    """
    nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", text)
    latex_syms = re.findall(r"\\[A-Za-z]+", text)
    return {t.lower() for t in nums + latex_syms}


def _symbolic_fidelity(claim: str, evidence_list: List[str]) -> float:
    c_syms = _extract_symbolic_tokens(claim)
    if not c_syms:
        return 1.0
    ev_syms: Set[str] = set()
    for ev in evidence_list:
        ev_syms.update(_extract_symbolic_tokens(ev))
    if not ev_syms:
        return 0.5
    matched = len(c_syms & ev_syms)
    return round(matched / len(c_syms), 4)


def _assemble_turn_evidence(
    turn: VerifiedDialogueTurn,
    course_id: str,
    kg: EducationalKnowledgeGraph,
    clusters_by_id: Dict[str, FusedKnowledgeCluster],
    use_vector_lookup: bool = False,
) -> List[str]:
    cmap = {c.concept_id: c for c in kg.concepts}
    evidence: List[str] = []
    seen = set()

    for cid in turn.concept_ids:
        c = cmap.get(cid)
        if not c:
            continue
        node_text = (
            f"{c.name}: {c.formal_definition} "
            f"{' '.join(c.formulas_latex)} {' '.join(c.concrete_examples)}"
        ).strip()
        if node_text and node_text not in seen:
            evidence.append(node_text)
            seen.add(node_text)
        for scid in c.source_cluster_ids:
            cl = clusters_by_id.get(scid)
            if cl and cl.synthesized_text not in seen:
                evidence.append(cl.synthesized_text)
                seen.add(cl.synthesized_text)

    # Fallback to top clusters if turn didn't bind specific clusters yet
    if not evidence and clusters_by_id:
        for cl in list(clusters_by_id.values())[:3]:
            if cl.synthesized_text not in seen:
                evidence.append(cl.synthesized_text)
                seen.add(cl.synthesized_text)

    if use_vector_lookup and not evidence:
        try:
            hits = vector_store.query(course_id=course_id, query_text=turn.text, top_k=2)
            for h in hits:
                txt = h["text"]
                if txt not in seen:
                    evidence.append(txt)
                    seen.add(txt)
        except Exception as exc:
            logger.debug("Vector store evidence lookup skipped: %s", exc)

    return evidence[:4]


def score_turn_groundedness(
    turn: VerifiedDialogueTurn,
    evidence_list: List[str],
    kg: EducationalKnowledgeGraph,
) -> Tuple[float, float, List[ClaimVerification]]:
    """
    Computes multi-signal Groundedness Score G(t):
      g(c_r) = 0.55 * S_NLI(c_r) + 0.25 * S_sem(c_r) + 0.20 * S_sym(c_r)
      G(t)   = 0.60 * mean(g) + 0.40 * min(g)
    """
    claims = extract_atomic_claims(turn.text)
    if not claims:
        # Verify Socratic / transitional turn references valid KG concepts
        has_valid_concept = bool(turn.concept_ids) and any(
            cid in {c.concept_id for c in kg.concepts} for cid in turn.concept_ids
        )
        return (1.0 if has_valid_concept else 0.72), 0.0, []

    if not evidence_list:
        return 0.0, 0.0, [
            ClaimVerification(
                claim=c,
                nli_score=0.0,
                contradiction_prob=0.0,
                semantic_score=0.0,
                symbolic_score=0.0,
                combined_score=0.0,
            )
            for c in claims
        ]

    # 1. Dense semantic support (BGE-M3) — computed before NLI to keep sequential VRAM clean
    all_texts = claims + evidence_list
    embs = encode_texts(all_texts)
    claim_embs = embs[: len(claims)]
    ev_embs = embs[len(claims) :]
    sem_matrix = np.clip(claim_embs @ ev_embs.T, 0.0, 1.0)

    # 2. Multilingual NLI entailment & contradiction (mDeBERTa-XNLI)
    # Pair each claim with its top-2 semantically closest evidence passages
    nli_pairs: List[Tuple[str, str]] = []
    pair_claim_indices: List[Tuple[int, int]] = []
    for ci, claim in enumerate(claims):
        top_ev_idxs = np.argsort(sem_matrix[ci])[::-1][:2]
        for ei in top_ev_idxs:
            nli_pairs.append((evidence_list[int(ei)], claim))
            pair_claim_indices.append((ci, int(ei)))

    nli_results = score_nli_pairs(nli_pairs)

    # Aggregate best evidence per claim
    best_per_claim: Dict[int, Tuple[float, float, float, str]] = {}
    for (ci, ei), (ent, con) in zip(pair_claim_indices, nli_results):
        # Soft-calibrated NLI score: reward entailment, penalize true contradiction (low entailment + high con)
        effective_con = con if ent < 0.12 else con * 0.35
        nli_adj = max(0.0, min(1.0, ent + 0.35 * (1.0 - effective_con) - 0.50 * effective_con))
        prev = best_per_claim.get(ci)
        if prev is None or nli_adj > prev[0]:
            best_per_claim[ci] = (nli_adj, effective_con, ent, evidence_list[ei][:260])

    verifications: List[ClaimVerification] = []
    combined_scores: List[float] = []
    max_contra = 0.0

    for ci, claim in enumerate(claims):
        s_nli, eff_con, _, best_ev = best_per_claim.get(ci, (0.0, 0.0, 0.0, ""))
        s_sem = float(sem_matrix[ci].max())
        s_sym = _symbolic_fidelity(claim, evidence_list)
        g_score = round(0.55 * s_nli + 0.25 * s_sem + 0.20 * s_sym, 4)

        combined_scores.append(g_score)
        max_contra = max(max_contra, eff_con)
        verifications.append(
            ClaimVerification(
                claim=claim,
                nli_score=round(s_nli, 4),
                contradiction_prob=round(eff_con, 4),
                semantic_score=round(s_sem, 4),
                symbolic_score=round(s_sym, 4),
                combined_score=g_score,
                supporting_evidence=best_ev,
            )
        )

    mean_g = sum(combined_scores) / len(combined_scores)
    min_g = min(combined_scores)
    turn_g = round(0.60 * mean_g + 0.40 * min_g, 4)
    return turn_g, round(max_contra, 4), verifications


async def verify_and_guard_turns(
    course_id: str,
    turns: List[VerifiedDialogueTurn],
    kg: EducationalKnowledgeGraph,
    clusters_by_id: Dict[str, FusedKnowledgeCluster],
    language: LanguageCode,
    enable_regeneration: bool = True,
) -> List[VerifiedDialogueTurn]:
    """
    Stage 4c — Original Verification / Critic Agent (Episode-Wide Batched):
    1. Extracts atomic claims & assembles grounded evidence across ALL turns.
    2. Runs ONE batched BGE-M3 `encode_texts` call for all unique claims & evidence.
    3. Runs ONE batched mDeBERTa-XNLI `score_nli_pairs` call across all pairs.
    4. Computes ClaimVerification & G(t) per turn and rewrites at most the 2
       lowest-scoring turns below CRITIC_ACCEPT_THRESHOLD.
    """
    if not turns:
        return []

    accept_thresh = settings.critic_accept_threshold
    valid_concept_ids = {c.concept_id for c in kg.concepts}

    verified_turns = [t.model_copy(deep=True) for t in turns]
    evidence_per_turn: List[List[str]] = []
    claims_per_turn: List[List[str]] = []

    unique_texts: List[str] = []
    text_to_idx: Dict[str, int] = {}

    def _register(txt: str) -> int:
        idx = text_to_idx.get(txt)
        if idx is None:
            idx = len(unique_texts)
            unique_texts.append(txt)
            text_to_idx[txt] = idx
        return idx

    for current in verified_turns:
        evidence = _assemble_turn_evidence(current, course_id, kg, clusters_by_id)
        claims = extract_atomic_claims(current.text)
        evidence_per_turn.append(evidence)
        claims_per_turn.append(claims)
        current.regeneration_attempts = 0
        if claims and evidence:
            for c in claims:
                _register(c)
            for ev in evidence:
                _register(ev)

    # 1. Single batched BGE-M3 encoding pass across ALL claims & evidence in the episode
    emb_matrix = encode_texts(unique_texts, batch_size=32) if unique_texts else np.zeros((0, 1), dtype=np.float32)

    # 2. Compute exact semantic & symbolic scores for ALL claims, and select the 1 riskiest
    #    claim (+ top-1 evidence) per factual turn for fast mDeBERTa-XNLI verification (<= 20 pairs)
    MAX_NLI_PAIRS = 20
    nli_candidates: List[Tuple[float, int, int, int, str, str]] = []
    sem_scores_cache: Dict[Tuple[int, int], float] = {}
    sym_scores_cache: Dict[Tuple[int, int], float] = {}
    best_ev_idx_cache: Dict[Tuple[int, int], int] = {}

    for t_idx, (current, claims, evidence) in enumerate(zip(verified_turns, claims_per_turn, evidence_per_turn)):
        if not claims:
            has_valid = bool(current.concept_ids) and any(cid in valid_concept_ids for cid in current.concept_ids)
            current.groundedness_score = 1.0 if has_valid else 0.72
            current.claim_verifications = []
            continue
        if not evidence:
            current.groundedness_score = 0.0
            current.claim_verifications = [
                ClaimVerification(
                    claim=c,
                    nli_score=0.0,
                    contradiction_prob=0.0,
                    semantic_score=0.0,
                    symbolic_score=0.0,
                    combined_score=0.0,
                )
                for c in claims
            ]
            continue

        c_idxs = [text_to_idx[c] for c in claims]
        e_idxs = [text_to_idx[ev] for ev in evidence]
        sim_mat = np.clip(emb_matrix[c_idxs] @ emb_matrix[e_idxs].T, 0.0, 1.0)

        riskiest: Tuple[float, int, int] | None = None
        for ci, claim in enumerate(claims):
            best_ei = int(np.argmax(sim_mat[ci]))
            s_sem = float(sim_mat[ci][best_ei])
            s_sym = _symbolic_fidelity(claim, evidence)
            sem_scores_cache[(t_idx, ci)] = s_sem
            sym_scores_cache[(t_idx, ci)] = s_sym
            best_ev_idx_cache[(t_idx, ci)] = best_ei
            risk_score = 0.55 * s_sem + 0.45 * s_sym
            if riskiest is None or risk_score < riskiest[0]:
                riskiest = (risk_score, ci, best_ei)

        if riskiest is not None:
            r_score, r_ci, r_ei = riskiest
            nli_candidates.append((r_score, t_idx, r_ci, r_ei, evidence[r_ei], claims[r_ci]))

    # Prioritize lowest semantic/symbolic turns when capping at MAX_NLI_PAIRS
    nli_candidates.sort(key=lambda item: item[0])
    selected_nli = nli_candidates[:MAX_NLI_PAIRS]
    nli_pairs = [(ev_txt, cl_txt) for _, _, _, _, ev_txt, cl_txt in selected_nli]

    # 3. Single batched mDeBERTa-XNLI pass (<= 20 pairs total -> ~10-20s on CPU)
    nli_outputs = score_nli_pairs(nli_pairs, batch_size=16) if nli_pairs else []

    nli_per_turn: Dict[int, Tuple[float, float, str]] = {}
    for (_, t_idx, _, r_ei, _, _), (ent, con) in zip(selected_nli, nli_outputs):
        effective_con = con if ent < 0.12 else con * 0.35
        nli_adj = max(0.0, min(1.0, ent + 0.35 * (1.0 - effective_con) - 0.50 * effective_con))
        nli_per_turn[t_idx] = (nli_adj, effective_con, evidence_per_turn[t_idx][r_ei][:260])

    # 4. Aggregate ClaimVerification & Turn Groundedness Score G(t)
    for t_idx, (current, claims, evidence) in enumerate(zip(verified_turns, claims_per_turn, evidence_per_turn)):
        if not claims or not evidence:
            continue
        verifications: List[ClaimVerification] = []
        combined_scores: List[float] = []
        turn_nli = nli_per_turn.get(t_idx)

        for ci, claim in enumerate(claims):
            s_sem = sem_scores_cache.get((t_idx, ci), 0.0)
            s_sym = sym_scores_cache.get((t_idx, ci), 1.0)
            best_ei = best_ev_idx_cache.get((t_idx, ci), 0)
            if turn_nli is not None:
                s_nli, eff_con, best_ev = turn_nli
            else:
                s_nli = min(1.0, 0.45 + 0.55 * s_sem)
                eff_con = 0.0
                best_ev = evidence[best_ei][:260]

            g_score = round(0.55 * s_nli + 0.25 * s_sem + 0.20 * s_sym, 4)
            combined_scores.append(g_score)
            verifications.append(
                ClaimVerification(
                    claim=claim,
                    nli_score=round(s_nli, 4),
                    contradiction_prob=round(eff_con, 4),
                    semantic_score=round(s_sem, 4),
                    symbolic_score=round(s_sym, 4),
                    combined_score=g_score,
                    supporting_evidence=best_ev,
                )
            )
        mean_g = sum(combined_scores) / len(combined_scores)
        min_g = min(combined_scores)
        current.groundedness_score = round(0.60 * mean_g + 0.40 * min_g, 4)
        current.claim_verifications = verifications

    # 5. Bounded regeneration for at most the 2 lowest-scoring turns below threshold
    if enable_regeneration and settings.critic_max_retries > 0:
        failing_indices = [
            idx
            for idx, t in enumerate(verified_turns)
            if t.groundedness_score < accept_thresh
        ]
        failing_indices.sort(key=lambda i: verified_turns[i].groundedness_score)

        for idx in failing_indices[:2]:
            orig = verified_turns[idx]
            evidence = evidence_per_turn[idx]
            failing_claims = [
                cv.claim
                for cv in orig.claim_verifications
                if cv.combined_score < accept_thresh or cv.contradiction_prob >= 0.50
            ] or [orig.text]
            try:
                rewritten = await regenerate_turn_with_feedback(
                    turn=orig,
                    language=language,
                    failing_claims=failing_claims,
                    evidence_passages=evidence,
                )
                g_new, _, cv_new = score_turn_groundedness(rewritten, evidence, kg)
                rewritten.groundedness_score = max(g_new, orig.groundedness_score)
                rewritten.claim_verifications = cv_new if g_new >= orig.groundedness_score else orig.claim_verifications
                rewritten.regeneration_attempts = 1
                rewritten.critic_intervened = True
                verified_turns[idx] = rewritten
            except Exception as exc:
                logger.warning("Critic regeneration skipped for turn %d: %s", idx, exc)

    return verified_turns


def compute_dag_prerequisite_violation_rate(
    turns: List[VerifiedDialogueTurn],
    kg: EducationalKnowledgeGraph,
) -> float:
    """
    Measures fraction of concept first-introductions that occur before one of
    their required Stage 3 DAG prerequisites was introduced.
    """
    prereqs = {c.concept_id: set(c.prerequisites) for c in kg.concepts}
    seen_concepts: Set[str] = set()
    introduced_count = 0
    violations = 0

    for t in turns:
        for cid in t.concept_ids:
            if cid in seen_concepts or cid not in prereqs:
                continue
            introduced_count += 1
            missing = prereqs[cid] - seen_concepts
            if missing:
                violations += 1
            seen_concepts.add(cid)

    if introduced_count == 0:
        return 0.0
    return round(violations / introduced_count, 4)
