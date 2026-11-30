from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Set

from app.models.schemas import (
    ChapterPlan,
    ConceptNode,
    DepthLevel,
    EducationalKnowledgeGraph,
    EmotionTag,
    FusedKnowledgeCluster,
    LanguageCode,
    PodcastPlan,
    ProvenancePointer,
    SpeakerRole,
    VerifiedDialogueTurn,
)
from app.services.llm_client import qwen_client

logger = logging.getLogger(__name__)

LANG_INSTRUCTIONS = {
    LanguageCode.EN: (
        "Write 100% of the spoken dialogue in natural English. Even if source excerpts are in French or Arabic, "
        "translate everything into English—never switch languages."
    ),
    LanguageCode.FR: (
        "Écris 100 % du dialogue en français naturel. Même si certains extraits du document sont en anglais, "
        "traduis-les TOUJOURS en français—ne passe JAMAIS à l'anglais."
    ),
    LanguageCode.AR: (
        "اكتب 100% من الحوار باللغة العربية الفصحى المبسطة. حتى لو كانت مقتطفات المصدر بالإنجليزية أو الفرنسية، "
        "ترجمها دائماً للعربية."
    ),
}


def _sanitize_spoken_turn(text: str) -> str:
    """
    Removes raw LaTeX environments and stray control characters (such as \\x08 from
    unescaped '\\begin{pmatrix}') so spoken audio and GBA dialogue stay clean.
    """
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\r]", " ", text)
    cleaned = re.sub(r"\\?(?:begin|end)\{[^}]*\}", " ", cleaned)
    cleaned = re.sub(r"\b(?:b?egin|end)\{(?:pmatrix|bmatrix|matrix|align\*?|equation\*?)\}", " ", cleaned)
    cleaned = re.sub(r"\\\(\s*|\s*\\\)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _clean_excerpt(text: str) -> str:
    cleaned = re.sub(
        r"Groupe\s+Deepthinkers[^\n]*?Page\s+\d+\s*", "", text, flags=re.IGNORECASE
    )
    cleaned = re.sub(r"\[Complementary Source Details\]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _format_chapter_evidence(
    chapter: ChapterPlan,
    chapter_concepts: List[ConceptNode],
    clusters_by_id: Dict[str, FusedKnowledgeCluster],
    all_course_clusters: Optional[List[FusedKnowledgeCluster]] = None,
) -> str:
    lines: List[str] = []
    seen_cluster_ids: Set[str] = set()
    excerpt_blocks: List[str] = []

    for concept in chapter_concepts:
        lines.append(f"TOPIC [{concept.concept_id}]: {concept.name}")
        lines.append(f"  Summary: {concept.formal_definition}")
        if concept.formulas_latex:
            lines.append(f"  Formulas: {'; '.join(concept.formulas_latex)}")
        if concept.concrete_examples:
            lines.append(f"  Examples: {'; '.join(concept.concrete_examples)}")
        if concept.contradiction_notes:
            lines.append(f"  Source Discrepancy to Address: {'; '.join(concept.contradiction_notes)}")

        for scid in concept.source_cluster_ids:
            if scid in seen_cluster_ids:
                continue
            cl = clusters_by_id.get(scid)
            if cl:
                seen_cluster_ids.add(scid)
                page_num = cl.provenance_pointers[0].page_number if cl.provenance_pointers else None
                p_tag = f"Page {page_num}" if page_num else scid
                excerpt_blocks.append(f"  Excerpt ({p_tag}, id={scid}): {_clean_excerpt(cl.synthesized_text)[:600]}")

    # Supplement with slice of course clusters matching this chapter index so every chapter has <= 4 rich excerpts
    if len(excerpt_blocks) < 4 and all_course_clusters:
        ordered = sorted(
            [c for c in all_course_clusters if c.token_count >= 20],
            key=lambda c: (
                c.provenance_pointers[0].page_number or 0,
                c.provenance_pointers[0].timestamp_start or 0.0,
            ),
        )
        if ordered:
            start = max(0, ((chapter.chapter_index - 1) * len(ordered)) // 4)
            for cl in ordered[start:] + ordered[:start]:
                if cl.cluster_id in seen_cluster_ids:
                    continue
                seen_cluster_ids.add(cl.cluster_id)
                page_num = cl.provenance_pointers[0].page_number if cl.provenance_pointers else None
                p_tag = f"Page {page_num}" if page_num else cl.cluster_id
                excerpt_blocks.append(f"  Additional Source Excerpt ({p_tag}): {_clean_excerpt(cl.synthesized_text)[:600]}")
                if len(excerpt_blocks) >= 4:
                    break

    return "\n".join(lines + excerpt_blocks[:4])


def _resolve_turn_citations(
    concept_ids: List[str],
    kg: EducationalKnowledgeGraph,
) -> List[ProvenancePointer]:
    cmap = {c.concept_id: c for c in kg.concepts}
    ptrs: List[ProvenancePointer] = []
    seen = set()
    for cid in concept_ids:
        c = cmap.get(cid)
        if not c:
            continue
        for p in c.citations:
            key = (p.source_id, p.page_number, p.slide_number, p.timestamp_start)
            if key not in seen:
                ptrs.append(p)
                seen.add(key)
    if not ptrs and kg.concepts:
        for p in kg.concepts[0].citations[:2]:
            ptrs.append(p)
    return ptrs[:4]


def _is_duplicate_turn(candidate_text: str, existing_turns: List[VerifiedDialogueTurn]) -> bool:
    norm_cand = re.sub(r"\W+", " ", candidate_text.lower()).strip()
    if not norm_cand:
        return True
    cand_words = set(norm_cand.split())
    for prev in existing_turns:
        norm_prev = re.sub(r"\W+", " ", prev.text.lower()).strip()
        if norm_cand == norm_prev:
            return True
        prev_words = set(norm_prev.split())
        if cand_words and prev_words:
            overlap = len(cand_words & prev_words) / max(len(cand_words | prev_words), 1)
            if overlap >= 0.82:
                return True
    return False


async def write_chapter_dialogue(
    plan: PodcastPlan,
    chapter: ChapterPlan,
    kg: EducationalKnowledgeGraph,
    clusters_by_id: Dict[str, FusedKnowledgeCluster],
    prior_summary: str = "",
    all_course_clusters: Optional[List[FusedKnowledgeCluster]] = None,
    on_round_progress: Optional[Callable[[int, int, int, int], None]] = None,
) -> List[VerifiedDialogueTurn]:
    """
    Stage 4b — Dialogue Writer Agent with Multi-Round Continuation Loop:
    Generates natural, non-repetitive Socratic dialogue calibrated to both
    `chapter.target_turns` and `chapter.target_words` so target durations (e.g., 8 min)
    are faithfully met even with compact 3B local models.
    """
    cmap = {c.concept_id: c for c in kg.concepts}
    chapter_concepts = [cmap[cid] for cid in chapter.concept_ids if cid in cmap]
    if not chapter_concepts and kg.concepts:
        n_ch = max(len(plan.chapters), 1)
        idx0 = ((chapter.chapter_index - 1) * len(kg.concepts)) // n_ch
        idx1 = max(idx0 + 1, (chapter.chapter_index * len(kg.concepts)) // n_ch)
        chapter_concepts = kg.concepts[idx0:idx1] or kg.concepts[:2]

    evidence_block = _format_chapter_evidence(
        chapter=chapter,
        chapter_concepts=chapter_concepts,
        clusters_by_id=clusters_by_id,
        all_course_clusters=all_course_clusters,
    )

    depth_style = (
        "Keep explanations crisp, concrete, and accessible with clear intuition."
        if plan.depth == DepthLevel.OVERVIEW
        else "Walk step-by-step through formulas, derivations, exercises, real cases, dates, and edge cases from the excerpts."
    )

    chapter_target_turns = max(chapter.target_turns, 4)
    chapter_target_words = max(chapter.target_words, chapter_target_turns * 38)
    max_rounds = min(3, max(2, (chapter_target_turns + 3) // 4 + 1))

    turns: List[VerifiedDialogueTurn] = []
    valid_emotions = {e.value for e in EmotionTag}
    valid_emotes = {"!", "?", "bulb", "note"}
    default_cids = [c.concept_id for c in chapter_concepts]
    consecutive_empty = 0

    for round_idx in range(max_rounds):
        total_words = sum(len(t.text.split()) for t in turns)
        if len(turns) >= chapter_target_turns or total_words >= int(chapter_target_words * 0.82):
            break

        remaining_turns = max(2, min(5, chapter_target_turns - len(turns)))
        if len(turns) >= chapter_target_turns:
            remaining_turns = 2

        next_speaker = (
            "teacher"
            if not turns
            else ("teacher" if turns[-1].speaker == SpeakerRole.STUDENT else "student")
        )

        if round_idx == 0:
            round_directive = (
                f"Start Chapter {chapter.chapter_index} ('{chapter.title}') directly with the specific concepts/exercises "
                f"in the evidence—DO NOT open with generic phrases like 'In this chapter we will explore' or 'Dans ce chapitre nous allons explorer'.\n"
                f"Write {remaining_turns} alternating turns starting with `{next_speaker}`."
            )
            recent_transcript = f"Previous chapter transition: {prior_summary or 'Opening of the episode.'}"
        else:
            last_three = "\n".join(
                f"- {t.speaker.value}: {t.text}" for t in turns[-3:]
            )
            round_directive = (
                f"Continue this ongoing conversation naturally from the last turn above.\n"
                f"STRICT ANTI-REPETITION: Do NOT repeat or paraphrase any sentence already spoken! "
                f"Advance deeper into the next step, proof, formula, concrete example, or nuance in the evidence.\n"
                f"Write {remaining_turns} alternating turns starting with `{next_speaker}`."
            )
            recent_transcript = f"ONGOING DIALOGUE (last 3 turns):\n{last_three}"

        # Static system_prompt + evidence prefix unlocks Ollama KV prefix caching across rounds
        system_prompt = (
            "You are the Dialogue Writer Agent for EduCast AI.\n"
            f"{LANG_INSTRUCTIONS[plan.language]}\n"
            "Characters:\n"
            "- `teacher`: Warm, articulate professor. Each teacher turn MUST be 50–75 words (3–4 substantive sentences).\n"
            "- `student`: Curious learner. Each student turn MUST be 20–35 words (1–2 sharp questions or insights).\n"
            f"Style: {depth_style}\n"
            "STRICT GROUNDING RULE: Discuss ONLY facts, formulas, exercises, cases, and numbers present in GROUNDED EVIDENCE.\n"
            "Allowed `emotion`: `explaining`, `curious`, `excited`, `thinking`.\n"
            "Optional `trigger_emote`: `!`, `?`, `bulb`, `note`, or null.\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "turns": [\n'
            "    {\n"
            '      "speaker": "teacher",\n'
            '      "emotion": "explaining",\n'
            '      "text": "...",\n'
            '      "concept_ids": ["c_..."],\n'
            '      "trigger_emote": null\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        user_prompt = (
            f"Chapter {chapter.chapter_index}: {chapter.title} ({chapter.pedagogical_stage})\n\n"
            f"GROUNDED EVIDENCE FROM UPLOADED DOCUMENT:\n{evidence_block}\n\n"
            f"{recent_transcript}\n\n"
            f"ROUND INSTRUCTION:\n{round_directive}"
        )

        raw_turns: List[Dict[str, Any]] = []
        try:
            data = await qwen_client.chat_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.35,
                max_tokens=1100,
            )
            for key in ("turns", "Turns", "dialogue", "script", "messages"):
                val = data.get(key)
                if isinstance(val, list) and len(val) > 0:
                    raw_turns = val
                    break
        except Exception as exc:
            logger.warning(
                "Writer JSON fallback (chapter %s, round %d): %s",
                chapter.title,
                round_idx + 1,
                exc,
            )

        added_this_round = 0
        for idx, item in enumerate(raw_turns):
            if not isinstance(item, dict):
                continue
            txt = _sanitize_spoken_turn(
                str(item.get("text") or item.get("content") or item.get("utterance") or "")
            )
            if not txt or _is_duplicate_turn(txt, turns):
                continue

            fallback_spk = (
                "teacher"
                if not turns
                else ("teacher" if turns[-1].speaker == SpeakerRole.STUDENT else "student")
            )
            spk_raw = str(item.get("speaker") or item.get("role") or fallback_spk).lower().strip()
            speaker = (
                SpeakerRole.STUDENT
                if ("student" in spk_raw or "élève" in spk_raw or "eleve" in spk_raw or "طالب" in spk_raw)
                else SpeakerRole.TEACHER
            )

            emo_raw = str(item.get("emotion", "explaining")).lower().strip()
            if emo_raw not in valid_emotions:
                emo_raw = "curious" if speaker == SpeakerRole.STUDENT else "explaining"

            emote = item.get("trigger_emote")
            if emote not in valid_emotes:
                emote = "?" if (speaker == SpeakerRole.STUDENT and "?" in txt) else ("bulb" if (round_idx == 0 and idx == 0) else None)

            cids = [cid for cid in item.get("concept_ids", []) if cid in cmap] or default_cids

            turns.append(
                VerifiedDialogueTurn(
                    turn_id=f"t_{chapter.chapter_index}_{len(turns) + 1}_{uuid.uuid4().hex[:6]}",
                    chapter=chapter.title,
                    speaker=speaker,
                    emotion=EmotionTag(emo_raw),
                    text=txt,
                    concept_ids=cids,
                    citations=_resolve_turn_citations(cids, kg),
                    trigger_emote=emote,  # type: ignore[arg-type]
                )
            )
            added_this_round += 1

        if added_this_round == 0:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break
        else:
            consecutive_empty = 0

        total_words = sum(len(t.text.split()) for t in turns)
        if on_round_progress is not None:
            on_round_progress(len(turns), chapter_target_turns, total_words, chapter_target_words)

    return turns


async def regenerate_turn_with_feedback(
    turn: VerifiedDialogueTurn,
    language: LanguageCode,
    failing_claims: List[str],
    evidence_passages: List[str],
) -> VerifiedDialogueTurn:
    """
    Targeted regeneration triggered by the Stage 4c Critic Agent when a turn's
    Groundedness Score G(t) falls below CRITIC_ACCEPT_THRESHOLD.
    """
    system_prompt = (
        "You are the Dialogue Writer Agent revising a single podcast turn after the Verification Critic "
        "flagged unsupported or inaccurate claims.\n"
        f"{LANG_INSTRUCTIONS[language]}\n"
        "Rewrite ONLY this single spoken turn so that EVERY factual statement is 100% entailed by the "
        "Grounded Evidence below. Keep the natural conversational tone of the speaker and stay within 2–3 sentences.\n"
        'Return ONLY valid JSON: {"text": "...", "emotion": "explaining|curious|excited|thinking"}'
    )
    user_prompt = (
        f"Speaker: {turn.speaker.value}\n"
        f"Chapter: {turn.chapter}\n"
        f"Original Turn: {turn.text}\n\n"
        f"Flagged Unsupported Claims:\n- " + "\n- ".join(failing_claims) + "\n\n"
        f"Authoritative Grounded Evidence:\n" + "\n---\n".join(evidence_passages[:4])
    )
    data = await qwen_client.chat_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.15,
        max_tokens=450,
    )
    new_text = _sanitize_spoken_turn(str(data.get("text", ""))) or turn.text
    emo_raw = str(data.get("emotion", turn.emotion.value)).lower().strip()
    valid_emotions = {e.value for e in EmotionTag}
    new_emo = EmotionTag(emo_raw) if emo_raw in valid_emotions else turn.emotion

    updated = turn.model_copy(deep=True)
    updated.text = new_text
    updated.emotion = new_emo
    return updated
