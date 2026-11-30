from __future__ import annotations

import logging
from typing import List, Optional

from app.models.schemas import (
    ChapterPlan,
    DepthLevel,
    EducationalKnowledgeGraph,
    LanguageCode,
    PodcastPlan,
)
from app.services.llm_client import qwen_client

logger = logging.getLogger(__name__)

LANG_NAMES = {
    LanguageCode.EN: "English",
    LanguageCode.FR: "French",
    LanguageCode.AR: "Arabic",
}

WORDS_PER_MIN = 145  # Calibrated to Edge-TTS speech rate + 0.35s inter-turn pauses

STAGE_TITLES_LOCALIZED = {
    LanguageCode.EN: {
        "foundations": "Foundations",
        "core_mechanics": "Core Mechanics",
        "edge_cases_and_examples": "Worked Examples & Applications",
        "synthesis": "Synthesis & Takeaways",
    },
    LanguageCode.FR: {
        "foundations": "Fondements",
        "core_mechanics": "Mécanismes clés",
        "edge_cases_and_examples": "Exemples détaillés & Applications",
        "synthesis": "Synthèse & Points clés",
    },
    LanguageCode.AR: {
        "foundations": "الأساسيات",
        "core_mechanics": "الآليات الأساسية",
        "edge_cases_and_examples": "أمثلة وتطبيقات عملية",
        "synthesis": "الخلاصة وأهم النقاط",
    },
}


def _stage_sequence(n_chapters: int) -> List[str]:
    if n_chapters <= 2:
        return ["foundations", "synthesis"][:n_chapters]
    if n_chapters == 3:
        return ["foundations", "core_mechanics", "synthesis"]
    if n_chapters == 4:
        return ["foundations", "core_mechanics", "edge_cases_and_examples", "synthesis"]
    return ["foundations", "core_mechanics", "core_mechanics", "edge_cases_and_examples", "synthesis"]


def _partition_concepts(ordered_ids: List[str], n_chapters: int) -> List[List[str]]:
    if not ordered_ids:
        return [[] for _ in range(n_chapters)]
    buckets: List[List[str]] = [[] for _ in range(n_chapters)]
    if len(ordered_ids) >= n_chapters:
        for i, cid in enumerate(ordered_ids):
            b_idx = min(n_chapters - 1, (i * n_chapters) // len(ordered_ids))
            buckets[b_idx].append(cid)
    else:
        for b_idx in range(n_chapters):
            buckets[b_idx] = [ordered_ids[b_idx % len(ordered_ids)]]
    return buckets


def _rebalance_budgets(
    chapters: List[ChapterPlan],
    total_target_turns: int,
    target_total_words: int,
) -> List[ChapterPlan]:
    n = max(len(chapters), 1)
    base_turns, rem_turns = divmod(total_target_turns, n)
    base_words, rem_words = divmod(target_total_words, n)

    for idx, ch in enumerate(chapters):
        ch.chapter_index = idx + 1
        ch.target_turns = base_turns + (1 if idx < rem_turns else 0)
        ch.target_words = base_words + (1 if idx < rem_words else 0)
    return chapters


async def plan_podcast_episode(
    kg: EducationalKnowledgeGraph,
    language: LanguageCode,
    depth: DepthLevel,
    target_duration_min: float,
    focus_prompt: Optional[str] = None,
    enable_dag_ordering: bool = True,
) -> PodcastPlan:
    """
    Stage 4a — Planner Agent:
    Uses the Stage 3 DAG topological order and enforces deterministic chapter,
    turn, and word budgets calibrated to `target_duration_min` (~150 words/min).
    """
    concept_map = {c.concept_id: c for c in kg.concepts}
    ordered_ids = (
        kg.topological_order
        if (enable_dag_ordering and kg.topological_order)
        else [c.concept_id for c in kg.concepts]
    )
    ordered_concepts = [concept_map[cid] for cid in ordered_ids if cid in concept_map]

    # Calibrated exact duration targets (no artificial cap at 18 or shrinking for OVERVIEW)
    target_total_words = max(250, int(round(target_duration_min * WORDS_PER_MIN)))
    total_target_turns = max(6, int(round(target_duration_min * 3.4)))
    min_chapters = (
        2
        if target_duration_min <= 3.0
        else (3 if target_duration_min <= 5.5 else (4 if target_duration_min <= 9.5 else 5))
    )
    target_chapters = min_chapters

    system_prompt = (
        f"You are the Pedagogical Planner Agent for EduCast AI, an interactive two-host educational podcast.\n"
        f"Write chapter titles and episode title in {LANG_NAMES[language]}.\n"
        f"Use exact, grammatically correct terminology copied from the provided Document Sections & Concepts; never invent non-existent words in chapter titles.\n"
        f"Organize the concepts into EXACTLY {target_chapters} distinct logical chapters following pedagogical scaffolding:\n"
        f"  1. 'foundations' (core intuitions & definitions)\n"
        f"  2. 'core_mechanics' (deep mechanisms, formulas, derivations)\n"
        f"  3. 'edge_cases_and_examples' (worked exercises, real cases, pitfalls)\n"
        f"  4. 'synthesis' (big picture takeaway)\n"
        f"CRITICAL: Respect the topological prerequisite order and distribute concepts across all {target_chapters} chapters.\n"
        f"Target total turns across all chapters: {total_target_turns} turns (~{target_total_words} words).\n"
        f"Return ONLY valid JSON:\n"
        "{\n"
        '  "episode_title": "...",\n'
        '  "chapters": [\n'
        "    {\n"
        '      "chapter_index": 1,\n'
        '      "title": "...",\n'
        '      "pedagogical_stage": "foundations",\n'
        '      "concept_ids": ["c_..."],\n'
        '      "target_turns": 7,\n'
        '      "learning_objectives": ["..."]\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    user_prompt = (
        f"Topic from Document: {ordered_concepts[0].name if ordered_concepts else kg.title}\n"
        f"Depth: {depth.value}\n"
        f"Target Duration: {target_duration_min} minutes ({total_target_turns} turns, ~{target_total_words} words across {target_chapters} chapters)\n"
        f"Focus Prompt: {focus_prompt or 'Cover all major sections, formulas, exercises, and conclusions of the document'}\n\n"
        f"Document Sections & Concepts (in {'DAG topological' if enable_dag_ordering else 'raw'} order):\n"
        + "\n".join(
            f"- {c.concept_id}: {c.name} — {c.formal_definition[:180]}"
            for c in ordered_concepts
        )
    )

    data: dict = {}
    try:
        data = await qwen_client.chat_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.25,
            max_tokens=1600,
        )
    except Exception as exc:
        logger.warning("Planner JSON fallback triggered: %s", exc)

    valid_stages = {"foundations", "core_mechanics", "edge_cases_and_examples", "synthesis"}
    raw_chapters = data.get("chapters", []) if isinstance(data, dict) else []
    chapters: List[ChapterPlan] = []

    for idx, ch in enumerate(raw_chapters):
        if not isinstance(ch, dict):
            continue
        stage = str(ch.get("pedagogical_stage", "core_mechanics"))
        if stage not in valid_stages:
            stage = "foundations" if idx == 0 else "core_mechanics"
        cids = [cid for cid in ch.get("concept_ids", []) if cid in concept_map]
        chapters.append(
            ChapterPlan(
                chapter_index=idx + 1,
                title=str(ch.get("title", f"Chapter {idx + 1}")).strip() or f"Chapter {idx + 1}",
                pedagogical_stage=stage,  # type: ignore[arg-type]
                concept_ids=cids,
                target_turns=max(4, int(ch.get("target_turns", 6))),
                learning_objectives=[str(x) for x in ch.get("learning_objectives", [])],
            )
        )

    if len(chapters) > target_chapters:
        chapters = chapters[:target_chapters]

    # Post-LLM Deterministic Enforcement: guarantee >= min_chapters distinct chapters
    if len(chapters) < min_chapters:
        stages = _stage_sequence(min_chapters)
        partitions = _partition_concepts(ordered_ids, min_chapters)
        labels = STAGE_TITLES_LOCALIZED.get(language, STAGE_TITLES_LOCALIZED[LanguageCode.EN])
        enforced: List[ChapterPlan] = []

        for idx in range(min_chapters):
            st = stages[idx]
            part_cids = partitions[idx]
            lead_name = concept_map[part_cids[0]].name if part_cids and part_cids[0] in concept_map else kg.title
            existing_title = chapters[idx].title if idx < len(chapters) else ""
            title = existing_title or f"{labels[st]} : {lead_name}"
            objs = chapters[idx].learning_objectives if idx < len(chapters) else []
            enforced.append(
                ChapterPlan(
                    chapter_index=idx + 1,
                    title=title,
                    pedagogical_stage=st,  # type: ignore[arg-type]
                    concept_ids=part_cids,
                    target_turns=4,
                    learning_objectives=objs,
                )
            )
        chapters = enforced

    # Ensure distinct concept coverage across chapters and that every concept appears at least once
    if ordered_ids:
        all_identical = len(chapters) > 1 and len({tuple(ch.concept_ids) for ch in chapters}) == 1
        any_empty = any(not ch.concept_ids for ch in chapters)
        if all_identical or any_empty:
            partitions = _partition_concepts(ordered_ids, len(chapters))
            for idx, ch in enumerate(chapters):
                ch.concept_ids = partitions[idx]
        else:
            assigned = {cid for ch in chapters for cid in ch.concept_ids}
            missing = [cid for cid in ordered_ids if cid not in assigned]
            for m_idx, cid in enumerate(missing):
                chapters[m_idx % len(chapters)].concept_ids.append(cid)

    chapters = _rebalance_budgets(chapters, total_target_turns, target_total_words)

    episode_title = str(data.get("episode_title") or "").strip() if isinstance(data, dict) else ""
    if not episode_title:
        episode_title = f"EduCast : {kg.title}"

    return PodcastPlan(
        episode_title=episode_title,
        language=language,
        depth=depth,
        chapters=chapters,
    )
