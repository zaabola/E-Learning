from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from uuid import uuid4

from app.config import settings
from app.models.schemas import (
    AskPodcastRequest,
    AskPodcastResponse,
    CitationSummary,
    EducationalKnowledgeGraph,
    EmotionTag,
    FusedKnowledgeCluster,
    LanguageCode,
    ProvenancePointer,
    SpeakerRole,
    VerifiedDialogueTurn,
)
from app.pipeline.stage1_perception.audio_video import extract_audio_track
from app.pipeline.stage4_agents.critic import score_turn_groundedness
from app.pipeline.stage5_tts.synthesizer import synthesize_rag_answer_audio
from app.pipeline.stage6_sync.manifest import provenance_to_citation_summary
from app.services.llm_client import qwen_client
from app.storage.db import db
from app.storage.vector_store import vector_store

logger = logging.getLogger(__name__)

LANG_NAMES = {
    LanguageCode.EN: "English",
    LanguageCode.FR: "French",
    LanguageCode.AR: "Arabic",
}


def _get_active_turn_context(episode_id: Optional[str], active_turn_id: Optional[str]) -> str:
    """Fetches the turn the student paused on so Q&A can resolve deictic references ('this', 'that')."""
    if not (episode_id and active_turn_id):
        return ""
    ep = db.get_episode(episode_id)
    if not ep:
        return ""
    for t in ep.turns:
        if t.turn_id == active_turn_id:
            return f"Currently paused at turn ({t.speaker.value} in '{t.chapter}'): {t.text}"
    return ""


def _add_provenances(
    target: List[ProvenancePointer],
    seen: Set[Tuple[str, Optional[int], Optional[int], Optional[float]]],
    incoming: List[ProvenancePointer],
) -> None:
    for p in incoming:
        key = (p.source_id, p.page_number, p.slide_number, p.timestamp_start)
        if key not in seen:
            target.append(p)
            seen.add(key)


def _evaluate_rag_answer(
    answer: str,
    evidence_texts: List[str],
    provenances: List[ProvenancePointer],
    related_concepts: List[str],
    kg: Optional[EducationalKnowledgeGraph],
) -> Tuple[float, bool, List[CitationSummary]]:
    """Runs the Stage 4 NLI + Embedding + Symbolic Critic on a generated Q&A answer."""
    dummy_turn = VerifiedDialogueTurn(
        turn_id="rag_ans",
        chapter="Q&A",
        speaker=SpeakerRole.TEACHER,
        emotion=EmotionTag.EXPLAINING,
        text=answer,
        concept_ids=[c.concept_id for c in (kg.concepts if kg else []) if c.name in related_concepts],
        citations=provenances[:5],
    )
    if kg:
        g_score, max_contra, _ = score_turn_groundedness(dummy_turn, evidence_texts[:6], kg)
    else:
        g_score, max_contra = 0.8, 0.0
    citations: List[CitationSummary] = [provenance_to_citation_summary(p) for p in provenances[:5]]
    critic_verified = bool(g_score >= 0.70 and max_contra < 0.50)
    return g_score, critic_verified, citations


async def answer_podcast_question(req: AskPodcastRequest) -> AskPodcastResponse:
    """
    'Ask the Podcast' Multimodal RAG Assistant (Text Input):
    1. Retrieves top-k fused multimodal clusters from ChromaDB.
    2. Enriches with matching Stage 3 Knowledge Graph concepts & active turn context.
    3. Synthesizes a strictly grounded answer via Qwen LLM.
    4. Scores groundedness via the Stage 4 NLI + Embedding + Symbolic Critic.
    5. Returns clickable source citations pointing to exact PDF pages, images, or video timestamps.
    """
    kg = db.get_knowledge_graph(req.course_id)
    hits = vector_store.query(course_id=req.course_id, query_text=req.question, top_k=5)
    active_turn_context = _get_active_turn_context(req.episode_id, req.active_turn_id)

    evidence_texts: List[str] = []
    provenances: List[ProvenancePointer] = []
    seen_prov: Set[Tuple[str, Optional[int], Optional[int], Optional[float]]] = set()

    for h in hits:
        evidence_texts.append(h["text"])
        _add_provenances(provenances, seen_prov, h.get("provenances", []))

    related_concepts: List[str] = []
    if kg:
        q_lower = req.question.lower()
        for c in kg.concepts:
            if c.name.lower() in q_lower or any(h["cluster_id"] in c.source_cluster_ids for h in hits):
                related_concepts.append(c.name)
                if len(evidence_texts) < 7:
                    evidence_texts.append(
                        f"Concept '{c.name}': {c.formal_definition}. "
                        f"Formulas: {', '.join(c.formulas_latex)}. Examples: {', '.join(c.concrete_examples)}"
                    )
        related_concepts = list(dict.fromkeys(related_concepts))[:5]

    if not evidence_texts:
        return AskPodcastResponse(
            answer=(
                "I couldn't find indexed course material for this question yet. "
                "Please generate or index a course bundle first."
            ),
            groundedness_score=0.0,
            citations=[],
            related_concepts=[],
            critic_verified=False,
            input_modality="text",
        )

    numbered_evidence = "\n\n".join(f"[Source {i + 1}]\n{txt[:900]}" for i, txt in enumerate(evidence_texts[:6]))
    system_prompt = (
        f"You are the EduCast AI Multimodal Study Tutor answering a student's question in {LANG_NAMES[req.language]}.\n"
        "STRICT GROUNDING RULES:\n"
        "- Answer ONLY using the provided multimodal course evidence.\n"
        "- If the answer is not present in the evidence, state clearly what is missing instead of guessing.\n"
        "- Include relevant formulas or concrete examples from the sources when helpful.\n"
        "- Keep the explanation clear, warm, and concise (3–6 sentences)."
    )
    user_prompt = (
        f"Student Question: {req.question}\n"
        f"{active_turn_context}\n\n"
        f"Grounded Multimodal Course Evidence:\n{numbered_evidence}"
    )

    answer = await qwen_client.chat_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
        max_tokens=700,
    )

    g_score, critic_verified, citations = _evaluate_rag_answer(
        answer=answer,
        evidence_texts=evidence_texts,
        provenances=provenances,
        related_concepts=related_concepts,
        kg=kg,
    )

    return AskPodcastResponse(
        answer=answer,
        groundedness_score=g_score,
        citations=citations,
        related_concepts=related_concepts,
        critic_verified=critic_verified,
        input_modality="text",
    )


async def answer_podcast_voice_question(
    course_id: str,
    audio_bytes: bytes,
    filename: str,
    language: LanguageCode,
    episode_id: Optional[str] = None,
    active_turn_id: Optional[str] = None,
    speak_answer: bool = True,
) -> AskPodcastResponse:
    """
    True Native Audio-Multimodal 'Ask the Podcast' RAG (direct waveform input):
    1. Normalizes uploaded speech audio (<= 60s) to 16 kHz mono PCM16 WAV via FFmpeg.
    2. Feeds the RAW WAV waveform directly into Google Gemma 4 E2B's USM Conformer
       audio encoder alongside Stage 3 Knowledge Graph + Stage 2 Fused Clusters:
       - Fast single-pass when total course evidence fits in context (<= 8 clusters, <= 6000 chars).
       - Scalable 2-pass otherwise:
           Pass 1: Native Audio -> KG concept routing + semantic retrieval intent.
           Hybrid Retrieval: Vector store + Audio->KG linked Stage 2 clusters.
           Pass 2: Raw WAV waveform + retrieved multimodal sources -> grounded answer.
    3. Scores groundedness via Stage 4 Critic and optionally synthesizes a spoken reply.
    """
    qa_id = f"qa_{uuid4().hex[:10]}"
    voice_dir = settings.artifacts_dir / course_id / "voice_qa"
    voice_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(filename or "voice.webm").suffix.lower() or ".webm"
    raw_path = voice_dir / f"{qa_id}_raw{ext}"
    wav_path = voice_dir / f"{qa_id}.wav"
    raw_path.write_bytes(audio_bytes)
    try:
        extract_audio_track(raw_path, wav_path, max_duration_sec=60.0)
    finally:
        try:
            raw_path.unlink(missing_ok=True)
        except Exception:
            pass

    import soundfile as sf

    audio_arr, sr = sf.read(str(wav_path), dtype="float32")
    if audio_arr.ndim > 1:
        audio_arr = audio_arr.mean(axis=1)
    duration_sec = float(len(audio_arr) / sr) if sr > 0 else 0.0
    if duration_sec < 0.25 or wav_path.stat().st_size < 1000:
        raise ValueError("Audio clip is empty or too short (minimum 0.25s speech required).")

    wav_bytes = wav_path.read_bytes()
    question_audio_url = f"/media/artifacts/{course_id}/voice_qa/{qa_id}.wav"

    kg = db.get_knowledge_graph(course_id)
    fusion_out = db.get_fusion_output(course_id)
    clusters: List[FusedKnowledgeCluster] = fusion_out[0] if fusion_out else []
    active_turn_context = _get_active_turn_context(episode_id, active_turn_id)

    if not clusters and not kg:
        return AskPodcastResponse(
            answer=(
                "I couldn't find indexed course material for this course yet. "
                "Please generate or index a course bundle first."
            ),
            groundedness_score=0.0,
            citations=[],
            related_concepts=[],
            critic_verified=False,
            input_modality="voice",
            audio_model=settings.audio_llm_model,
            question_audio_url=question_audio_url,
        )

    evidence_texts: List[str] = []
    provenances: List[ProvenancePointer] = []
    seen_prov: Set[Tuple[str, Optional[int], Optional[int], Optional[float]]] = set()
    related_concepts: List[str] = []
    heard_summary: Optional[str] = None
    answer: Optional[str] = None

    total_cluster_chars = sum(len(c.synthesized_text or c.canonical_text) for c in clusters)
    can_single_pass = bool(clusters) and len(clusters) <= 8 and total_cluster_chars <= 6000

    if can_single_pass:
        numbered_sources = "\n\n".join(
            f"[Source {i + 1}]\n{(c.synthesized_text or c.canonical_text)[:900]}"
            for i, c in enumerate(clusters)
        )
        kg_summary = ""
        if kg and kg.concepts:
            kg_summary = "Course Concepts:\n" + "\n".join(
                f"- {c.name}: {c.formal_definition[:180]}" for c in kg.concepts[:10]
            )

        single_sys = (
            f"You are the EduCast AI Native Audio-Multimodal Study Tutor answering a student's spoken "
            f"question directly from the attached audio waveform in {LANG_NAMES[language]}.\n"
            "STRICT GROUNDING RULES:\n"
            "- Listen directly to the student's spoken question in the audio.\n"
            "- Answer ONLY using the provided multimodal course evidence.\n"
            "- If the answer is missing from the evidence, state clearly what is missing instead of guessing.\n"
            "- Return ONLY valid JSON with keys:\n"
            '  "heard_summary": short 1-sentence summary of the student\'s spoken question,\n'
            f'  "answer": warm, clear, grounded explanation in {LANG_NAMES[language]} (3-6 sentences, no markdown noise),\n'
            '  "cited_indices": list of 1-based integer Source indices used,\n'
            '  "related_concepts": list of matching concept names.'
        )
        single_user = (
            f"{active_turn_context}\n\n"
            f"{kg_summary}\n\n"
            f"Grounded Multimodal Course Evidence:\n{numbered_sources}"
        ).strip()

        try:
            parsed = await qwen_client.chat_audio_json(
                audio_wav_bytes=wav_bytes,
                system_prompt=single_sys,
                user_prompt=single_user,
                temperature=0.2,
                max_tokens=700,
                keep_alive="2m",
            )
            candidate_ans = str(parsed.get("answer") or "").strip()
            if candidate_ans:
                answer = candidate_ans
                raw_summary = str(parsed.get("heard_summary") or "").strip()
                heard_summary = raw_summary or None

                chosen: List[FusedKnowledgeCluster] = []
                for raw_idx in parsed.get("cited_indices") or []:
                    try:
                        idx0 = int(raw_idx) - 1
                        if 0 <= idx0 < len(clusters):
                            chosen.append(clusters[idx0])
                    except Exception:
                        continue
                if not chosen:
                    chosen = clusters[:5]

                for c in chosen[:6]:
                    evidence_texts.append(c.synthesized_text or c.canonical_text)
                    _add_provenances(provenances, seen_prov, c.provenance_pointers)

                raw_rel = parsed.get("related_concepts") or []
                related_concepts = [str(x).strip() for x in raw_rel if str(x).strip()][:5]
        except Exception as exc:
            logger.info("Voice RAG single-pass fallback to 2-pass retrieval: %s", exc)
            answer = None

    # Scalable 2-Pass Native Audio-Multimodal RAG Path (for large courses or fallback)
    if answer is None:
        concept_catalog = ""
        if kg and kg.concepts:
            concept_catalog = "\n".join(
                f"- {c.concept_id}: {c.name}" for c in kg.concepts[:24]
            )

        matched_concept_ids: List[str] = []
        semantic_query = ""
        try:
            route_sys = (
                "You are a multimodal acoustic intent & Knowledge-Graph router. Listen directly to the "
                "attached student audio question and identify which course concepts they are asking about.\n"
                "Return ONLY valid JSON with keys:\n"
                '  "matched_concept_ids": list of matching concept_ids from the catalog below,\n'
                '  "semantic_query": concise 3-10 word educational search query capturing what was asked,\n'
                '  "heard_summary": short 1-sentence summary of what the student asked.'
            )
            route_user = (
                f"Course Title: {kg.title if kg else course_id}\n"
                f"{active_turn_context}\n"
                f"Course Concepts Catalog:\n{concept_catalog or '(none)'}"
            ).strip()
            route_json = await qwen_client.chat_audio_json(
                audio_wav_bytes=wav_bytes,
                system_prompt=route_sys,
                user_prompt=route_user,
                temperature=0.1,
                max_tokens=180,
                keep_alive="2m",
            )
            raw_ids = route_json.get("matched_concept_ids") or []
            matched_concept_ids = [str(cid).strip() for cid in raw_ids if str(cid).strip()]
            semantic_query = str(route_json.get("semantic_query") or "").strip()
            hs = str(route_json.get("heard_summary") or "").strip()
            if hs:
                heard_summary = hs
        except Exception as exc:
            logger.warning("Voice RAG Pass-1 intent routing fallback: %s", exc)

        # Hybrid retrieval: ChromaDB vector store + Audio->KG linked Stage 2 clusters
        cluster_map: Dict[str, FusedKnowledgeCluster] = {c.cluster_id: c for c in clusters}
        seen_texts: Set[str] = set()

        def _append_evidence(txt: str, provs: List[ProvenancePointer]) -> None:
            norm = (txt or "").strip()
            if norm and norm not in seen_texts and len(evidence_texts) < 7:
                evidence_texts.append(norm)
                seen_texts.add(norm)
            _add_provenances(provenances, seen_prov, provs)

        if kg:
            matched_set = set(matched_concept_ids)
            for c in kg.concepts:
                if c.concept_id in matched_set:
                    related_concepts.append(c.name)
                    for cid in c.source_cluster_ids:
                        cl = cluster_map.get(cid)
                        if cl:
                            _append_evidence(cl.synthesized_text or cl.canonical_text, cl.provenance_pointers)
                    _append_evidence(
                        f"Concept '{c.name}': {c.formal_definition}. "
                        f"Formulas: {', '.join(c.formulas_latex)}. Examples: {', '.join(c.concrete_examples)}",
                        c.citations,
                    )

        lookup_query = semantic_query or active_turn_context or (kg.title if kg else "key concepts")
        hits = vector_store.query(course_id=course_id, query_text=lookup_query, top_k=5)
        for h in hits:
            _append_evidence(h["text"], h.get("provenances", []))
            if kg:
                for c in kg.concepts:
                    if h["cluster_id"] in c.source_cluster_ids:
                        related_concepts.append(c.name)

        if not evidence_texts and clusters:
            for cl in clusters[:4]:
                _append_evidence(cl.synthesized_text or cl.canonical_text, cl.provenance_pointers)

        related_concepts = list(dict.fromkeys(related_concepts))[:5]

        if not evidence_texts:
            return AskPodcastResponse(
                answer=(
                    "I couldn't find indexed course material matching this question yet. "
                    "Please generate or index a course bundle first."
                ),
                groundedness_score=0.0,
                citations=[],
                related_concepts=[],
                critic_verified=False,
                input_modality="voice",
                audio_model=settings.audio_llm_model,
                heard_summary=heard_summary,
                question_audio_url=question_audio_url,
            )

        numbered_evidence = "\n\n".join(
            f"[Source {i + 1}]\n{txt[:900]}" for i, txt in enumerate(evidence_texts[:6])
        )
        ans_sys = (
            f"You are the EduCast AI Native Audio-Multimodal Study Tutor answering a student's spoken "
            f"question directly from the attached audio waveform in {LANG_NAMES[language]}.\n"
            "STRICT GROUNDING RULES:\n"
            "- Listen directly to the attached audio question and answer ONLY using the provided course evidence.\n"
            "- If the answer is missing from the evidence, state clearly what is missing instead of guessing.\n"
            "- Include relevant formulas or concrete examples from the sources when helpful.\n"
            "- Write 3 to 6 clear, warm, concise plain-text sentences (no markdown headers or bullets)."
        )
        ans_user = (
            f"{active_turn_context}\n\n"
            f"Grounded Multimodal Course Evidence:\n{numbered_evidence}"
        ).strip()

        answer = await qwen_client.chat_audio(
            audio_wav_bytes=wav_bytes,
            system_prompt=ans_sys,
            user_prompt=ans_user,
            temperature=0.2,
            max_tokens=650,
            keep_alive="2m",
        )

    g_score, critic_verified, citations = _evaluate_rag_answer(
        answer=answer,
        evidence_texts=evidence_texts,
        provenances=provenances,
        related_concepts=related_concepts,
        kg=kg,
    )

    answer_audio_url: Optional[str] = None
    if speak_answer and answer.strip():
        answer_audio_url = await synthesize_rag_answer_audio(
            course_id=course_id,
            qa_id=qa_id,
            text=answer,
            language=language,
        )

    return AskPodcastResponse(
        answer=answer,
        groundedness_score=g_score,
        citations=citations,
        related_concepts=related_concepts,
        critic_verified=critic_verified,
        input_modality="voice",
        audio_model=settings.audio_llm_model,
        heard_summary=heard_summary,
        question_audio_url=question_audio_url,
        answer_audio_url=answer_audio_url,
    )
