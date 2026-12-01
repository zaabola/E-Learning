"""EduCast AI Podcast Studio Service (`Models/EduCast/educast_service.py`).

Integrates teammate Ella Hemdana's 6-stage `origin/podcast` (EduCast AI) pipeline
into the E-Learning RPG inside Willowbrook's EDUCAST RADIO building:
  - Stage 1: Course notes + PyMuPDF page-by-page extraction (provenance-linked)
  - Stage 2: Lexical/semantic concept clustering & page citation alignment
  - Stage 3: Topological Prerequisite Knowledge Graph DAG (cycle-breaking)
  - Stage 4: Two-host Socratic Dialogue Writer (using existing Stage-4 Llama-3.1-8B
             with zero extra GPU VRAM, or grounded template synthesis offline) +
             Critic Guardrail (atomic claims + symbolic/numeric fidelity + DAG order)
  - Stage 5: Multilingual Expressive Neural TTS via `edge-tts` (EN / FR / AR) +
             exact MP3 duration measurement (`mutagen`), with Web Speech fallback
  - Stage 6: Synchronized GBA Broadcast Manifest + Ask-the-Podcast RAG Q&A
"""

from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from datetime import datetime, timezone
import json
import math
import os
import re
import threading
import time
import unicodedata
import uuid

EDUCAST_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.dirname(EDUCAST_ROOT)
REPO_ROOT = os.path.dirname(MODELS_DIR)
AUDIO_DIR = os.path.join(EDUCAST_ROOT, "audio")
EPISODES_DIR = os.path.join(EDUCAST_ROOT, "episodes")

VOICE_CATALOG = {
    "en": {
        "teacher": "en-US-GuyNeural",
        "student": "en-US-JennyNeural",
        "fallback_teacher": "en-US-AriaNeural",
        "fallback_student": "en-US-ChristopherNeural",
    },
    "fr": {
        "teacher": "fr-FR-HenriNeural",
        "student": "fr-FR-EloiseNeural",
        "fallback_teacher": "fr-FR-DeniseNeural",
        "fallback_student": "fr-CA-AntoineNeural",
    },
    "ar": {
        "teacher": "ar-SA-HamedNeural",
        "student": "ar-SA-ZariyahNeural",
        "fallback_teacher": "ar-EG-ShakirNeural",
        "fallback_student": "ar-EG-SalmaNeural",
    },
}

EMOTION_PROSODY = {
    "explaining": ("+0%", "+0Hz"),
    "curious": ("+4%", "+2Hz"),
    "excited": ("+6%", "+3Hz"),
    "thinking": ("-5%", "-1Hz"),
}

STAGE_TITLES = {
    "en": {
        "foundations": "Foundations",
        "core_mechanics": "Core Mechanics",
        "examples": "Worked Examples & Takeaways",
        "synthesis": "Synthesis & Review",
    },
    "fr": {
        "foundations": "Fondements",
        "core_mechanics": "Mécanismes clés",
        "examples": "Exemples & Applications",
        "synthesis": "Synthèse & Points clés",
    },
    "ar": {
        "foundations": "الأساسيات",
        "core_mechanics": "الآليات الأساسية",
        "examples": "أمثلة وتطبيقات عملية",
        "synthesis": "الخلاصة وأهم النقاط",
    },
}

LANG_NAMES = {"en": "English", "fr": "French", "ar": "Arabic"}

_PHATIC_RE = re.compile(
    r"^(?:yes|yeah|right|exactly|great question|interesting|wow|got it|makes sense|totally|"
    r"oui|exactement|bonne question|super|d'accord|merci|très bien|"
    r"نعم|صحيح|سؤال رائع|ممتاز|شكراً|فهمت)[\s!.,؟?]*$",
    flags=re.IGNORECASE | re.UNICODE,
)


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(text or "")) if not unicodedata.combining(c)
    )


def _clean_for_speech(text: str) -> str:
    """Normalizes LaTeX, markdown, and SSML-unsafe chars so Edge-TTS never rejects a turn."""
    cleaned = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", str(text or ""))
    cleaned = cleaned.replace("$", "")
    cleaned = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1 over \2", cleaned)
    cleaned = re.sub(
        r"\\(?:alpha|beta|gamma|theta|lambda|sigma|delta|omega)",
        lambda m: m.group(0)[1:],
        cleaned,
    )
    cleaned = re.sub(r"\\[A-Za-z]+", " ", cleaned)
    cleaned = cleaned.replace("<", " ").replace(">", " ").replace("&", " and ")
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _detect_speech_language(text: str, requested_lang: str) -> str:
    if requested_lang in ("en", "fr", "ar"):
        return requested_lang
    if re.search(r"[\u0600-\u06FF]", text or ""):
        return "ar"
    if re.search(r"[éèêëàâçùûîïôœ]", text or "", flags=re.IGNORECASE):
        return "fr"
    return "en"


def _has_edge_tts() -> bool:
    try:
        import edge_tts  # noqa: F401

        return True
    except Exception:
        return False


def _has_pymupdf() -> bool:
    try:
        import pymupdf  # noqa: F401

        return True
    except Exception:
        try:
            import fitz  # noqa: F401

            return True
        except Exception:
            return False


def extract_atomic_claims(text: str) -> list[str]:
    """Splits a dialogue turn into verifiable atomic declarative claims."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", str(text or "").strip()) if s.strip()]
    claims: list[str] = []
    for s in sentences:
        if len(s.split()) < 4:
            continue
        if _PHATIC_RE.match(s):
            continue
        if (s.endswith("?") or s.endswith("؟")) and len(s.split()) <= 14:
            continue
        if len(s.split()) > 18:
            sub = [
                c.strip(" ,;")
                for c in re.split(r";\s+|,\s+(?:and|while|whereas|but)\s+", s, flags=re.IGNORECASE)
                if len(c.strip().split()) >= 4
            ]
            if sub:
                claims.extend(sub)
                continue
        claims.append(s)
    return claims


def _extract_symbolic_tokens(text: str) -> set[str]:
    nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", str(text or ""))
    syms = re.findall(r"\\[A-Za-z]+", str(text or ""))
    return {t.lower() for t in nums + syms}


def _tokens_set(text: str) -> set[str]:
    norm = _strip_accents(str(text or "")).lower()
    return {w for w in re.findall(r"[a-z0-9\u0600-\u06FF]{3,}", norm)}


def _extract_pdf_page_texts(pdf_rel_or_abs: str | None, max_pages: int = 32) -> dict[int, str]:
    """Reads per-page text snippets from a course PDF if present on disk."""
    if not pdf_rel_or_abs:
        return {}
    cand = (
        pdf_rel_or_abs
        if os.path.isabs(pdf_rel_or_abs)
        else os.path.join(REPO_ROOT, pdf_rel_or_abs)
    )
    if not os.path.isfile(cand):
        return {}
    try:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        doc = pymupdf.open(cand)
        out: dict[int, str] = {}
        try:
            for idx in range(min(doc.page_count, max_pages)):
                raw = doc[idx].get_text("text") or ""
                clean = re.sub(r"[ \t]+", " ", raw)
                clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
                if clean:
                    out[idx + 1] = clean[:1800]
        finally:
            doc.close()
        return out
    except Exception:
        return {}


def _topological_sort_concepts(concepts: list[dict]) -> tuple[list[dict], int]:
    """Deterministic Kahn's topological sort on course concept prerequisites with cycle breaking."""
    if not concepts:
        return [], 0
    by_id = {int(c.get("concept_id", i)): c for i, c in enumerate(concepts)}
    ids = sorted(by_id.keys())
    adj: dict[int, set[int]] = {cid: set() for cid in ids}
    indeg: dict[int, int] = {cid: 0 for cid in ids}

    for cid in ids:
        for pre in (by_id[cid].get("prereqs") or []):
            try:
                p = int(pre)
            except Exception:
                continue
            if p in by_id and p != cid and cid not in adj[p]:
                adj[p].add(cid)
                indeg[cid] += 1

    ordered: list[int] = []
    cycles_broken = 0
    remaining = set(ids)
    q = deque(sorted(c for c in ids if indeg[c] == 0))

    while remaining:
        while q:
            cur = q.popleft()
            if cur not in remaining:
                continue
            remaining.remove(cur)
            ordered.append(cur)
            for nxt in sorted(adj[cur]):
                indeg[nxt] -= 1
                if indeg[nxt] <= 0 and nxt in remaining:
                    q.append(nxt)
        if remaining:
            # Break lowest-indegree cycle deterministically
            cycles_broken += 1
            pick = min(sorted(remaining), key=lambda x: (indeg[x], x))
            remaining.remove(pick)
            ordered.append(pick)
            for nxt in sorted(adj[pick]):
                indeg[nxt] -= 1
                if indeg[nxt] <= 0 and nxt in remaining:
                    q.append(nxt)

    return [by_id[cid] for cid in ordered], cycles_broken


def _extract_json_array_or_obj(raw: str):
    cleaned = re.sub(r"^```(?:json)?\s*", "", str(raw or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    for pat in (r"(\{[\s\S]*\})", r"(\[[\s\S]*\])"):
        m = re.search(pat, cleaned)
        if m:
            blob = re.sub(r",\s*([}\]])", r"\1", m.group(1))
            try:
                return json.loads(blob)
            except Exception:
                continue
    return None


class EduCastPodcastService:
    """Orchestrates the 6-stage EduCast AI podcast generation & Ask-the-Podcast RAG pipeline."""

    def __init__(self, llm_orchestrator=None, engine=None):
        self.llm_orchestrator = llm_orchestrator
        self.engine = engine
        self._lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        os.makedirs(AUDIO_DIR, exist_ok=True)
        os.makedirs(EPISODES_DIR, exist_ok=True)

    def get_status(self, active_course_meta: dict | None = None) -> dict:
        meta = active_course_meta or {}
        edge_ok = _has_edge_tts()
        pdf_ok = _has_pymupdf()
        live_llm = bool(
            self.llm_orchestrator is not None
            and getattr(self.llm_orchestrator, "stylizer", None) is not None
            and self.llm_orchestrator.stylizer.is_live()
        )
        llm_name = (
            self.llm_orchestrator.stylizer.short_name
            if live_llm
            else "Grounded Concept Writer"
        )
        cid = str(meta.get("course_id") or "")
        eps = self.list_episodes(course_id=cid or None)
        return {
            "online": True,
            "edge_tts_available": edge_ok,
            "pymupdf_available": pdf_ok,
            "live_llm_available": live_llm,
            "llm_model": llm_name,
            "tts_mode": "edge_tts" if edge_ok else "browser_speech",
            "languages": ["en", "fr", "ar"],
            "depths": ["quick", "standard", "deep"],
            "active_course_id": cid,
            "active_course_title": meta.get("course_title", ""),
            "active_source_file": meta.get("source_file", ""),
            "active_pdf_path": meta.get("source_pdf_path"),
            "saved_episodes_count": len(eps),
            "mode_label": f"EduCast Studio ({'Edge-TTS + ' + llm_name if edge_ok else llm_name})",
        }

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            j = self.jobs.get(job_id)
            return dict(j) if j is not None else None

    def _update_job(self, job_id: str, **kwargs) -> None:
        with self._lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(kwargs)

    def list_episodes(self, course_id: str | None = None) -> list[dict]:
        items: list[dict] = []
        if not os.path.isdir(EPISODES_DIR):
            return items
        dirs = (
            [os.path.join(EPISODES_DIR, course_id)]
            if course_id
            else [
                os.path.join(EPISODES_DIR, d)
                for d in os.listdir(EPISODES_DIR)
                if os.path.isdir(os.path.join(EPISODES_DIR, d))
            ]
        )
        for d in dirs:
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if not fn.endswith(".json"):
                    continue
                fp = os.path.join(d, fn)
                try:
                    with open(fp, "r", encoding="utf-8") as fh:
                        ep = json.load(fh)
                    items.append(ep)
                except Exception:
                    continue
        items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return items

    def get_episode(self, episode_id: str) -> dict | None:
        if not episode_id or not os.path.isdir(EPISODES_DIR):
            return None
        for root, _, files in os.walk(EPISODES_DIR):
            cand = f"{episode_id}.json"
            if cand in files:
                try:
                    with open(os.path.join(root, cand), "r", encoding="utf-8") as fh:
                        return json.load(fh)
                except Exception:
                    return None
        return None

    def _call_live_llm(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 950) -> str | None:
        """Reuses already-loaded Stage-4 Meta-Llama-3.1-8B base instruct weights with zero extra VRAM."""
        orch = self.llm_orchestrator
        if orch is None:
            return None
        stylizer = getattr(orch, "stylizer", None)
        if stylizer is None or not stylizer.is_live():
            return None
        gpu_lock = getattr(orch, "_gpu_lock", None)
        lock_cm = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        try:
            import torch

            with lock_cm:
                tok = stylizer.tokenizer
                mod = stylizer.model
                if tok is None or mod is None:
                    return None
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                prompt_str = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                first_dev = next(mod.parameters()).device
                inputs = tok(prompt_str, return_tensors="pt").to(first_dev)
                with stylizer._base_model_ctx(), torch.inference_mode():
                    out_ids = mod.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.35,
                        top_p=0.90,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
                return tok.decode(gen_ids, skip_special_tokens=True).strip()
        except Exception as exc:
            print(f"  [EduCast] Live LLM call skipped ({exc}); using grounded synthesizer.", flush=True)
            return None

    def _build_course_knowledge_graph(
        self,
        course_id: str,
        course_title: str,
        concepts: list[dict],
        source_file: str,
        source_pdf_path: str | None,
    ) -> tuple[list[dict], dict[int, list[dict]], dict]:
        """Stages 1-3: Extracts PDF page snippets, aligns evidence, and builds a topological DAG."""
        page_texts = _extract_pdf_page_texts(source_pdf_path)
        ordered, cycles_broken = _topological_sort_concepts(concepts or [])

        evidence_by_cid: dict[int, list[dict]] = {}
        edges = []
        raw_units = 0

        for c in ordered:
            cid = int(c.get("concept_id", 0))
            title = str(c.get("title") or c.get("short_title") or f"Concept {cid + 1}")
            bullets = [str(b).strip() for b in (c.get("summary_bullets") or []) if str(b).strip()]
            hint = str(c.get("podcast_hint") or "").strip()
            boss = c.get("boss_open") or []
            rubric = str(boss[0].get("reference") or "") if (boss and isinstance(boss[0], dict)) else ""

            items: list[dict] = []
            for b in bullets:
                raw_units += 1
                items.append({
                    "text": b,
                    "source_file": source_file or "course_notes",
                    "modality": "notes",
                    "page": None,
                })
            if hint:
                raw_units += 1
                items.append({
                    "text": hint,
                    "source_file": source_file or "course_notes",
                    "modality": "summary",
                    "page": None,
                })
            if rubric:
                raw_units += 1
                items.append({
                    "text": rubric,
                    "source_file": source_file or "course_notes",
                    "modality": "rubric",
                    "page": None,
                })

            # Align matching PDF pages lexically to attach concrete page provenance
            if page_texts:
                c_toks = _tokens_set(title + " " + " ".join(bullets[:2]))
                scored_pages = []
                for pnum, ptxt in page_texts.items():
                    p_toks = _tokens_set(ptxt)
                    ov = len(c_toks & p_toks)
                    if ov > 0:
                        scored_pages.append((ov, pnum, ptxt))
                scored_pages.sort(reverse=True)
                for _, pnum, ptxt in scored_pages[:2]:
                    raw_units += 1
                    items.append({
                        "text": ptxt[:420].replace("\n", " "),
                        "source_file": os.path.basename(source_pdf_path or source_file or "course.pdf"),
                        "modality": "pdf",
                        "page": pnum,
                    })

            evidence_by_cid[cid] = items
            for pre in (c.get("prereqs") or []):
                try:
                    p = int(pre)
                    if p != cid:
                        edges.append({"source": p, "target": cid})
                except Exception:
                    pass

        kg_summary = {
            "concept_count": len(ordered),
            "edge_count": len(edges),
            "cycles_broken": cycles_broken,
            "raw_units": raw_units,
            "pdf_pages_indexed": len(page_texts),
            "topological_order": [
                str(c.get("short_title") or c.get("title") or f"C{c.get('concept_id', 0)}")
                for c in ordered
            ],
        }
        return ordered, evidence_by_cid, kg_summary

    def _compute_turn_groundedness(
        self,
        text: str,
        concept_id: int,
        evidence_by_cid: dict[int, list[dict]],
        ordered_concepts: list[dict],
    ) -> tuple[float, list[dict], int]:
        """Critic Agent check: atomic claim evidence coverage + symbolic/numeric fidelity."""
        claims = extract_atomic_claims(text)
        ev_items = list(evidence_by_cid.get(concept_id) or [])
        if not ev_items:
            for c in ordered_concepts:
                ev_items.extend(evidence_by_cid.get(int(c.get("concept_id", 0)), []))

        ev_blob = " ".join(e["text"] for e in ev_items)
        ev_tokens = _tokens_set(ev_blob)

        citations: list[dict] = []
        seen_cites: set[tuple[str, int | None]] = set()
        for e in ev_items:
            key = (str(e.get("source_file") or ""), e.get("page"))
            if key not in seen_cites:
                seen_cites.add(key)
                citations.append({
                    "source_file": e.get("source_file") or "course_notes",
                    "modality": e.get("modality") or "notes",
                    "page": e.get("page"),
                    "snippet": e["text"][:140],
                })
                if len(citations) >= 3:
                    break

        if not claims:
            return 0.88, citations, 0

        scores: list[float] = []
        unsupported = 0
        sym_ev = _extract_symbolic_tokens(ev_blob)
        for cl in claims:
            cl_toks = _tokens_set(cl)
            if not cl_toks:
                scores.append(0.82)
                continue
            overlap = len(cl_toks & ev_tokens) / float(max(1, min(len(cl_toks), 8)))
            sym_cl = _extract_symbolic_tokens(cl)
            sym_penalty = 0.0
            if sym_cl and not (sym_cl <= sym_ev):
                # Allow chapter/turn numbers up to 10; penalize mismatched technical constants
                extra_nums = [s for s in (sym_cl - sym_ev) if not (s.isdigit() and int(s) <= 10)]
                if extra_nums:
                    sym_penalty = 0.15
            sc = max(0.35, min(0.98, 0.55 + 0.43 * overlap - sym_penalty))
            if sc < 0.65:
                unsupported += 1
            scores.append(sc)

        mean_sc = round(sum(scores) / len(scores), 4)
        return mean_sc, citations, unsupported

    def _fallback_socratic_script(
        self,
        course_title: str,
        ordered_concepts: list[dict],
        evidence_by_cid: dict[int, list[dict]],
        language: str,
        target_turns: int,
    ) -> list[dict]:
        """Builds a rich multilingual two-host Socratic script grounded 100% in active course data."""
        st = STAGE_TITLES.get(language, STAGE_TITLES["en"])
        turns: list[dict] = []
        if not ordered_concepts:
            ordered_concepts = [
                {
                    "concept_id": 0,
                    "title": course_title or "Core Topic",
                    "short_title": course_title or "Overview",
                    "summary_bullets": [f"Key principles from {course_title or 'this course'}."],
                    "podcast_hint": f"Let's review the foundations of {course_title or 'this course'}.",
                }
            ]

        n_c = len(ordered_concepts)
        pairs_needed = max(3, target_turns // 2)
        for idx in range(pairs_needed):
            c = ordered_concepts[idx % n_c]
            cid = int(c.get("concept_id", idx % n_c))
            c_title = str(c.get("title") or c.get("short_title") or f"Concept {cid + 1}")
            bullets = [str(b).strip() for b in (c.get("summary_bullets") or []) if str(b).strip()]
            hint = str(c.get("podcast_hint") or "").strip()
            fact1 = bullets[0] if bullets else (hint or f"{c_title} is a core building block of {course_title}.")
            fact2 = bullets[1] if len(bullets) > 1 else (hint or f"Understanding {c_title} unlocks later topics.")
            ev_items = evidence_by_cid.get(cid) or []
            pdf_quote = next((e["text"] for e in ev_items if e.get("modality") == "pdf"), "")

            if idx == 0:
                chap = st["foundations"]
            elif idx == pairs_needed - 1:
                chap = st["synthesis"]
            elif idx >= max(1, pairs_needed - 2):
                chap = st["examples"]
            else:
                chap = st["core_mechanics"]

            if language == "fr":
                if idx == 0:
                    q_txt = f"Bienvenue sur EduCast Radio ! Aujourd'hui on explore {course_title}. Pourquoi commencer par {c_title} ?"
                else:
                    q_txt = f"Passons à {c_title}. Quel est le mécanisme essentiel à retenir pour l'examen ?"
                a_txt = f"Bonne question, Leo ! Dans {c_title} : {fact1}"
                if pdf_quote and idx < 2:
                    a_txt += f" Le cours précise également : {fact2}"
                else:
                    a_txt += f" De plus, {fact2}"
                if idx == pairs_needed - 1:
                    q_txt = f"Pour conclure sur {course_title}, quel lien clé relie {c_title} au reste du graphe de connaissances ?"
                    a_txt = f"Retiens ceci : {fact1} En combinant {fact2}, toute l'architecture devient limpide !"
            elif language == "ar":
                if idx == 0:
                    q_txt = f"مرحباً بكم في إذاعة EduCast! نراجع اليوم درس {course_title}. لماذا نبدأ بمفهوم {c_title}؟"
                else:
                    q_txt = f"لننتقل إلى {c_title}. ما هي الفكرة الأساسية التي يجب التركيز عليها هنا؟"
                a_txt = f"سؤال ممتاز يا ليو! في {c_title}: {fact1}"
                if fact2 and fact2 != fact1:
                    a_txt += f" كما يوضح الدرس أن: {fact2}"
                if idx == pairs_needed - 1:
                    q_txt = f"في ختام هذه الحلقة حول {course_title}، كيف يرتبط {c_title} ببقية المفاهيم؟"
                    a_txt = f"تذكر هذه القاعدة: {fact1} ومع فهم {fact2} تكتمل الصورة المتسلسلة للدرس!"
            else:
                if idx == 0:
                    q_txt = f"Welcome to EduCast Radio! Today we're diving into {course_title}. Why start our prerequisite graph with {c_title}?"
                else:
                    q_txt = f"Let's unpack {c_title}. What is the core mechanism and why does it matter in practice?"
                a_txt = f"Great prompt, Leo! At the heart of {c_title}: {fact1}"
                if fact2 and fact2 != fact1:
                    a_txt += f" And remember from the notes: {fact2}"
                if idx == pairs_needed - 1:
                    q_txt = f"To wrap up {course_title}, how does {c_title} tie our knowledge graph together?"
                    a_txt = f"Key takeaway: {fact1} Combine that with {fact2}, and the whole pipeline clicks together!"

            turns.append({
                "speaker": "student",
                "emotion": "curious" if idx < pairs_needed - 1 else "thinking",
                "trigger_emote": "?" if idx < pairs_needed - 1 else "bulb",
                "chapter": chap,
                "concept_id": cid,
                "text": q_txt,
            })
            turns.append({
                "speaker": "teacher",
                "emotion": "excited" if idx == 0 else "explaining",
                "trigger_emote": "bulb" if idx % 2 == 0 else "!",
                "chapter": chap,
                "concept_id": cid,
                "text": a_txt,
            })

        return turns[:target_turns]

    def _generate_script_and_verify(
        self,
        course_title: str,
        ordered_concepts: list[dict],
        evidence_by_cid: dict[int, list[dict]],
        language: str,
        depth: str,
    ) -> tuple[list[dict], dict]:
        """Stage 4: Planner + Dialogue Writer + Critic Guardrail verification."""
        target_turns = {"quick": 6, "standard": 10, "deep": 14}.get(depth, 10)
        lang_name = LANG_NAMES.get(language, "English")

        concept_briefs = []
        for c in ordered_concepts:
            cid = int(c.get("concept_id", 0))
            evs = evidence_by_cid.get(cid) or []
            notes = "; ".join(e["text"][:160] for e in evs[:3])
            concept_briefs.append({
                "concept_id": cid,
                "title": c.get("title") or c.get("short_title") or f"Concept {cid + 1}",
                "prereqs": c.get("prereqs") or [],
                "verified_notes": notes,
            })

        raw_turns = None
        sys_prompt = (
            f"You are EduCast AI Stage-4 Podcast Script Writer & Verifier writing a natural, engaging "
            f"two-host educational broadcast strictly in {lang_name}.\n"
            "Hosts: speaker='student' (LEO, curious learner asking sharp questions) and speaker='teacher' (ELLA, clear expert mentor).\n"
            "STRICT RULES:\n"
            "- Output ONLY a valid JSON array of objects (no markdown fences, no commentary).\n"
            f"- Produce around {target_turns} alternating turns following the topological concept order.\n"
            "- Every claim MUST strictly reflect the provided `verified_notes` — never invent numbers or facts.\n"
            "- Schema per object: "
            '{"speaker":"student"|"teacher","emotion":"explaining"|"curious"|"excited"|"thinking",'
            '"trigger_emote":"!"|"?"|"bulb"|"note"|null,"chapter":"short chapter title",'
            '"concept_id":int,"text":"2 concise spoken sentences"}.'
        )
        user_payload = {
            "course_title": course_title,
            "language": lang_name,
            "target_turns": target_turns,
            "topological_concepts": concept_briefs,
        }
        llm_out = self._call_live_llm(
            system_prompt=sys_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            max_new_tokens=980,
        )
        if llm_out:
            parsed = _extract_json_array_or_obj(llm_out)
            if isinstance(parsed, dict) and isinstance(parsed.get("turns"), list):
                parsed = parsed["turns"]
            if isinstance(parsed, list) and len(parsed) >= 4:
                valid = []
                valid_cids = {int(c.get("concept_id", 0)) for c in ordered_concepts}
                for item in parsed[:target_turns]:
                    if not isinstance(item, dict):
                        continue
                    txt = str(item.get("text") or "").strip()
                    if len(txt) < 10:
                        continue
                    sp = "student" if str(item.get("speaker") or "").lower() == "student" else "teacher"
                    em = str(item.get("emotion") or "explaining").lower()
                    if em not in EMOTION_PROSODY:
                        em = "curious" if sp == "student" else "explaining"
                    trg = item.get("trigger_emote")
                    if trg not in ("!", "?", "bulb", "note", None):
                        trg = "?" if sp == "student" else "bulb"
                    try:
                        cid = int(item.get("concept_id", 0))
                    except Exception:
                        cid = 0
                    if valid_cids and cid not in valid_cids:
                        cid = next(iter(valid_cids))
                    valid.append({
                        "speaker": sp,
                        "emotion": em,
                        "trigger_emote": trg,
                        "chapter": str(item.get("chapter") or STAGE_TITLES[language]["core_mechanics"])[:48],
                        "concept_id": cid,
                        "text": txt,
                    })
                if len(valid) >= 4:
                    raw_turns = valid

        writer_source = "live_llm" if raw_turns else "grounded_synthesizer"
        if not raw_turns:
            raw_turns = self._fallback_socratic_script(
                course_title=course_title,
                ordered_concepts=ordered_concepts,
                evidence_by_cid=evidence_by_cid,
                language=language,
                target_turns=target_turns,
            )

        # Critic verification pass + DAG prerequisite violation check
        introduced: set[int] = set()
        prereq_map = {
            int(c.get("concept_id", i)): [int(p) for p in (c.get("prereqs") or []) if str(p).isdigit()]
            for i, c in enumerate(ordered_concepts)
        }
        dag_checks = 0
        dag_violations = 0
        total_claims = 0
        total_unsupported = 0
        cited_turns = 0
        grounded_cited = 0

        verified: list[dict] = []
        for idx, t in enumerate(raw_turns):
            cid = int(t.get("concept_id", 0))
            if cid not in introduced:
                for p in prereq_map.get(cid, []):
                    dag_checks += 1
                    if p not in introduced:
                        dag_violations += 1
                introduced.add(cid)

            g_score, citations, unsup = self._compute_turn_groundedness(
                t["text"], cid, evidence_by_cid, ordered_concepts
            )
            cl_cnt = max(1, len(extract_atomic_claims(t["text"])))
            total_claims += cl_cnt
            total_unsupported += unsup
            if citations:
                cited_turns += 1
                if g_score >= 0.70:
                    grounded_cited += 1

            verified.append({
                "turn_id": f"turn_{idx:03d}",
                "speaker": t["speaker"],
                "emotion": t["emotion"],
                "trigger_emote": t.get("trigger_emote"),
                "chapter": t.get("chapter") or STAGE_TITLES[language]["foundations"],
                "concept_id": cid,
                "text": t["text"],
                "groundedness_score": g_score,
                "citations": citations,
            })

        mean_g = round(
            sum(t["groundedness_score"] for t in verified) / max(len(verified), 1), 4
        )
        ucr = round(total_unsupported / float(max(total_claims, 1)), 4)
        ctp = round(grounded_cited / float(max(cited_turns, 1)), 4) if cited_turns else 1.0
        dag_viol_rate = round(dag_violations / float(max(dag_checks, 1)), 4) if dag_checks else 0.0

        metrics = {
            "mean_groundedness_score": mean_g,
            "unsupported_claim_rate": ucr,
            "citation_traceability_precision": ctp,
            "dag_prerequisite_violation_rate": dag_viol_rate,
            "total_turns": len(verified),
            "writer_source": writer_source,
        }
        return verified, metrics

    def _synthesize_single_mp3(
        self,
        text: str,
        speaker: str,
        emotion: str,
        language: str,
        out_path: str,
    ) -> tuple[bool, float]:
        """Synthesizes one MP3 via Edge-TTS and returns `(success, duration_sec)`."""
        spoken = _clean_for_speech(text)
        est_dur = round(max(1.8, (len(spoken.split()) / 145.0) * 60.0), 3)
        if not spoken or not _has_edge_tts():
            return False, est_dur

        lang = _detect_speech_language(spoken, language)
        cat = VOICE_CATALOG.get(lang, VOICE_CATALOG["en"])
        voice = cat.get(speaker, cat["teacher"])
        fallback_voice = cat.get(f"fallback_{speaker}", voice)
        rate, pitch = EMOTION_PROSODY.get(emotion, ("+0%", "+0Hz"))

        async def _run_comm(v: str, r: str, p: str) -> None:
            import edge_tts

            comm = edge_tts.Communicate(spoken, voice=v, rate=r, pitch=p)
            await comm.save(out_path)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        for v_cand, r_cand, p_cand in (
            (voice, rate, pitch),
            (voice, "+0%", "+0Hz"),
            (fallback_voice, "+0%", "+0Hz"),
        ):
            try:
                asyncio.run(_run_comm(v_cand, r_cand, p_cand))
                if os.path.isfile(out_path) and os.path.getsize(out_path) > 256:
                    try:
                        from mutagen.mp3 import MP3

                        dur = round(max(float(MP3(out_path).info.length), 0.6), 3)
                    except Exception:
                        dur = est_dur
                    return True, dur
            except Exception:
                continue

        if os.path.isfile(out_path) and os.path.getsize(out_path) == 0:
            try:
                os.remove(out_path)
            except Exception:
                pass
        return False, est_dur

    def _synthesize_turns_tts(
        self,
        job_id: str,
        episode_id: str,
        turns: list[dict],
        language: str,
    ) -> tuple[list[dict], str]:
        """Stage 5: Synthesizes expressive multilingual audio per turn with clean fallback."""
        ep_audio_dir = os.path.join(AUDIO_DIR, episode_id)
        os.makedirs(ep_audio_dir, exist_ok=True)
        cursor = 0.0
        pause_sec = 0.35
        edge_count = 0
        out_turns: list[dict] = []

        total = max(len(turns), 1)
        for idx, t in enumerate(turns):
            self._update_job(
                job_id,
                stage=5,
                progress=round(72 + (idx / total) * 20),
                step=f"Stage 5: Synthesizing audio turn {idx + 1}/{len(turns)} ({language.upper()})...",
            )
            mp3_name = f"{t['turn_id']}.mp3"
            mp3_path = os.path.join(ep_audio_dir, mp3_name)
            ok, dur = self._synthesize_single_mp3(
                text=t["text"],
                speaker=t["speaker"],
                emotion=t["emotion"],
                language=language,
                out_path=mp3_path,
            )
            if ok:
                edge_count += 1
                audio_url = f"/Models/EduCast/audio/{episode_id}/{mp3_name}"
            else:
                audio_url = None

            start_t = round(cursor, 3)
            end_t = round(start_t + dur, 3)
            cursor = end_t + pause_sec

            out_turns.append({
                **t,
                "audio_url": audio_url,
                "start_time": start_t,
                "end_time": end_t,
                "duration": dur,
            })

        tts_mode = "edge_tts" if edge_count > 0 else "browser_speech"
        return out_turns, tts_mode

    def start_generate_job(
        self,
        course_id: str,
        course_title: str,
        concepts: list[dict],
        source_file: str = "",
        source_pdf_path: str | None = None,
        language: str = "en",
        depth: str = "standard",
        save_artifacts: bool = True,
    ) -> dict:
        job_id = f"pod_{uuid.uuid4().hex[:10]}"
        lang = language if language in ("en", "fr", "ar") else "en"
        dep = depth if depth in ("quick", "standard", "deep") else "standard"
        init_state = {
            "job_id": job_id,
            "job_status": "running",
            "stage": 1,
            "progress": 6,
            "step": "Stage 1: Parsing course concepts & PDF slides...",
            "episode": None,
            "error": None,
        }
        with self._lock:
            self.jobs[job_id] = init_state

        kwargs = dict(
            job_id=job_id,
            course_id=course_id or "default_course",
            course_title=course_title or "Adaptive Course",
            concepts=list(concepts or []),
            source_file=source_file or "",
            source_pdf_path=source_pdf_path,
            language=lang,
            depth=dep,
            save_artifacts=save_artifacts,
        )
        threading.Thread(
            target=self._run_generate_worker,
            kwargs=kwargs,
            daemon=True,
            name=f"educast-gen-{job_id}",
        ).start()
        return dict(init_state)

    def _run_generate_worker(
        self,
        job_id: str,
        course_id: str,
        course_title: str,
        concepts: list[dict],
        source_file: str,
        source_pdf_path: str | None,
        language: str,
        depth: str,
        save_artifacts: bool,
    ) -> None:
        t0 = time.perf_counter()
        try:
            self._update_job(
                job_id,
                stage=2,
                progress=22,
                step="Stage 2-3: Aligning PDF citations & building Prerequisite Knowledge DAG...",
            )
            ordered, evidence_by_cid, kg_summary = self._build_course_knowledge_graph(
                course_id=course_id,
                course_title=course_title,
                concepts=concepts,
                source_file=source_file,
                source_pdf_path=source_pdf_path,
            )

            self._update_job(
                job_id,
                stage=4,
                progress=46,
                step=f"Stage 4: Writing {language.upper()} Socratic script & Critic fact-checking...",
            )
            verified_turns, metrics = self._generate_script_and_verify(
                course_title=course_title,
                ordered_concepts=ordered,
                evidence_by_cid=evidence_by_cid,
                language=language,
                depth=depth,
            )

            episode_id = f"ep_{uuid.uuid4().hex[:10]}"
            self._update_job(
                job_id,
                stage=5,
                progress=70,
                step=f"Stage 5: Generating speech audio for {len(verified_turns)} turns...",
            )
            timed_turns, tts_mode = self._synthesize_turns_tts(
                job_id=job_id,
                episode_id=episode_id,
                turns=verified_turns,
                language=language,
            )

            self._update_job(
                job_id,
                stage=6,
                progress=95,
                step="Stage 6: Compiling synchronized 240x160 GBA broadcast manifest...",
            )
            chapters: list[dict] = []
            cur_ch: dict | None = None
            for idx, tr in enumerate(timed_turns):
                if cur_ch is None or cur_ch["title"] != tr["chapter"]:
                    if cur_ch is not None:
                        chapters.append(cur_ch)
                    cur_ch = {
                        "title": tr["chapter"],
                        "start_time": tr["start_time"],
                        "end_time": tr["end_time"],
                        "turn_start_index": idx,
                        "turn_end_index": idx,
                    }
                else:
                    cur_ch["end_time"] = tr["end_time"]
                    cur_ch["turn_end_index"] = idx
            if cur_ch is not None:
                chapters.append(cur_ch)

            total_duration = round(timed_turns[-1]["end_time"] if timed_turns else 0.0, 3)
            metrics["total_duration_sec"] = total_duration
            metrics["generation_latency_s"] = round(time.perf_counter() - t0, 2)

            prefix_titles = {
                "en": f"{course_title} — Live Broadcast",
                "fr": f"{course_title} — Émission Studio",
                "ar": f"{course_title} — بث إيدوكاست",
            }
            manifest = {
                "episode_id": episode_id,
                "course_id": course_id,
                "course_title": course_title,
                "title": prefix_titles.get(language, f"{course_title} — Live Broadcast"),
                "language": language,
                "depth": depth,
                "tts_mode": tts_mode,
                "total_duration": total_duration,
                "chapters": chapters,
                "turns": timed_turns,
                "metrics": metrics,
                "knowledge_graph_summary": kg_summary,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }

            if save_artifacts:
                cdir = os.path.join(EPISODES_DIR, course_id)
                os.makedirs(cdir, exist_ok=True)
                with open(os.path.join(cdir, f"{episode_id}.json"), "w", encoding="utf-8") as fh:
                    json.dump(manifest, fh, ensure_ascii=False, indent=2)

            self._update_job(
                job_id,
                job_status="done",
                stage=6,
                progress=100,
                step=f"On Air! Ready ({len(timed_turns)} turns, {total_duration:.0f}s, grounded={metrics['mean_groundedness_score']:.2f}).",
                episode=manifest,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                job_status="error",
                progress=0,
                step=f"Broadcast generation failed: {exc}",
                error=str(exc),
            )

    def ask_podcast(
        self,
        course_id: str,
        course_title: str,
        concepts: list[dict],
        question: str,
        episode_id: str | None = None,
        active_turn_id: str | None = None,
        language: str = "en",
        speak_answer: bool = True,
        source_file: str = "",
        source_pdf_path: str | None = None,
    ) -> dict:
        """Grounded Ask-the-Podcast RAG Q&A with optional neural Edge-TTS voice reply."""
        q_clean = str(question or "").strip()
        lang = language if language in ("en", "fr", "ar") else "en"
        if not q_clean:
            return {
                "answer": "Please ask a question about your course or paused broadcast turn.",
                "groundedness_score": 0.0,
                "critic_verified": False,
                "citations": [],
                "related_concepts": [],
                "answer_audio_url": None,
            }

        ordered, evidence_by_cid, _ = self._build_course_knowledge_graph(
            course_id=course_id,
            course_title=course_title,
            concepts=concepts,
            source_file=source_file,
            source_pdf_path=source_pdf_path,
        )

        paused_context = ""
        paused_cid = None
        if episode_id and active_turn_id:
            ep = self.get_episode(episode_id)
            if ep:
                for tr in (ep.get("turns") or []):
                    if tr.get("turn_id") == active_turn_id:
                        paused_context = (
                            f"Paused on {tr.get('speaker', 'host')} in '{tr.get('chapter', '')}': "
                            f"{tr.get('text', '')}"
                        )
                        paused_cid = tr.get("concept_id")
                        break

        q_toks = _tokens_set(q_clean + " " + paused_context)
        scored: list[tuple[float, int, dict]] = []
        for c in ordered:
            cid = int(c.get("concept_id", 0))
            title = str(c.get("title") or "")
            evs = evidence_by_cid.get(cid) or []
            c_toks = _tokens_set(title + " " + " ".join(e["text"] for e in evs))
            t_toks = _tokens_set(title)
            score = 3.0 * len(q_toks & t_toks) + len(q_toks & c_toks)
            if paused_cid is not None and cid == int(paused_cid):
                score += 1.5
            scored.append((score, cid, c))
        scored.sort(key=lambda x: x[0], reverse=True)

        top = scored[:3] if scored else []
        top_cid = top[0][1] if top else 0
        related_concepts = [str(c.get("short_title") or c.get("title") or "") for _, _, c in top if c]

        ev_snippets: list[str] = []
        citations: list[dict] = []
        seen_cites: set[tuple[str, int | None]] = set()
        for _, cid, c in top:
            for e in (evidence_by_cid.get(cid) or [])[:3]:
                ev_snippets.append(f"[{c.get('short_title', 'Course')}] {e['text']}")
                key = (str(e.get("source_file") or ""), e.get("page"))
                if key not in seen_cites and len(citations) < 4:
                    seen_cites.add(key)
                    citations.append({
                        "source_file": e.get("source_file") or "course_notes",
                        "modality": e.get("modality") or "notes",
                        "page": e.get("page"),
                        "snippet": e["text"][:140],
                    })

        answer = None
        if ev_snippets:
            lang_name = LANG_NAMES.get(lang, "English")
            sys_prompt = (
                f"You are ELLA on EduCast Radio answering a listener's question in {lang_name}.\n"
                "STRICT GROUNDING RULES:\n"
                "- Answer ONLY using the provided course evidence snippets.\n"
                "- Write 2 to 4 clear, warm plain-text sentences (no markdown bullets)."
            )
            user_prompt = (
                f"{paused_context}\n\nListener Question: {q_clean}\n\n"
                f"Course Evidence:\n" + "\n".join(f"- {s[:360]}" for s in ev_snippets[:5])
            ).strip()
            answer = self._call_live_llm(sys_prompt, user_prompt, max_new_tokens=260)

        if not answer:
            top_c = top[0][2] if top else {}
            c_title = str(top_c.get("title") or course_title)
            bullets = [str(b).strip() for b in (top_c.get("summary_bullets") or []) if str(b).strip()]
            hint = str(top_c.get("podcast_hint") or "").strip()
            main_fact = bullets[0] if bullets else (hint or (ev_snippets[0] if ev_snippets else course_title))
            extra = bullets[1] if len(bullets) > 1 else ""
            if lang == "fr":
                answer = f"D'après le cours sur {c_title} : {main_fact}"
                if extra:
                    answer += f" À noter aussi : {extra}"
            elif lang == "ar":
                answer = f"استناداً إلى الدرس حول {c_title}: {main_fact}"
                if extra:
                    answer += f" كما تجدر الإشارة إلى أن: {extra}"
            else:
                answer = f"Based on the course notes for {c_title}: {main_fact}"
                if extra:
                    answer += f" Also keep in mind: {extra}"

        g_score, _, _ = self._compute_turn_groundedness(
            answer, top_cid, evidence_by_cid, ordered
        )
        critic_verified = bool(g_score >= 0.68)

        answer_audio_url = None
        if speak_answer and answer.strip():
            rag_name = f"rag_{uuid.uuid4().hex[:10]}.mp3"
            rag_path = os.path.join(AUDIO_DIR, rag_name)
            ok, _ = self._synthesize_single_mp3(
                text=answer,
                speaker="teacher",
                emotion="explaining",
                language=lang,
                out_path=rag_path,
            )
            if ok:
                answer_audio_url = f"/Models/EduCast/audio/{rag_name}"

        return {
            "answer": answer,
            "groundedness_score": g_score,
            "critic_verified": critic_verified,
            "citations": citations,
            "related_concepts": related_concepts,
            "answer_audio_url": answer_audio_url,
            "language": lang,
        }
