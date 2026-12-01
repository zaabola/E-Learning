"""Chat engine (P1-T22, decision 009): grounded, streaming answers with checked citations.

1. Language: the one chosen in the interface, else the question's (P1-T05), else chat.default_language.
2. retrieve() (P1-T21): the rerank_top_n passages are the numbered sources. No passage → the fixed "not found"
   sentence, without any LLM call.
3. Figures (chat.send_figures: auto): the crops of the sources (Chunk.image_paths, at most chat.max_images, in
   source order, each announced "Image of source [n]") are sent with role `vision` only if the question names a
   figure (chat.figure_keywords) or the 1st source has a figure; otherwise role `chat`, text only.
4. Streamed answer (llm.stream; the sources are only chunk.text, never embed_text; a chunk never contains debug).
5. After the stream: [n], [1][3] and [1, 3] are parsed; numbers that are not sources are removed from the saved
   answer and from the citations (and listed in the debug). The fixed "not found" sentence with no valid citation
   → not_found, no citation.
6. Note when a document of the notebook is still queued / extracting / partial.
7. The question and the answer are saved in chat_messages (citations_json, debug_json).
"""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator

from PIL import Image
from pydantic import BaseModel

from assistant.core.chat import prompts as P
from assistant.core.chat.retriever import RetrievalResult, retrieve
from assistant.core.config import get_settings
from assistant.core.db import connect, now
from assistant.core.indexing import bm25
from assistant.core.indexing.store import ScoredChunk, Store
from assistant.core.ingestion.cleanup import MODEL_ERRORS
from assistant.core.ingestion.normalize import detect_language, fold
from assistant.core.models import Citation, Lang
from assistant.core.providers import llm
from assistant.core.providers.images import to_data_url
from assistant.core.providers.vision import build_content
from assistant.core.runtime import metrics
from assistant.core.runtime.aio import iter_sync, run_sync

log = logging.getLogger(__name__)

_CITE = re.compile(r"\s?\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_WORD = re.compile(r"[a-z0-9]+")
_BUSY = ("queued", "extracting", "partial")


class ChatTurn(BaseModel):
    question: str
    answer: str                                   # cleaned: invalid citation numbers removed, note appended
    citations: list[Citation] = []
    language: Lang
    role: str                                     # chat | vision | none (no LLM call)
    not_found: bool = False
    note: str | None = None
    debug: dict = {}


class Prepared(BaseModel):
    """Everything decided before the stream starts."""
    notebook_id: str
    question: str
    language: Lang
    role: str
    sources: list[ScoredChunk]
    images: list[tuple[int, str]] = []            # (source number, crop path)
    figure_reason: str | None = None
    messages: list[dict] = []
    note: str | None = None
    retrieval: RetrievalResult
    t0: float
    search_question: str = ""                     # rewritten question used for the search (= question if none)
    history_turns: int = 0                        # past exchanges given to the rewrite and the answer
    rewrite: dict = {}                            # rewrite_ms, rewrite_note
    top_rerank_score: float | None = None         # score of the best passage (None: no rerank)
    not_found_by_threshold: bool = False          # retrieval.not_found_threshold decided "not found" (no LLM call)


def _cfg() -> dict:
    return get_settings().section("chat")


def answer_language(question: str, override: str | None) -> Lang:
    if override in ("fr", "en"):
        return override  # type: ignore[return-value]
    lang = detect_language(question)
    if lang in ("fr", "en"):
        return lang
    return _cfg().get("default_language", "fr")  # type: ignore[return-value]


def _figure_decision(question: str, sources: list[ScoredChunk]) -> tuple[bool, str | None]:
    mode = str(_cfg().get("send_figures", "auto"))
    has_crops = any(s.chunk.image_paths for s in sources)
    if mode == "never" or not has_crops:
        return False, None
    if mode == "always":
        return True, "send_figures: always"
    words = set(_WORD.findall(fold(question)))
    keywords = {fold(k) for k in _cfg().get("figure_keywords") or []}
    if words & keywords:
        return True, f"la question parle d'un schéma ({', '.join(sorted(words & keywords))})"
    if sources and sources[0].chunk.image_paths:
        return True, "le 1er passage contient un schéma"
    return False, None


def _source_header(n: int, s: ScoredChunk) -> str:
    c = s.chunk
    page = "" if c.page_start is None else (f", p. {c.page_start}" if c.page_start == c.page_end
                                            else f", p. {c.page_start}-{c.page_end}")
    section = f", section « {' › '.join(c.section_path)} »" if c.section_path else ""
    return P.SOURCE_LINE.format(n=n, filename=c.filename, page=page, section=section)


def _busy_note(notebook_id: str, doc_ids: list[str] | None, language: Lang) -> str | None:
    rows = connect().execute("SELECT id, filename, status FROM documents WHERE notebook_id=?", (notebook_id,)).fetchall()
    names = [r["filename"] for r in rows if r["status"] in _BUSY and (doc_ids is None or r["id"] in doc_ids)]
    if not names:
        return None
    lang = language if language in P.STILL_ANALYSING else "fr"
    verb = ({"fr": "est", "en": "is"} if len(names) == 1 else {"fr": "sont", "en": "are"})[lang]
    return P.STILL_ANALYSING[lang].format(names=", ".join(names), verb=verb)


_NOTE_PARAGRAPH = re.compile(r"\n*_[^\n]*_\s*$")


def load_history(notebook_id: str, session_id: str | None, turns: int) -> list[tuple[str, str]]:
    """The last `turns` (question, answer) pairs of the session, oldest first. Citation numbers and the final note
    are removed from the answers (the sources are numbered again at every question); answers are cut."""
    if not session_id or turns <= 0:
        return []
    rows = connect().execute("SELECT role, content FROM chat_messages WHERE notebook_id=? AND session_id=? "
                             "ORDER BY created_at, rowid", (notebook_id, session_id)).fetchall()
    pairs: list[tuple[str, str]] = []
    question = None
    for r in rows:
        if r["role"] == "user":
            question = r["content"]
        elif question is not None:
            pairs.append((question, r["content"]))
            question = None
    max_chars = int(_cfg().get("history_answer_chars", 600))
    out = []
    for q, a in pairs[-turns:]:
        a = _NOTE_PARAGRAPH.sub("", _CITE.sub("", a)).strip()
        out.append((q, a[:max_chars] + ("…" if len(a) > max_chars else "")))
    return out


def _history_text(history: list[tuple[str, str]]) -> str:
    return "\n\n".join(P.HISTORY_TURN.format(question=q, answer=a) for q, a in history)


async def rewrite_question(question: str, history: list[tuple[str, str]]) -> tuple[str, dict]:
    """Role fast (cached) rewrites the question as a complete one from the history. Empty / too long / failed →
    the original question. Returns (question for the search, debug)."""
    t0 = time.perf_counter()
    info: dict = {"rewrite_ms": None, "rewrite_note": None}
    try:
        out = await llm.chat([{"role": "user", "content": P.REWRITE.format(history=_history_text(history),
                                                                         question=question)}],
                             role="fast", temperature=0.0, prompt_version=P.REWRITE_PROMPT_VERSION)
    except MODEL_ERRORS as e:
        info.update(rewrite_ms=int((time.perf_counter() - t0) * 1000),
                    rewrite_note=f"réécriture impossible ({type(e).__name__}) : question d'origine")
        return question, info
    info["rewrite_ms"] = int((time.perf_counter() - t0) * 1000)
    text = " ".join(out.strip().strip('"«»“” ').split())
    if not text or len(text) > int(_cfg().get("rewrite_max_chars", 300)):
        info["rewrite_note"] = "réécriture vide ou trop longue : question d'origine"
        return question, info
    return text, info


async def prepare(notebook_id: str, question: str, *, language: str | None = None, doc_ids: list[str] | None = None,
                  store: Store | None = None, session_id: str | None = None) -> Prepared:
    t0 = time.perf_counter()
    lang = answer_language(question, language)
    history = load_history(notebook_id, session_id, int(_cfg().get("history_turns", 0)))
    search_q, rw = (await rewrite_question(question, history)) if history else (question, {})
    res = await retrieve(notebook_id, search_q, doc_ids=doc_ids, store=store)
    p = Prepared(notebook_id=notebook_id, question=question, language=lang, role="none", sources=res.top,
                 retrieval=res, note=_busy_note(notebook_id, doc_ids, lang), t0=t0, search_question=search_q,
                 history_turns=len(history), rewrite=rw)
    if not res.top:
        return p
    # "not found" decided by the code (no LLM call) when the best passage is clearly off-topic. Only with a real rerank
    # score: if the rerank failed or was too slow there is no score, and the prompt's rule is the only protection.
    p.top_rerank_score = res.top[0].rerank_score
    threshold = get_settings().section("retrieval").get("not_found_threshold")
    if threshold is not None and res.reranked and p.top_rerank_score is not None \
            and p.top_rerank_score < float(threshold):
        p.not_found_by_threshold = True
        return p                                   # role "none": events() yields the fixed sentence
    send, p.figure_reason = _figure_decision(search_q, res.top)
    if send:
        max_images = int(_cfg()["max_images"])
        for n, s in enumerate(res.top, start=1):
            for path in s.chunk.image_paths:
                if len(p.images) < max_images:
                    p.images.append((n, path))
    p.role = "vision" if p.images else "chat"
    system = P.CHAT_SYSTEM.format(not_found=P.NOT_FOUND.get(lang, P.NOT_FOUND["fr"]),
                                  language=P.LANGUAGE_NAMES.get(lang, "French"),
                                  history_rule=P.HISTORY_RULE if history else "",
                                  images_rule=P.IMAGES_RULE if p.images else "")
    sources = "\n\n".join(f"{_source_header(n, s)}\n{s.chunk.text}" for n, s in enumerate(res.top, start=1))
    user_text = (f"{P.HISTORY_HEADER}\n\n{_history_text(history)}\n\n" if history else "")
    user_text += f"{P.SOURCES_HEADER}\n\n{sources}\n\n{P.QUESTION_HEADER} {question}"
    if search_q != question:
        user_text += "\n" + P.FULL_QUESTION.format(rewritten=search_q)
    user_text += "\n\n" + P.CITATION_REMINDER.format(not_found=P.NOT_FOUND.get(lang, P.NOT_FOUND["fr"]))
    if p.images:
        images_cfg = get_settings().section("images")

        def encode() -> list[str]:
            urls = []
            for _, path in p.images:
                img = Image.open(path)
                img.load()
                urls.append(to_data_url(img, max_bytes=int(images_cfg["max_inline_bytes"]),
                                        max_side=int(images_cfg["max_side_px"])))
            return urls

        urls = await asyncio.to_thread(encode)
        content: str | list = build_content(user_text, urls, [P.IMAGE_LABEL.format(n=n) for n, _ in p.images])
    else:
        content = user_text
    p.messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    return p


async def events(p: Prepared, meta: dict) -> AsyncIterator[str]:
    """Text deltas of the answer (the fixed "not found" sentence when there is no source: no LLM call)."""
    if p.role == "none":
        yield P.NOT_FOUND.get(p.language, P.NOT_FOUND["fr"])
        return
    received = False
    try:
        async for delta in llm.stream(p.messages, role=p.role, meta=meta):
            received = True
            yield delta
    except MODEL_ERRORS as e:
        # fallbacks only apply before the first token: a cut in the middle must not break the chat
        log.warning("chat stream failed (%s)", type(e).__name__)
        meta["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        yield ("\n\n" if received else "") + P.STREAM_ERROR.get(p.language, P.STREAM_ERROR["fr"])


def clean_citations(text: str, n_sources: int) -> tuple[str, list[int], list[int]]:
    """(text with invalid numbers removed, valid numbers in order of first use, invalid numbers)."""
    valid: list[int] = []
    invalid: list[int] = []

    def fix(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
        keep = [n for n in nums if 1 <= n <= n_sources]
        invalid.extend(n for n in nums if n not in keep)
        for n in keep:
            if n not in valid:
                valid.append(n)
        lead = " " if m.group(0).startswith(" ") else ""
        return lead + "".join(f"[{n}]" for n in keep) if keep else ""

    return _CITE.sub(fix, text), valid, invalid


_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HAS_CITE = re.compile(r"\[\d+\]")


_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[«\"(*_A-ZÀ-ÝÉÈÊ0-9])|(?<=\])\s+(?=[«\"(*_A-ZÀ-ÝÉÈÊ])")
_ONLY_CITES = re.compile(r"^(?:\[\d+\]\s*)+[.!?]?$")
_ABBREV_END = re.compile(r"(?:\b(?:M|Mme|Dr|p|cf|ex|etc|fig|chap|n|vs)|\b[A-Z])\.$")


def fact_sentences(part: str) -> list[str]:
    """Sentences of a paragraph or bullet. A fragment made only of citations ("[1][6]") joins the previous sentence;
    "M. Dupont", "p. 3", "etc." do not end a sentence; an introduction ending with ':' is not a fact sentence."""
    out: list[str] = []
    for piece in (x.strip() for x in _SENTENCE_END.split(part.strip()) if x.strip()):
        if out and (_ONLY_CITES.match(piece) or _ABBREV_END.search(out[-1])):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return [x for x in out if not x.rstrip("*_ ").endswith(":")]


def uncited_parts(answer: str) -> tuple[int, int]:
    """(fact sentences, fact sentences without any [n]) — chat-v3's rule: a citation after every sentence that
    states a fact. Parts are bullets / numbered items and paragraphs (lines between blank lines), split into
    sentences. Headings ('#'), table rows, introductions ending with ':' and the stream-error sentence are not
    counted."""
    parts: list[str] = []
    for block in re.split(r"\n\s*\n", answer.strip()):
        lines = [l for l in block.splitlines() if l.strip()]
        para: list[str] = []
        for line in lines:
            if line.lstrip().startswith(("#", "|")):
                continue
            if _LIST_ITEM.match(line):
                if para:
                    parts.append(" ".join(para))
                    para = []
                parts.append(line)
            elif parts and _LIST_ITEM.match(parts[-1]) and not para and line.startswith(("  ", "\t")):
                parts[-1] += " " + line.strip()                   # continuation of a bullet
            else:
                para.append(line.strip())
        if para:
            parts.append(" ".join(para))
    parts = [x for x in parts if x.strip() and not any(x.strip().startswith(e[:30]) for e in P.STREAM_ERROR.values())]
    sentences = [s for x in parts for s in fact_sentences(_LIST_ITEM.sub("", x))]
    return len(sentences), sum(1 for x in sentences if not _HAS_CITE.search(x))


_CITE_GROUP = re.compile(r"(?:\[\d+\])+")
_SENTENCE_START = re.compile(r"(?:[.!?…]\s+|\n)")


def citation_support(sentence: str, source_text: str) -> float:
    """Share of the sentence's words (BM25 tokens: folded, stop words removed) found in the source text."""
    words = set(bm25.tokenize(sentence))
    if not words:
        return 0.0
    return len(words & set(bm25.tokenize(source_text))) / len(words)


def verify_citations(answer: str, source_texts: list[str], *, mark: str | None = None
                     ) -> tuple[str, list[dict], list[dict]]:
    """Check every citation group against the text of the sources (no API call). The "sentence" of a group is the
    text since the previous sentence end, line break or citation group.
    - the cited sources cover < chat.citation_min_support of its words — or < chat.citation_fix_support while another
      source covers ≥ chat.citation_fix_support and chat.citation_fix_margin more (a big chunk shares common words:
      p. 13 covered 0.50 of a sentence found only on p. 5, 1.00) — and another source covers ≥
      chat.citation_fix_support → the group is replaced by that source (`citations_fixed`);
    - no source covers it → unchanged, listed in `citations_unsupported`.
    Sentences with fewer than chat.citation_min_words words ("ZEBRA-42 [1].") are not checked.
    mark: text added right after an unsupported group (the course writes " ⚠️"; the chat adds nothing).
    Returns (answer, citations_fixed, citations_unsupported)."""
    cfg = _cfg()
    min_support, fix_support = float(cfg["citation_min_support"]), float(cfg["citation_fix_support"])
    min_words = int(cfg.get("citation_min_words", 3))
    margin = float(cfg.get("citation_fix_margin", 0.3))
    fixed: list[dict] = []
    unsupported: list[dict] = []
    replacements: list[tuple[int, int, str]] = []
    prev_end = 0
    for m in _CITE_GROUP.finditer(answer):
        before = answer[prev_end:m.start()]
        starts = [x.end() for x in _SENTENCE_START.finditer(before)]
        sentence = before[starts[-1]:] if starts and starts[-1] < len(before.rstrip()) else before
        prev_end = m.end()
        if len(set(bm25.tokenize(sentence))) < min_words:
            continue
        cited = [int(n) for n in re.findall(r"\d+", m.group())]
        support = {n: citation_support(sentence, t) for n, t in enumerate(source_texts, start=1)}
        best_cited = max((support.get(n, 0.0) for n in cited), default=0.0)
        best = max(support, key=support.get) if support else None
        clearly_better = (best is not None and best_cited < fix_support and support[best] >= fix_support
                          and support[best] - best_cited >= margin)
        if best_cited >= min_support and not clearly_better:
            continue
        short = " ".join(sentence.split())[:140]
        if best is not None and support[best] >= fix_support and best not in cited:
            replacements.append((m.start(), m.end(), f"[{best}]"))
            fixed.append({"sentence": short, "from": cited, "to": best,
                          "support_from": round(best_cited, 2), "support_to": round(support[best], 2)})
        else:
            unsupported.append({"sentence": short, "cited": cited, "best_source": best,
                                "best_support": round(support[best], 2) if best is not None else None})
            if mark:
                replacements.append((m.start(), m.end(), m.group() + mark))
    for start, end, text in reversed(replacements):
        answer = answer[:start] + text + answer[end:]
    return answer, fixed, unsupported


def strip_repeated_question(text: str, questions: list[str]) -> str:
    """chat-v4 safety net: drop a first line that only repeats the (rewritten) question."""
    first, _, rest = text.strip().partition("\n")
    plain = " ".join(fold(re.sub(r"[*_#>`]+", " ", first)).split()).strip(" ?.:")
    if plain and any(plain == " ".join(fold(q).split()).strip(" ?.:") for q in questions if q):
        return rest.strip()
    return text.strip()


def finalize(p: Prepared, raw: str, meta: dict, *, session_id: str, save: bool = True) -> ChatTurn:
    cfg = _cfg()
    raw = strip_repeated_question(raw, [p.question, p.search_question])
    answer, valid, invalid = clean_citations(raw.strip(), len(p.sources))
    fixed: list[dict] = []
    unsupported: list[dict] = []
    if valid:
        answer, fixed, unsupported = verify_citations(answer, [s.chunk.text for s in p.sources])
        if fixed:
            answer, valid, _ = clean_citations(answer, len(p.sources))        # citation order after the fixes
    phrase = P.NOT_FOUND.get(p.language, P.NOT_FOUND["fr"])
    not_found = p.role == "none" or (not valid and fold(phrase).rstrip(".") in fold(answer))
    snippet_chars = int(cfg["snippet_chars"])
    citations = [] if not_found else [
        Citation(n=n, chunk_id=p.sources[n - 1].chunk.id, doc_id=p.sources[n - 1].chunk.doc_id,
                 filename=p.sources[n - 1].chunk.filename, page=p.sources[n - 1].chunk.page_start,
                 snippet=p.sources[n - 1].chunk.text[:snippet_chars].strip(),
                 section_path=p.sources[n - 1].chunk.section_path,
                 image_path=(p.sources[n - 1].chunk.image_paths or [None])[0])
        for n in valid]
    if p.note:
        answer = f"{answer}\n\n_{p.note}_"
    total_ms = int((time.perf_counter() - p.t0) * 1000)
    parts, uncited = (0, 0) if not_found else uncited_parts(answer)
    debug = {
        "prompt_version": P.CHAT_PROMPT_VERSION, "role": p.role, "model": meta.get("model"),
        "question": p.question, "rewritten_question": p.search_question if p.search_question != p.question else None,
        "history_turns": p.history_turns, **p.rewrite, "parts": parts, "uncited_parts": uncited,
        "language": p.language, "figure_reason": p.figure_reason,
        "images": [{"source": n, "path": path} for n, path in p.images],
        "invalid_citations": invalid, "not_found": not_found, "error": meta.get("error"),
        "citations_fixed": fixed, "citations_unsupported": unsupported,
        "top_rerank_score": None if p.top_rerank_score is None else round(p.top_rerank_score, 3),
        "not_found_by_threshold": p.not_found_by_threshold,
        "not_found_threshold": get_settings().section("retrieval").get("not_found_threshold"),
        "retrieval": {"reranked": p.retrieval.reranked, "note": p.retrieval.note,
                      "candidates": len(p.retrieval.candidates),
                      "sources": [{"n": n, "chunk_id": s.chunk.id, "filename": s.chunk.filename,
                                   "page": s.chunk.page_start, "section": " › ".join(s.chunk.section_path),
                                   "fusion_score": round(s.fusion_score, 4),
                                   "rerank_score": None if s.rerank_score is None else round(s.rerank_score, 3)}
                                  for n, s in enumerate(p.sources, start=1)]},
        "timings_ms": {**p.retrieval.timings_ms, "first_token": meta.get("first_token_ms"), "total": total_ms},
    }
    turn = ChatTurn(question=p.question, answer=answer, citations=citations, language=p.language, role=p.role,
                    not_found=not_found, note=p.note, debug=debug)
    metrics.record("chat.answer", model=meta.get("model"), duration_ms=total_ms)
    if save:
        save_turn(p.notebook_id, session_id, turn)
    return turn


def save_turn(notebook_id: str, session_id: str, turn: ChatTurn) -> None:
    conn = connect()
    conn.execute("BEGIN")
    for role, content, citations, debug in (
            ("user", turn.question, None, None),
            ("assistant", turn.answer, [c.model_dump() for c in turn.citations], turn.debug)):
        conn.execute("INSERT INTO chat_messages (id, notebook_id, session_id, role, content, citations_json, "
                     "debug_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (uuid.uuid4().hex, notebook_id, session_id, role, content,
                      json.dumps(citations, ensure_ascii=False) if citations is not None else None,
                      json.dumps(debug, ensure_ascii=False) if debug is not None else None, now()))
    conn.execute("COMMIT")


async def answer(notebook_id: str, session_id: str, question: str, *, language: str | None = None,
                 doc_ids: list[str] | None = None, store: Store | None = None, save: bool = True) -> ChatTurn:
    """Whole answer at once (scripts, tests, evaluation)."""
    p = await prepare(notebook_id, question, language=language, doc_ids=doc_ids, store=store, session_id=session_id)
    meta: dict = {}
    parts = [d async for d in events(p, meta)]
    return finalize(p, "".join(parts), meta, session_id=session_id, save=save)


def answer_stream(notebook_id: str, session_id: str, question: str, *, language: str | None = None,
                  doc_ids: list[str] | None = None, store: Store | None = None,
                  save: bool = True) -> tuple[Iterator[str], Callable[[], ChatTurn]]:
    """For Streamlit: (sync iterator of text deltas for st.write_stream, finalize() → the cleaned ChatTurn).
    Retrieval starts on the first next(); finalize() must be called after the iterator is exhausted."""
    state: dict = {"parts": [], "meta": {}, "prepared": None}

    def tokens() -> Iterator[str]:
        state["prepared"] = run_sync(prepare(notebook_id, question, language=language, doc_ids=doc_ids, store=store,
                                             session_id=session_id))
        for delta in iter_sync(events(state["prepared"], state["meta"])):
            state["parts"].append(delta)
            yield delta

    def done() -> ChatTurn:
        if state["prepared"] is None:
            raise RuntimeError("finalize() called before the answer was streamed")
        return finalize(state["prepared"], "".join(state["parts"]), state["meta"], session_id=session_id, save=save)

    return tokens(), done
