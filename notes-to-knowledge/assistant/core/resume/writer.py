"""One chapter of the structured course (Phase 5 light, version 1, decision 010).

1. **Course summary**: Lightning (role `resume.role`) summarises ALL the course chunks of the chapter, numbered [n]
   (a chapter longer than `resume.max_chapter_chars` is done in several parts, put end to end).
2. **"✍️ Tes notes"**: a separate call with the notes passages attached to the chapter (then the course chunks, to
   check them). The notes never enter the course summary (chapter-v1 mixed them in).
3. Then the code, on each answer:
   - removes invalid numbers and checks every citation with the chat's `verify_citations` (same thresholds
     `chat.citation_*`): a wrong source is replaced, an unsupported citation is kept with ⚠️;
   - adds the missing citations: a fact sentence without [n] gets the source that covers at least
     `chat.citation_fix_support` of its words (`citations_added`); otherwise it stays uncited and is counted;
   - removes a first heading that repeats the chapter title, and turns every [n] into [fichier, p. X].
4. The "À retenir" boxes (copied word for word from the IR) and the figures (crop + describe-v3 description).
The LLM calls are cached (`refresh=True` replaces the cached answers: « Régénérer »).
"""

import logging
import re
import time

from pydantic import BaseModel

from assistant.core.chat.engine import citation_support, clean_citations, fact_sentences, uncited_parts, \
    verify_citations
from assistant.core.config import get_settings
from assistant.core.indexing import bm25
from assistant.core.ingestion.normalize import fold
from assistant.core.models import Block
from assistant.core.providers import llm
from assistant.core.resume import prompts as P
from assistant.core.resume.plan import Chapter

log = logging.getLogger(__name__)

WARN = " ⚠️"
_GROUP = re.compile(r"\s?((?:\[\d+\])+)( ⚠️)?")
_HAS_CITE = re.compile(r"\[\d+\]")
_TAIL = re.compile(r"[\s.!?…;*_]*$")
_BOLD_LEAD = re.compile(r"^\s*\*\*([^*\n]+)\*\*\s*:?\s*")
_PLAIN = re.compile(r"[*_`#>]+")


class Source(BaseModel):
    n: int
    kind: str                     # course | notes
    filename: str
    page_start: int | None = None
    page_end: int | None = None
    text: str
    ref: str                      # chunk id or block id


class ChapterResult(BaseModel):
    key: str
    title: str
    merged_titles: list[str] = []
    pages: list[int] = []
    body: str = ""                # summary of the course sources, citations as [fichier, p. X]
    notes: str = ""               # "✍️ Tes notes" part
    notes_fallback: bool = False  # the notes call gave nothing usable: the passages are shown as they are
    important: list[dict] = []    # {text, citation}
    figures: list[dict] = []      # {image_path, page, description, citation}
    sources: list[dict] = []
    stats: dict = {}
    citations_fixed: list[dict] = []
    citations_unsupported: list[dict] = []
    citations_added: list[dict] = []
    invalid_citations: list[int] = []
    model: str | None = None
    duration_ms: int = 0


def _cfg() -> dict:
    return get_settings().section("resume")


def cite_label(filename: str, page_start: int | None, page_end: int | None = None) -> str:
    if page_start is None:
        return f"[{filename}]"
    if page_end is not None and page_end != page_start:
        return f"[{filename}, p. {page_start}-{page_end}]"
    return f"[{filename}, p. {page_start}]"


def render_citations(text: str, sources: list[Source]) -> str:
    """[1][3] → [fichier, p. 5][notes.pdf, p. 1] (same file and page written once); a ⚠️ after the group is kept."""
    by_n = {s.n: s for s in sources}

    def sub(m: re.Match) -> str:
        labels: list[str] = []
        for n in (int(x) for x in re.findall(r"\d+", m.group(1))):
            s = by_n.get(n)
            if s is not None:
                label = cite_label(s.filename, s.page_start, s.page_end)
                if label not in labels:
                    labels.append(label)
        if not labels:
            return ""
        return " " + "".join(labels) + (m.group(2) or "")

    return _GROUP.sub(sub, text)


def add_missing_citations(text: str, source_texts: list[str]) -> tuple[str, list[dict]]:
    """A fact sentence without any [n] gets [best] when the best source covers ≥ chat.citation_fix_support of its
    words (same measure as verify_citations). Headings and table rows are left alone."""
    chat = get_settings().section("chat")
    fix_support = float(chat["citation_fix_support"])
    min_words = int(chat.get("citation_min_words", 3))
    added: list[dict] = []
    lines = text.split("\n")
    for li, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "|")):
            continue
        pos = 0
        for sent in fact_sentences(stripped):
            i = line.find(sent, pos)
            if i < 0:
                continue
            pos = i + len(sent)
            if _HAS_CITE.search(sent) or len(set(bm25.tokenize(sent))) < min_words:
                continue
            support = [citation_support(sent, t) for t in source_texts]
            best = max(range(len(support)), key=support.__getitem__) if support else None
            if best is None or support[best] < fix_support:
                continue
            end = i + _TAIL.search(sent).start()
            mark = f" [{best + 1}]"
            line = line[:end] + mark + line[end:]
            pos += len(mark)
            added.append({"sentence": " ".join(sent.split())[:140], "to": best + 1, "support": round(support[best], 2)})
        lines[li] = line
    return "\n".join(lines), added


def strip_title(text: str, title: str) -> str:
    """Remove a first heading line that repeats the chapter title (the program writes it)."""
    lines = text.lstrip().split("\n")
    if not lines:
        return ""
    first = _GROUP.sub("", lines[0])                        # "8. Lien avec les notes [1]" (no '#') too
    head = " ".join(fold(_PLAIN.sub(" ", first)).split()).strip(" :.")
    t = " ".join(fold(_PLAIN.sub(" ", title)).split()).strip(" :.")
    if head and (head == t or (lines[0].lstrip().startswith("#") and (head in t or t in head))):
        return "\n".join(lines[1:]).strip()
    return text.strip()


def strip_marker_blocks(text: str, markers: list[str]) -> tuple[str, int]:
    """Remove from the summary the « À retenir » / « Point clé » blocks the model rewrote: the code adds the box
    copied word for word from the IR. A block = a paragraph whose first line starts with a marker (Markdown and
    citations removed). Returns (text, blocks removed)."""
    folded = [fold(m) for m in markers]
    kept: list[str] = []
    removed = 0
    for para in re.split(r"\n\s*\n", text.strip()):
        first = para.strip().split("\n", 1)[0]
        plain = " ".join(fold(_PLAIN.sub(" ", _GROUP.sub(" ", first))).split()).strip(" :.-")
        if any(plain == m or plain.startswith(m + " ") for m in folded):
            removed += 1
            continue
        kept.append(para)
    return "\n\n".join(kept), removed


def box_text(blocks: list[Block], markers: list[str]) -> str:
    """Text of an "À retenir" box, word for word, without its marker ("**A retenir**", a heading "A retenir",
    "**Point cle pour ce cours** :")."""
    folded = [fold(m) for m in markers]

    def is_marker(t: str) -> bool:
        t = fold(_PLAIN.sub(" ", t)).strip(" :.")
        return any(t == m or t.startswith(m + " ") for m in folded)

    out: list[str] = []
    for b in blocks:
        t = b.text.strip()
        if b.type == "heading" and is_marker(t):
            continue
        first, _, rest = t.partition("\n")
        if is_marker(first) and len(_PLAIN.sub("", first)) <= 40:
            t = rest.strip()
        else:
            m = _BOLD_LEAD.match(t)
            if m and is_marker(m.group(1)):
                t = t[m.end():].strip()
        if t:
            out.append(t)
    return "\n\n".join(out)


def figure_description(text: str, max_chars: int) -> str:
    """The describe-v3 description, cut at a line end after max_chars (with "…")."""
    t = text.strip()
    t = re.sub(r"^#+\s*Description de la figure\s*\n+", "", t)
    # its own "## Éléments visibles" headings would take a chapter's level in the course: bold text instead
    t = re.sub(r"(?m)^[ \t]*#+[ \t]*(.+?)[ \t]*#*[ \t]*$", r"**\1**", t)
    if len(t) <= max_chars:
        return t
    cut = t.rfind("\n", 0, max_chars)
    return (t[:cut] if cut > max_chars // 3 else t[:max_chars]).rstrip() + "\n…"


def _course_source(n: int, c) -> Source:
    return Source(n=n, kind="course", filename=c.filename, page_start=c.page_start, page_end=c.page_end, text=c.text,
                  ref=c.id)


def chapter_sources(ch: Chapter) -> list[list[Source]]:
    """The course sources of the chapter, in parts of at most resume.max_chapter_chars (consecutive chunks),
    numbered from 1 in each part."""
    max_chars = int(_cfg()["max_chapter_chars"])
    parts: list[list] = []
    size = 0
    for c in ch.chunks:
        if not parts or (parts[-1] and size + len(c.text) > max_chars):
            parts.append([])
            size = 0
        parts[-1].append(c)
        size += len(c.text)
    return [[_course_source(i, c) for i, c in enumerate(items, start=1)] for items in parts if items]


def notes_sources(ch: Chapter) -> list[Source]:
    """The notes passages [1..k], then the course chunks of the chapter (to check the notes) up to
    resume.max_chapter_chars."""
    out = [Source(n=i, kind="notes", filename=p.filename, page_start=p.page, text=p.text, ref=p.block_id)
           for i, p in enumerate(ch.notes, start=1)]
    budget = int(_cfg()["max_chapter_chars"])
    for c in ch.chunks:
        if budget - len(c.text) < 0:
            break
        budget -= len(c.text)
        out.append(_course_source(len(out) + 1, c))
    return out


def _source_lines(sources: list[Source]) -> list[str]:
    lines = [P.SOURCES_HEADER]
    for s in sources:
        page = "" if s.page_start is None else (
            f", p. {s.page_start}" if s.page_end in (None, s.page_start) else f", p. {s.page_start}-{s.page_end}")
        label = P.NOTES_LABEL if s.kind == "notes" else (P.COURSE_LABEL if s.kind == "course_check" else "")
        lines += [P.SOURCE_LINE.format(n=s.n, label=label, filename=s.filename, page=page), s.text.strip(), ""]
    return lines


def build_messages(title: str, sources: list[Source], language: str, *, part: tuple[int, int] | None = None
                   ) -> list[dict]:
    system = P.CHAPTER_SYSTEM.format(language=P.LANGUAGE_NAMES.get(language, "French"))
    task = P.TASK.format(title=title)
    if part and part[1] > 1:
        task += P.PART_NOTE.format(i=part[0], n=part[1])
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(_source_lines(sources) + [task])}]


def build_notes_messages(chapter: str, sources: list[Source], language: str, *, only_notes: bool) -> list[dict]:
    title = P.NOTES_TITLE.get(language, P.NOTES_TITLE["fr"])
    lang = P.LANGUAGE_NAMES.get(language, "French")
    system = (P.ONLY_NOTES_SYSTEM if only_notes else P.NOTES_SYSTEM).format(title=title, language=lang)
    shown = [s.model_copy(update={"kind": "course_check"}) if s.kind == "course" else s for s in sources]
    task = P.NOTES_TASK.format(title=title, chapter=chapter)
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(_source_lines(shown) + [task])}]


def _verbatim_notes(sources: list[Source]) -> str:
    return "\n".join(f"- « {' '.join(s.text.split())} » {cite_label(s.filename, s.page_start)}"
                     for s in sources if s.kind == "notes")


async def _ask(messages: list[dict], version: str, refresh: bool, job_id: str | None) -> str:
    cfg = _cfg()
    return await llm.chat(messages, role=str(cfg["role"]), temperature=float(cfg["temperature"]),
                          max_tokens=int(cfg["max_tokens"]), prompt_version=version, refresh=refresh, job_id=job_id)


def keep_note_lines(text: str, notes_ns: set[int]) -> tuple[str, int]:
    """The "✍️ Tes notes" part keeps only the lines that cite a notes source: a line citing only the course repeats
    the course summary (seen on 2026-11-30: 10 of 13 bullets). Returns (text, lines dropped)."""
    kept: list[str] = []
    dropped = 0
    for line in text.split("\n"):
        if not line.strip():
            continue
        if any(int(n) in notes_ns for n in re.findall(r"\[(\d+)\]", line)):
            kept.append(line)
        else:
            dropped += 1
    return "\n".join(kept), dropped


def _check(res: ChapterResult, stats: dict, raw: str, sources: list[Source], title: str | None,
           notes_ns: set[int] | None = None) -> str:
    """Clean, verify and complete the citations of one answer; update the stats. Returns the text with [n].
    With notes_ns (the notes call): only the lines citing a notes source are kept."""
    text, valid, invalid = clean_citations(raw.strip(), len(sources))
    res.invalid_citations += invalid
    if title:
        text = strip_title(text, title)
        markers = list(get_settings().section("merge").get("important_markers", []))
        text, removed = strip_marker_blocks(text, markers)          # the 📌 box is added by the code
        stats["boxes_removed"] = stats.get("boxes_removed", 0) + removed
    if valid:
        text, fixed, unsupported = verify_citations(text, [s.text for s in sources], mark=WARN)
        res.citations_fixed += fixed
        res.citations_unsupported += unsupported
    text, added = add_missing_citations(text, [s.text for s in sources])
    if notes_ns is not None:
        text, dropped = keep_note_lines(text, notes_ns)
        stats["notes_lines_dropped"] = stats.get("notes_lines_dropped", 0) + dropped
        added = [a for a in added if a["sentence"][:60] in " ".join(text.split())]
    res.citations_added += added
    parts, uncited = uncited_parts(text)
    uncited_by_model = uncited + len(added)
    stats["parts"] += parts
    stats["cited_by_model"] += parts - uncited_by_model
    stats["added_by_code"] += len(added)
    stats["uncited"] += uncited
    return text


async def write_chapter(ch: Chapter, language: str, *, refresh: bool = False, job_id: str | None = None
                        ) -> ChapterResult:
    cfg = _cfg()
    t0 = time.perf_counter()
    res = ChapterResult(key=ch.key, title=ch.title, merged_titles=ch.merged_titles, pages=ch.pages,
                        model=get_settings().model(str(cfg["role"])).id)
    stats = {"parts": 0, "uncited": 0, "cited_by_model": 0, "added_by_code": 0, "calls": 0,
             "notes_passages": len(ch.notes)}
    course_parts = chapter_sources(ch)
    bodies: list[str] = []
    for i, sources in enumerate(course_parts, start=1):
        raw = await _ask(build_messages(ch.title, sources, language, part=(i, len(course_parts))),
                         P.CHAPTER_PROMPT_VERSION, refresh, job_id)
        stats["calls"] += 1
        text = _check(res, stats, raw, sources, ch.title)
        if text:
            bodies.append(render_citations(text, sources))
        res.sources += [s.model_dump(include={"n", "kind", "filename", "page_start", "page_end", "ref"})
                        | {"call": f"cours {i}"} for s in sources]
    res.body = "\n\n".join(bodies)
    if ch.notes:
        sources = notes_sources(ch)
        raw = await _ask(build_notes_messages(ch.title, sources, language, only_notes=not ch.chunks),
                         P.NOTES_PROMPT_VERSION, refresh, job_id)
        stats["calls"] += 1
        notes_ns = {s.n for s in sources if s.kind == "notes"}
        text = _check(res, stats, raw, sources, None, notes_ns=notes_ns)
        if text:
            res.notes = render_citations(text, sources)
        else:
            res.notes_fallback = True
            res.notes = _verbatim_notes(sources)
        res.sources += [s.model_dump(include={"n", "kind", "filename", "page_start", "page_end", "ref"})
                        | {"call": "notes"} for s in sources]
    markers = list(get_settings().section("merge").get("important_markers", []))
    filename = ch.chunks[0].filename if ch.chunks else ""
    for group in ch.important:
        t = box_text(group, markers)
        if t:
            res.important.append({"text": t, "citation": cite_label(filename, group[0].page)})
    if cfg.get("show_figures", True):
        max_chars = int(cfg["max_figure_description_chars"])
        for f in ch.figures:
            res.figures.append({"image_path": f.image_path, "page": f.page,
                                "description": figure_description(f.text, max_chars),
                                "citation": cite_label(filename, f.page)})
    stats["cited_ratio"] = round(1 - stats["uncited"] / stats["parts"], 3) if stats["parts"] else None
    stats["fixed"] = len(res.citations_fixed)
    stats["unsupported"] = len(res.citations_unsupported)
    res.stats = stats
    res.duration_ms = int((time.perf_counter() - t0) * 1000)
    return res
