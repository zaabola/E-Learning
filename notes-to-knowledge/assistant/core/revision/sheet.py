"""Revision sheet of one chapter — « mes notes vs le cours » (decision 011).

Same plan and same notes attachment as the structured course (`resume.plan.build_plan`), nothing of the course is
changed. Per chapter:
- with notes pages or figures: ONE Super VL call (role `revision.vision_role`) with the course text [n], the notes
  transcription [n], the IMAGE of each notes page (rendered from the PDF at pdf.render_dpi_ocr, not the preview) and
  the figure crops, each image named ("Image 1 : notes_manuscrites.pdf p. 1");
- without any image: text only, Lightning (role `revision.text_role`, llm.chat_json), to keep the vision quota.
The JSON is validated (Pydantic); every point's citations go through clean_citations + verify_citations (⚠️ when
unsupported) and become [fichier, p. X]. A proposed reading of a misread word is shown as a correction only if it
appears in the chapter's course text (folded), else "lecture incertaine".
"""

import asyncio
import logging
import re
import time
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from assistant.core.chat.engine import clean_citations, verify_citations
from assistant.core.config import get_settings
from assistant.core.db import connect
from assistant.core.ingestion.normalize import fold
from assistant.core.providers import llm, vision
from assistant.core.resume.plan import Chapter
from assistant.core.resume.writer import WARN, Source, add_missing_citations, render_citations
from assistant.core.revision import prompts as P

log = logging.getLogger(__name__)


class Point(BaseModel):
    text: str


class Check(BaseModel):
    read: str
    proposed: str = ""
    why: str = ""
    cite: int | None = None


class SheetJSON(BaseModel):
    essentiel: list[Point] = Field(default_factory=list)
    noted: list[int] = Field(default_factory=list)
    added: list[Point] = Field(default_factory=list)
    to_check: list[Check] = Field(default_factory=list)


class ChapterSheet(BaseModel):
    key: str
    title: str
    has_notes: bool = False
    essentiel: list[str] = []          # rendered points, citations [fichier, p. X] (supported ones only)
    essentiel_dropped: list[str] = []  # debug: points without citation or with an unsupported one (⚠️)
    hidden: bool = False               # no supported point: the chapter is not shown
    noted: list[str] = []              # ✅ key points covered by the notes (decided by the code, see classify)
    partly_noted: list[str] = []       # 🟡 key points partly covered by the notes
    not_noted: list[str] = []          # ❌ key points absent from the notes
    added: list[str] = []              # ➕ what the notes add
    to_check: list[dict] = []          # ⚠️ {read, proposed, confirmed, why, citation}
    images: list[dict] = []            # debug: {label, path}
    prompt: str = ""                   # debug
    role: str = ""
    model: str = ""
    citations_fixed: list[dict] = []
    citations_unsupported: list[dict] = []
    invalid_citations: list[int] = []
    model_noted: list[str] = []        # debug: what the model said was noted (the code has the last word)
    coverage: list[dict] = []          # debug: {point, support} against all the notes
    added_dropped: list[str] = []      # debug: ➕ lines already in the course
    duration_ms: int = 0


def _cfg() -> dict:
    return get_settings().section("revision")


def sources_of(ch: Chapter) -> list[Source]:
    """Course chunks [1..k] (up to revision.max_chars_per_chapter), then the notes passages."""
    budget = int(_cfg()["max_chars_per_chapter"])
    out: list[Source] = []
    for c in ch.chunks:
        if out and budget - len(c.text) < 0:
            break
        budget -= len(c.text)
        out.append(Source(n=len(out) + 1, kind="course", filename=c.filename, page_start=c.page_start,
                          page_end=c.page_end, text=c.text, ref=c.id))
    for p in ch.notes:
        out.append(Source(n=len(out) + 1, kind="notes", filename=p.filename, page_start=p.page, text=p.text,
                          ref=p.block_id))
    return out


def note_pages(ch: Chapter) -> list[tuple[str, str, int]]:
    """(doc_id, filename, page) of the notes pages of the chapter, in order, at most revision.max_note_pages."""
    seen: list[tuple[str, str, int]] = []
    for p in ch.notes:
        key = (p.doc_id, p.filename, p.page)
        if p.page is not None and key not in seen:
            seen.append(key)
    return seen[: int(_cfg()["max_note_pages"])]


def render_note_page(doc_id: str, page: int) -> tuple[Image.Image, str] | None:
    """The notes page rendered from its PDF at pdf.render_dpi_ocr (saved under data/revision/ for the dev UI)."""
    import pypdfium2 as pdfium

    s = get_settings()
    row = connect().execute("SELECT path, kind FROM documents WHERE id=?", (doc_id,)).fetchone()
    if row is None or row["kind"] != "pdf":
        return None
    dpi = int(s.section("pdf")["render_dpi_ocr"])
    out = s.data_dir / "revision" / f"{doc_id}_p{page}_{dpi}dpi.png"
    if out.exists():
        return Image.open(out).convert("RGB"), str(out)
    doc = pdfium.PdfDocument(str(s.data_dir / row["path"]))
    try:
        img = doc[page - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        doc.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return img, str(out)


async def chapter_images(ch: Chapter) -> list[tuple[Image.Image, str, str]]:
    """(image, label, path): notes pages, then figure crops, at most vision.max_images_per_call."""
    out: list[tuple[Image.Image, str, str]] = []
    for doc_id, filename, page in note_pages(ch):
        r = await asyncio.to_thread(render_note_page, doc_id, page)
        if r:
            out.append((r[0], P.NOTES_IMAGE_LABEL.format(filename=filename, page=page), r[1]))
    for f in ch.figures[: int(_cfg()["max_figures"])]:
        if f.image_path and Path(f.image_path).exists():
            img = await asyncio.to_thread(lambda p=f.image_path: Image.open(p).convert("RGB"))
            out.append((img, P.FIGURE_IMAGE_LABEL.format(page=f.page), f.image_path))
    return out[: int(get_settings().section("vision")["max_images_per_call"])]


def build_prompt(ch: Chapter, sources: list[Source], language: str, *, has_notes: bool, has_figures: bool,
                 all_notes: str = "") -> str:
    cfg = _cfg()
    lang = P.LANGUAGE_NAMES.get(language, "French")
    lines: list[str] = []
    for s in sources:
        page = "" if s.page_start is None else f", p. {s.page_start}"
        lines += [P.SOURCE_LINE.format(n=s.n, label=P.NOTES_LABEL if s.kind == "notes" else "", filename=s.filename,
                                       page=page), s.text.strip(), ""]
    return P.SHEET.format(title=ch.title, notes_part=P.NOTES_PART if has_notes else "",
                          figures_part=P.FIGURES_PART if has_figures else "", min_points=cfg["min_points"],
                          max_points=cfg["max_points"], language=lang,
                          notes_tasks=(P.NOTES_TASKS.format(language=lang) if has_notes else P.NO_NOTES_TASKS),
                          sources="\n".join(lines).strip(),
                          all_notes=P.ALL_NOTES.format(notes=all_notes) if has_notes and all_notes else "")


def confirmed_reading(proposed: str, course_text: str) -> bool:
    """The proposed reading counts as a correction only if all its words appear in the course text (folded)."""
    words = re.findall(r"[a-z0-9]+", fold(proposed))
    course = set(re.findall(r"[a-z0-9]+", fold(course_text)))
    return bool(words) and all(w in course for w in words)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text))


def same_reading(read: str, proposed: str) -> bool:
    return _words(read) == _words(proposed)


def read_in_notes(read: str, notes_text: str) -> bool:
    """The misread word must be in the transcribed text of the chapter's notes (folded, as consecutive words)."""
    words, notes = _words(read), _words(notes_text)
    return bool(words) and any(notes[i:i + len(words)] == words for i in range(len(notes) - len(words) + 1))


_SKIP_LEAD = re.compile(r"^[\d\s.,:;()\-]+")


def skipped_chapter(title: str) -> bool:
    """Title (folded, leading numbering removed) starting with one of revision.skip_chapter_keywords."""
    t = _SKIP_LEAD.sub("", " ".join(fold(title).split()))
    return any(t.startswith(fold(k)) for k in _cfg().get("skip_chapter_keywords", []))


def _cite_point(res: ChapterSheet, text: str, sources: list[Source], *, only: set[int] | None = None) -> str:
    """Clean, verify and complete the citations of one point, then [n] → [fichier, p. X]."""
    t, valid, invalid = clean_citations(text.strip(), len(sources))
    res.invalid_citations += invalid
    texts = [s.text for s in sources]
    if valid:
        t, fixed, unsupported = verify_citations(t, texts, mark=WARN)
        res.citations_fixed += fixed
        res.citations_unsupported += unsupported
    t, _ = add_missing_citations(t, texts)
    if only is not None and not any(int(n) in only for n in re.findall(r"\[(\d+)\]", t)):
        return ""
    return render_citations(t, sources)


async def write_sheet(ch: Chapter, language: str, *, refresh: bool = False, job_id: str | None = None,
                      all_notes: str = "") -> ChapterSheet:
    cfg = _cfg()
    t0 = time.perf_counter()
    sources = sources_of(ch)
    has_notes = bool(ch.notes)
    images = await chapter_images(ch)
    prompt = build_prompt(ch, sources, language, has_notes=has_notes,
                          has_figures=any(lbl.startswith("schéma") for _, lbl, _ in images), all_notes=all_notes)
    res = ChapterSheet(key=ch.key, title=ch.title, has_notes=has_notes, prompt=prompt,
                       images=[{"label": lbl, "path": path} for _, lbl, path in images])
    if images:
        res.role = str(cfg["vision_role"])
        out = await vision.vlm(prompt, [img for img, _, _ in images], role=res.role, json_schema=SheetJSON,
                               prompt_version=P.REVISION_PROMPT_VERSION, labels=[lbl for _, lbl, _ in images],
                               job_id=job_id, max_tokens=int(cfg["max_tokens"]), refresh=refresh)
    else:
        res.role = str(cfg["text_role"])
        out = await llm.chat_json([{"role": "user", "content": prompt}], SheetJSON, role=res.role,
                                  prompt_version=P.REVISION_PROMPT_VERSION, job_id=job_id,
                                  max_tokens=int(cfg["max_tokens"]), refresh=refresh)
    res.model = get_settings().model(res.role).id
    notes_ns = {s.n for s in sources if s.kind == "notes"}
    # 🎯 keeps only the points with a citation that the code confirms (no ⚠️); the others stay in the debug
    points: list[str] = []
    for p in out.essentiel[: int(cfg["max_points"])]:
        x = _cite_point(res, p.text, sources)
        if x and WARN not in x and re.search(r"\[[^\]]+\]", x):
            points.append(x)
        else:
            points.append("")
            res.essentiel_dropped.append(x or p.text)
    res.essentiel = [p for p in points if p]
    res.hidden = not res.essentiel
    if has_notes:
        noted = {i for i in out.noted if 1 <= i <= len(points) and points[i - 1]}
        res.noted = [points[i - 1] for i in sorted(noted)]
        res.not_noted = [p for i, p in enumerate(points, start=1) if p and i not in noted]
        # ➕ keeps only what THIS chapter's notes support: the whole notes page is on the image, and lines about
        # other chapters came back unsupported (⚠️) on 2026-11-30
        res.added = [x for x in (_cite_point(res, a.text, sources, only=notes_ns) for a in out.added)
                     if x and WARN not in x]
        course_text = "\n".join(s.text for s in sources if s.kind == "course")
        chapter_notes = "\n".join(s.text for s in sources if s.kind == "notes")
        for c in out.to_check:
            # kept only if the word is in THIS chapter's notes and the proposal differs from it
            if not c.read.strip() or same_reading(c.read, c.proposed.strip("? ")) \
                    or not read_in_notes(c.read, chapter_notes):
                continue
            proposed = c.proposed.strip().strip("?").strip()
            src = next((s for s in sources if s.n == c.cite and s.kind == "notes"), None) or \
                next((s for s in sources if s.kind == "notes"), None)
            res.to_check.append({"read": c.read.strip(), "proposed": proposed,
                                 "confirmed": bool(proposed) and confirmed_reading(proposed, course_text),
                                 "why": c.why.strip(),
                                 "citation": f"[{src.filename}, p. {src.page_start}]" if src and src.page_start
                                 else (f"[{src.filename}]" if src else "")})
    res.duration_ms = int((time.perf_counter() - t0) * 1000)
    return res


_CITES = re.compile(r"\s*\[[^\]]+\]")


def plain_point(text: str) -> str:
    """A rendered point without its citations and ⚠️ (what is measured)."""
    return _CITES.sub("", text).replace(WARN.strip(), "").strip()


def apply_readings(notes_text: str, sheets: list["ChapterSheet"]) -> str:
    """The notes text with the ⚠️ readings confirmed by the course replaced (« TimeCraft » → « Minecraft »).
    Only for the ✅ / 🟡 / ❌ measure: the notes shown never change."""
    out = notes_text
    for sh in sheets:
        for c in sh.to_check:
            if c.get("confirmed") and c.get("read") and c.get("proposed"):
                out = re.sub(rf"(?<!\w){re.escape(c['read'])}(?!\w)", c["proposed"], out, flags=re.IGNORECASE)
    return out


def classify(sheets: list["ChapterSheet"], all_notes: str, course_text: str) -> None:
    """The code decides, for chapters with notes: each 🎯 point is ✅ / 🟡 / ❌ by the share of its words found in
    ALL the notes (confirmed readings applied); a ➕ line already covered by the WHOLE course is dropped."""
    from assistant.core.chat.engine import citation_support

    cfg = _cfg()
    hi, lo = float(cfg["noted_min_support"]), float(cfg["partly_min_support"])
    max_course = float(cfg["added_max_course_support"])
    notes = apply_readings(all_notes, sheets)
    for sh in sheets:
        if not sh.has_notes:
            continue
        sh.model_noted = list(sh.noted)
        sh.noted, sh.partly_noted, sh.not_noted, sh.coverage = [], [], [], []
        for p in sh.essentiel:
            support = round(citation_support(plain_point(p), notes), 2)
            sh.coverage.append({"point": plain_point(p)[:120], "support": support})
            (sh.noted if support >= hi else sh.partly_noted if support >= lo else sh.not_noted).append(p)
        kept = []
        for a in sh.added:
            (sh.added_dropped if citation_support(plain_point(a), course_text) >= max_course else kept).append(a)
        sh.added = kept


def dedupe_checks(sheets: list["ChapterSheet"]) -> None:
    """A misread word appears once in the whole sheet: in the first chapter (in order) that kept it, i.e. the first
    one whose notes contain it."""
    seen: set[tuple[str, ...]] = set()
    for sh in sheets:
        kept = []
        for c in sh.to_check:
            key = tuple(_words(c["read"]))
            if key not in seen:
                seen.add(key)
                kept.append(c)
        sh.to_check = kept


def sheet_markdown(title: str, chapters: list[ChapterSheet]) -> str:
    out = [f"# Fiche de révision — {title}", ""]
    for ch in chapters:
        if ch.hidden:
            continue
        out += [f"## {ch.title}", "", "**🎯 L'essentiel**", ""] + [f"- {p}" for p in ch.essentiel] + [""]
        if ch.has_notes:
            out += ["**✅ Tu l'as noté**", ""] + ([f"- {p}" for p in ch.noted] or ["- (aucun point clé)"]) + [""]
            if ch.partly_noted:
                out += ["**🟡 En partie noté**", ""] + [f"- {p}" for p in ch.partly_noted] + [""]
            out += ["**❌ Tu ne l'as pas noté** (à réviser en priorité)", ""] + \
                ([f"- {p}" for p in ch.not_noted] or ["- (rien : tout est dans tes notes)"]) + [""]
            if ch.added:
                out += ["**➕ Ton apport**", ""] + [f"- {p}" for p in ch.added] + [""]
            if ch.to_check:
                out += ["**⚠️ À vérifier**", ""] + [f"- {check_line(c)}" for c in ch.to_check] + [""]
    return "\n".join(out).rstrip() + "\n"


def check_line(c: dict) -> str:
    if c["confirmed"]:
        fix = f"« {c['read']} » → « {c['proposed']} » ?"
    elif c["proposed"]:
        fix = f"« {c['read']} » : lecture incertaine (peut-être « {c['proposed']} », absent du cours)"
    else:
        fix = f"« {c['read']} » : lecture incertaine"
    return f"{fix}{' — ' + c['why'] if c['why'] else ''} {c['citation']}".strip()
