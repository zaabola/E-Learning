"""Plan of the structured course (Phase 5 light, version 1, decision 010).

- The **main document** (the one with the most chunks, or the one chosen) gives the chapters: one chapter per
  top-level section (`section_path[0]`, filled by the merge, P1-T17), in page order. A section shorter than
  `resume.min_chapter_chars` (title page, "Objectif du cours") is merged into the next chapter.
- Every **other document** (the student's notes) is cut into passages (its IR blocks, headings and very short blocks
  left out). Each passage goes to the chapter of its closest course chunk (cosine of the embeddings, cached) when the
  similarity is at least `resume.notes_attach_min_similarity`, otherwise to a last chapter "Notes complémentaires".
- The "À retenir" boxes (`Block.important`, decision 009) and the figures (`figure_description` blocks with a crop)
  of each chapter come from the IR of the main document.
No LLM call here.
"""

import hashlib
import json
import logging
import math

from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.db import connect
from assistant.core.ingestion.ir_store import IRNotFound, load_ir
from assistant.core.models import Block, Chunk
from assistant.core.providers.embeddings import embed_passages
from assistant.core.resume import prompts as P

log = logging.getLogger(__name__)

USABLE = ("indexed", "partial")


class NotePassage(BaseModel):
    block_id: str
    doc_id: str
    filename: str
    page: int | None = None
    text: str
    similarity: float | None = None          # with the closest course chunk
    closest_chapter: str | None = None       # title of that chunk's chapter (also when below the threshold)


class Chapter(BaseModel):
    key: str                                 # "ch01", ... ; "notes" for the additional notes
    title: str
    merged_titles: list[str] = []            # short sections merged into this chapter
    pages: list[int] = []
    chunks: list[Chunk] = []
    notes: list[NotePassage] = []
    important: list[list[Block]] = []        # groups of consecutive important blocks
    figures: list[Block] = []                # figure_description blocks with a crop


class Plan(BaseModel):
    notebook_id: str
    main_doc_id: str
    main_filename: str
    language: str
    documents: list[dict]                    # {id, filename, role: main | notes, chunks | passages}
    chapters: list[Chapter]
    content_hash: str


def _cfg() -> dict:
    return get_settings().section("resume")


def documents(notebook_id: str, doc_ids: list[str] | None = None) -> list[dict]:
    """Usable documents of the notebook (indexed or partial), in upload order, with their chunk count."""
    rows = connect().execute(
        "SELECT d.id, d.filename, d.status, d.language, COUNT(c.id) AS chunks FROM documents d"
        " LEFT JOIN chunks c ON c.doc_id = d.id WHERE d.notebook_id=? GROUP BY d.id ORDER BY d.created_at",
        (notebook_id,)).fetchall()
    return [dict(r) for r in rows if r["status"] in USABLE and (doc_ids is None or r["id"] in doc_ids)]


def main_document(docs: list[dict], main_doc_id: str | None = None) -> dict:
    if not docs:
        raise ValueError("ce notebook n'a aucun document indexé")
    if main_doc_id:
        for d in docs:
            if d["id"] == main_doc_id:
                return d
        raise ValueError(f"document principal inconnu : {main_doc_id}")
    return max(docs, key=lambda d: d["chunks"])        # first one on a tie (upload order)


def load_chunks(doc_id: str) -> list[Chunk]:
    return [Chunk.model_validate_json(r["json"])
            for r in connect().execute("SELECT json FROM chunks WHERE doc_id=? ORDER BY ord", (doc_id,))]


def course_language(main: dict, language: str | None) -> str:
    if language in ("fr", "en"):
        return language
    return main.get("language") if main.get("language") in ("fr", "en") else str(_cfg()["default_language"])


def content_hash(notebook_id: str, language: str, doc_ids: list[str] | None = None,
                 main_doc_id: str | None = None) -> str:
    """Hash of everything the course depends on (chunk texts of the documents in scope, language, prompt version,
    model, resume settings, main document actually used), from the database only: the UI compares it with the last
    course's."""
    docs = documents(notebook_id, doc_ids)
    s = get_settings()
    parts = {
        "docs": [(d["id"], [(c.id, c.text) for c in load_chunks(d["id"])]) for d in docs],
        "main": main_doc_id, "language": language, "prompt": P.CHAPTER_PROMPT_VERSION,
        "model": s.model(str(_cfg()["role"])).id, "resume": _cfg(),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def chapters_from_chunks(chunks: list[Chunk], fallback_title: str) -> list[Chapter]:
    """One chapter per top-level section, in order; short sections merged into the next one (the last one into the
    previous one)."""
    groups: list[Chapter] = []
    for c in chunks:
        title = c.section_path[0] if c.section_path else ""
        if not groups or groups[-1].title != title:
            groups.append(Chapter(key="", title=title))
        groups[-1].chunks.append(c)
    min_chars = int(_cfg()["min_chapter_chars"])

    def size(ch: Chapter) -> int:
        return sum(len(c.text) for c in ch.chunks)

    merged: list[Chapter] = []
    carry: list[Chapter] = []
    for g in groups:
        if size(g) + sum(size(x) for x in carry) < min_chars:
            carry.append(g)
            continue
        g.chunks = [c for x in carry for c in x.chunks] + g.chunks
        g.merged_titles = [x.title for x in carry if x.title]
        merged.append(g)
        carry = []
    if carry:
        if merged:
            merged[-1].chunks += [c for x in carry for c in x.chunks]
            merged[-1].merged_titles += [x.title for x in carry if x.title]
        else:
            merged.append(Chapter(key="", title=carry[-1].title, chunks=[c for x in carry for c in x.chunks]))
    for i, ch in enumerate(merged, start=1):
        ch.key = f"ch{i:02d}"
        ch.title = ch.title or fallback_title
        ch.pages = sorted({p for c in ch.chunks for p in (c.page_start, c.page_end) if p is not None})
    return merged


def add_boxes_and_figures(chapters: list[Chapter], blocks: list[Block]) -> None:
    by_id = {b.id: (i, b) for i, b in enumerate(blocks)}
    for ch in chapters:
        ids = [bid for c in ch.chunks for bid in c.block_ids if bid in by_id]
        ordered = sorted({by_id[b][0] for b in ids})
        last = -2
        for i in ordered:
            b = blocks[i]
            if b.important:
                if i == last + 1 and ch.important:
                    ch.important[-1].append(b)
                else:
                    ch.important.append([b])
                last = i
            if b.type == "figure_description" and b.image_path:
                ch.figures.append(b)


def note_passages(doc: dict) -> list[NotePassage]:
    """Passages of a notes document: its IR blocks (headings and blocks shorter than resume.note_min_chars left
    out); its chunks when the IR is missing."""
    min_chars = int(_cfg()["note_min_chars"])
    try:
        blocks = load_ir(doc["id"]).blocks
    except IRNotFound:
        return [NotePassage(block_id=c.id, doc_id=doc["id"], filename=doc["filename"], page=c.page_start, text=c.text)
                for c in load_chunks(doc["id"])]
    return [NotePassage(block_id=b.id, doc_id=doc["id"], filename=doc["filename"], page=b.page, text=b.text.strip())
            for b in blocks if b.type != "heading" and len(b.text.strip()) >= min_chars]


def _cos(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


async def attach_notes(chapters: list[Chapter], passages: list[NotePassage], *, job_id: str | None = None
                       ) -> list[NotePassage]:
    """Put each passage in the chapter of its closest course chunk (≥ resume.notes_attach_min_similarity). Returns
    the passages left over (→ "Notes complémentaires")."""
    if not passages:
        return []
    owners = [(ch, c) for ch in chapters for c in ch.chunks]
    if not owners:
        return list(passages)
    vectors = await embed_passages([c.embed_text for _, c in owners] + [p.text for p in passages], job_id=job_id)
    chunk_vecs, passage_vecs = vectors[:len(owners)], vectors[len(owners):]
    threshold = float(_cfg()["notes_attach_min_similarity"])
    left: list[NotePassage] = []
    for p, v in zip(passages, passage_vecs):
        sims = [_cos(v, w) for w in chunk_vecs]
        best = max(range(len(sims)), key=sims.__getitem__)
        p.similarity = round(sims[best], 3)
        p.closest_chapter = owners[best][0].title
        if sims[best] >= threshold:
            owners[best][0].notes.append(p)
        else:
            left.append(p)
    return left


async def build_plan(notebook_id: str, *, language: str | None = "auto", main_doc_id: str | None = None,
                     doc_ids: list[str] | None = None, job_id: str | None = None) -> Plan:
    docs = documents(notebook_id, doc_ids)
    main = main_document(docs, main_doc_id)
    lang = course_language(main, language)
    try:
        ir = load_ir(main["id"])
        blocks, title = ir.blocks, ir.title
    except IRNotFound:
        blocks, title = [], None
    chapters = chapters_from_chunks(load_chunks(main["id"]), title or main["filename"])
    add_boxes_and_figures(chapters, blocks)
    doc_info = [{"id": main["id"], "filename": main["filename"], "role": "main", "chunks": main["chunks"]}]
    passages: list[NotePassage] = []
    for d in docs:
        if d["id"] != main["id"]:
            ps = note_passages(d)
            passages += ps
            doc_info.append({"id": d["id"], "filename": d["filename"], "role": "notes", "passages": len(ps)})
    left = await attach_notes(chapters, passages, job_id=job_id)
    if left:
        chapters.append(Chapter(key="notes", title=P.EXTRA_NOTES_CHAPTER.get(lang, P.EXTRA_NOTES_CHAPTER["fr"]),
                                notes=left))
    return Plan(notebook_id=notebook_id, main_doc_id=main["id"], main_filename=main["filename"], language=lang,
                documents=doc_info, chapters=chapters,
                content_hash=content_hash(notebook_id, lang, doc_ids, main["id"]))
