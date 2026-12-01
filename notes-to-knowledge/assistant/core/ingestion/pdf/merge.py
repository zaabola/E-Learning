"""Merge the blocks of all pages into one document (P1-T17, light version: decision 008).

Input: the blocks of every page, in reading order (P1-T16 in models mode: Super VL already reads each page in
order, verified on 3 PDFs on 2026-11-28). Steps, in this order:

1. **Document title**: the first block of the first page, when it is a heading, is the title of the document. It
   is kept, goes to `MergeResult.title`, and stays out of the `section_path` of the other blocks.
2. **Headers / footers** (merge.*), at the EDGE of a page only (its first / last `edge_blocks` blocks: position in
   the page, never the P1-T16 bboxes, which are not reliable enough). A non-heading block of at most
   `header_footer_max_chars` characters is removed when:
   - its text (folded, every number → #) repeats on ≥ `header_footer_min_pages` pages; or
   - it is a page number ("3", "page 3", "p. 3", "3 / 13") or ends with one ("Cours de biologie page 2"),
     without a final full stop.
   A heading is removed only when it repeats the document title. Other headings are never removed.
3. **Paragraph split across two pages**: the last block of page N and the first of page N+1 are joined when both
   are paragraphs, the first does not end with `sentence_end_chars` and the second starts with a lowercase letter.
   Only `Block.text` is joined: the absorbed block's `debug` is never copied (it never goes into any text).
4. **Heading levels made regular** (Super VL does not keep them across pages): title 1; a heading starting with a
   `heading_keywords` word, "2." or "5 (suite)." is a chapter (2); "2.1" a sub-part (3, one more per dot); an
   unnumbered heading keeps its offset from the smallest heading level of its page.
5. **section_path** from the regular levels (a heading's path ends with itself), across pages. Then **important**
   (decision 009): a block starting with a `important_markers` word ("**A retenir** : …") is important, and so is
   the section under a heading that is such a word ("A retenir"), up to the next heading of the same or a higher level.
6. Language of the joined blocks and of the document, then the final ids `doc:p<page>:b<n>` (the provisional id
   stays in `Block.debug["provisional_id"]`).

Block.debug is for the dev UI only: never shown to students, never indexed.
"""

import logging
import re
import time
from collections import Counter, defaultdict

from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.ingestion.ir_store import block_id
from assistant.core.ingestion.normalize import detect_language, document_language, fold
from assistant.core.models import Block, Lang
from assistant.core.runtime import metrics

log = logging.getLogger(__name__)

_MD = re.compile(r"[*_`#>\[\]]+")
_NUMBER = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")
# a page number alone, or at the end of a short footer: "3", "page 3", "p. 3", "3 / 13", "Page 3/13"
_PAGE_NUMBER_ALONE = re.compile(r"^(page|p\.)?\s*\d+(\s*/\s*\d+)?$", re.I)
_PAGE_NUMBER_END = re.compile(r"(\b(page|p\.)\s*\d+(\s*/\s*\d+)?|\b\d+\s*/\s*\d+)$", re.I)
_SUB_NUMBER = re.compile(r"^\d+(\.\d+)+\b")                        # 2.1, 1.2.3
_CHAPTER_NUMBER = re.compile(r"^\d+\s*(\(suite\))?\s*[.):]\s|^\d+\s*\(suite\)", re.I)   # "2. ", "5 (suite). "
_LEAD = re.compile(r"^[\s*_«\"'(\[]+")
# the word after a heading keyword must be a number: "Chapitre 2", "TD n°3", "Partie II", "Annexe A" ("Module de cout" is not)
_KEYWORD_NUMBER = re.compile(r"^(n°|no\.?|n\.)?([0-9]+|[ivxlc]+|[a-z])[.:)]?$")


class RemovedBlock(BaseModel):
    id: str
    page: int | None
    type: str
    text: str
    reason: str                                  # French, shown in the dev UI


class JoinedBlocks(BaseModel):
    into: str                                    # provisional id of the block that was continued (page N)
    absorbed: str                                # provisional id of the block joined to it (page N+1)
    pages: tuple[int, int]


class MergeResult(BaseModel):
    blocks: list[Block]
    title: str | None
    language: Lang
    removed: list[RemovedBlock] = []
    joined: list[JoinedBlocks] = []
    blocks_in: int = 0
    duration_ms: int = 0


def _cfg() -> dict:
    return get_settings().section("merge")


def _plain(text: str) -> str:
    return _SPACES.sub(" ", _MD.sub(" ", text)).strip()


def repeat_key(text: str) -> str:
    """Text compared between pages: Markdown removed, folded, every number → #, spaces collapsed."""
    return _NUMBER.sub("#", fold(_plain(text))).strip()


def is_page_number(text: str) -> bool:
    """'3', 'page 3', 'p. 3', '3 / 13', or a short footer ending with one ('… page 2'), with no final full stop."""
    t = _plain(text)
    return bool(t) and not t.endswith(".") and bool(_PAGE_NUMBER_ALONE.match(t) or _PAGE_NUMBER_END.search(t))


def regular_level(text: str, model_level: int, page_min: int, keywords: set[str]) -> int:
    """2 = chapter, 3 = sub-part (+1 per extra dot). Numbered or keyword headings by their numbering, the others
    by their offset from the smallest model level of their page."""
    t = _plain(text)
    m = _SUB_NUMBER.match(t)
    if m:
        return 2 + m.group().count(".")
    words = fold(t).split()
    keyword = len(words) >= 2 and words[0].rstrip(":.") in keywords and bool(_KEYWORD_NUMBER.match(words[1]))
    if keyword or _CHAPTER_NUMBER.match(t):
        return 2
    return 2 + max(0, model_level - page_min)


def starts_with_marker(text: str, markers: list[str]) -> str | None:
    """The marker the text starts with (Markdown removed, folded: "**À retenir** : …" → "a retenir"), else None."""
    t = fold(_plain(text))
    for m in sorted((fold(m) for m in markers), key=len, reverse=True):
        if m and re.match(rf"{re.escape(m)}\b", t):
            return m
    return None


def mark_important(blocks: list[Block], markers: list[str]) -> int:
    """Decision 009: a block whose text starts with a marker is important; a heading that IS a marker ("A retenir")
    makes itself and the blocks of its section important, up to the next heading of the same or a higher level.
    Never unsets `important` (legacy text_layer boxes). Returns the number of blocks marked."""
    marked = 0
    section_level: int | None = None              # level of the open marker heading
    for b in blocks:
        if b.type == "heading" and section_level is not None and (b.level or 2) <= section_level:
            section_level = None
        hit = starts_with_marker(b.text, markers)
        if b.type == "heading" and hit:
            section_level = b.level or 2
        if hit or section_level is not None:
            if not b.important:
                marked += 1
            b.important = True
            b.debug["important_by"] = hit or "section"
    return marked


def _by_page(blocks: list[Block]) -> dict[int, list[int]]:
    pages: dict[int, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        pages[b.page or 0].append(i)
    return pages


def merge_document(blocks: list[Block], *, doc_id: str, job_id: str | None = None) -> MergeResult:
    """Blocks of every page, in reading order → one document (see the module docstring). Never mutates the input."""
    t0 = time.perf_counter()
    cfg = _cfg()
    edge, min_pages = int(cfg["edge_blocks"]), int(cfg["header_footer_min_pages"])
    max_chars, ends = int(cfg["header_footer_max_chars"]), str(cfg["sentence_end_chars"])
    keywords = {fold(k) for k in cfg.get("heading_keywords") or []}
    work = [b.model_copy(deep=True) for b in blocks]
    for b in work:
        b.debug = {**b.debug, "provisional_id": b.id}
    res = MergeResult(blocks=[], title=None, language="unknown", blocks_in=len(blocks))

    # 1. title
    first_page = min((b.page or 0 for b in work), default=0)
    title_idx = 0 if work and work[0].type == "heading" and (work[0].page or 0) == first_page else None
    if title_idx is not None:
        res.title = _plain(work[0].text)
    title_key = repeat_key(work[title_idx].text) if title_idx is not None else None

    # 2. headers / footers (edge of the page only)
    pages = _by_page(work)
    edges: set[int] = set()
    for idx in pages.values():
        edges.update(idx[:edge])
        edges.update(idx[-edge:])
    edges.discard(title_idx)  # type: ignore[arg-type]
    seen_on: dict[str, set[int]] = defaultdict(set)
    for i in edges:
        b = work[i]
        if b.type != "heading" and len(_plain(b.text)) <= max_chars:
            seen_on[repeat_key(b.text)].add(b.page or 0)
    drop: dict[int, str] = {}
    for i in sorted(edges):
        b = work[i]
        key = repeat_key(b.text)
        if b.type == "heading":
            if title_key and key == title_key:
                drop[i] = "titre du document répété"
            continue
        if len(_plain(b.text)) > max_chars:
            continue
        if is_page_number(b.text):
            drop[i] = "numéro de page"
        elif len(seen_on[key]) >= min_pages:
            drop[i] = f"en-tête ou pied de page répété sur {len(seen_on[key])} pages"
    for i, why in drop.items():
        b = work[i]
        res.removed.append(RemovedBlock(id=b.id, page=b.page, type=b.type, text=b.text, reason=why))
    kept = [b for i, b in enumerate(work) if i not in drop]
    title_block = work[title_idx] if title_idx is not None else None

    # 3. paragraph split across two pages
    out: list[Block] = []
    for b in kept:
        prev = out[-1] if out else None
        if (prev is not None and prev.type == "paragraph" and b.type == "paragraph"
                and prev.page is not None and b.page == prev.page + 1 and _continues(prev.text, b.text, ends)):
            glue = "" if prev.text.rstrip().endswith("-") else " "
            prev.text = prev.text.rstrip() + glue + b.text.lstrip()     # text only: b.debug is never copied
            prev.language = detect_language(prev.text)
            prev.debug["joined"] = {"from": b.id, "page": b.page}
            res.joined.append(JoinedBlocks(into=prev.id, absorbed=b.id, pages=(prev.page, b.page)))
            continue
        out.append(b)

    # 4. regular heading levels, 5. section_path
    for idx in _by_page(out).values():
        heads = [out[i] for i in idx if out[i].type == "heading" and out[i] is not title_block]
        page_min = min((h.level or 1 for h in heads), default=1)
        for h in heads:
            h.debug["model_level"] = h.level
            h.level = regular_level(h.text, h.level or 1, page_min, keywords)
    stack: list[tuple[int, str]] = []
    for b in out:
        if b is title_block:
            b.level, b.section_path = 1, [_plain(b.text)]
            continue
        if b.type == "heading":
            while stack and stack[-1][0] >= (b.level or 2):
                stack.pop()
            stack.append((b.level or 2, _plain(b.text)))
        b.section_path = [t for _, t in stack]

    # 5b. important (decision 009): framed boxes "A retenir", "Définition"... (merge.important_markers)
    mark_important(out, cfg.get("important_markers") or [])

    # 6. language, final ids
    res.language = document_language(out)
    counters: Counter[int | None] = Counter()
    for b in out:
        b.id = block_id(doc_id, b.page, counters[b.page])
        counters[b.page] += 1
    res.blocks = out
    res.duration_ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.merge", duration_ms=res.duration_ms, job_id=job_id)
    log.info("merged %d blocks into %d (%d removed, %d joined)", len(blocks), len(out), len(res.removed),
             len(res.joined))
    return res


def _continues(text: str, next_text: str, ends: str) -> bool:
    """`text` does not end a sentence and `next_text` starts with a lowercase letter (accents included)."""
    tail = _MD.sub("", text).rstrip()
    head = _LEAD.sub("", next_text)
    return bool(tail) and bool(head) and tail[-1] not in ends and head[0].isalpha() and head[0].islower()
