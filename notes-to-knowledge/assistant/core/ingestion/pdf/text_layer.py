"""Text-layer extraction (P1-T14): blocks with bboxes from the PDF text layer, for TEXT and MIXED pages.

pdfplumber instead of PyMuPDF (decision 004): there are no ready-made blocks / lines / spans, so lines and
paragraphs are rebuilt from the words. Two passes:

1. **Per page, in the CPU pool** (`read_page`): words outside the tables and the vector-figure zones (P1-T13;
   their characters go to the P1-T15 prompt), rows → lines (a large horizontal gap splits a row: a line
   never mixes two columns), tables → Markdown, and the histogram of the font sizes read.
2. **Whole document, in the calling process** (`build_blocks`, milliseconds): body size = the most frequent
   size of the document; headings (size ≥ heading_size_ratio × body, or a short line alone in bold), their
   levels (rank of the size among the document's heading sizes); paragraphs, lists, formulas; framed text
   boxes ("À retenir", P1-T13) → one paragraph block with important=True; section paths.

Reading order here is top → bottom, then left → right; real column order is P1-T17. A word cut at the end
of a line keeps its hyphen ("connais-sance"); the final rule is decided in P1-T17.
Bboxes are PDF points, origin at the top-left (pdfplumber convention).
"""

import logging
import re
import statistics
import time
import unicodedata
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.ingestion.ir_store import block_id
from assistant.core.ingestion.normalize import detect_language, normalize_text
from assistant.core.ingestion.pdf.analyze import BBox, PdfAnalysis
from assistant.core.ingestion.pdf.classify import PdfClassification
from assistant.core.models import Block, BlockType
from assistant.core.runtime import metrics
from assistant.core.runtime.cpu_pool import get_pool

log = logging.getLogger(__name__)

EXTRACTOR = "pdfplumber"
READ_CLASSES = ("TEXT", "MIXED")
_BOLD = re.compile(r"bold|black|heavy|semibold|demibold", re.IGNORECASE)
_BULLET = re.compile(r"^\s*([•▪○◦‣∙·●■□\-–—*]|\(cid:\d+\))\s+(?=\S)")   # (cid:N): a bullet glyph
                                                                             # without Unicode (seen on cours.pdf)
_NUMBER = re.compile(r"^\s*(\d{1,3}[.)]|[a-zA-Z][)])\s+(?=\S)")
_MATH = set("=+−×÷∑∏∫√≤≥^_<>±∞∂∆∇≈≠→←↔⇒⇔∈∉⊂⊆∪∩∀∃·")
_SENTENCE_END = (".", "!", "?", ":", "…")


class TextParams(BaseModel):
    """config.yaml `text_layer:` (passed to the pool as a value)."""
    heading_size_ratio: float = 1.15
    heading_bold_max_chars: int = 100
    heading_max_level: int = 6
    size_round_pt: float = 0.5
    size_tolerance_pt: float = 0.5
    same_row_ratio: float = 0.5
    column_gap_em: float = 2.0
    word_space_em: float = 0.15
    paragraph_gap_ratio: float = 0.8
    indent_em: float = 1.0
    short_line_ratio: float = 0.8
    formula_min_symbol_ratio: float = 0.2
    formula_min_symbols: int = 2
    script_size_ratio: float = 0.85
    list_item_gap_ratio: float = 1.2

    @classmethod
    def from_config(cls) -> "TextParams":
        return cls(**get_settings().section("text_layer"))


class Word(BaseModel):
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    bold: bool
    space_before: bool = True        # rendering: a space between this word and the previous one
    script: Literal["sub", "sup"] | None = None   # subscript / superscript (smaller, shifted): z_t, x^2


class Line(BaseModel):
    words: list[Word]
    x0: float
    x1: float
    top: float
    bottom: float
    size: float                      # dominant size (by characters), rounded to size_round_pt
    box: int | None = None           # index of the framed text box containing the line


class TableText(BaseModel):
    bbox: BBox
    markdown: str


class PageText(BaseModel):
    page: int
    width: float
    height: float
    lines: list[Line]
    tables: list[TableText]
    boxes: list[BBox]
    sizes: dict[float, int]          # rounded size → characters read as lines (tables, figures excluded)
    warnings: list[str] = []


class TextLayer(BaseModel):
    blocks: list[Block]
    pages: list[int]                 # pages read (TEXT and MIXED)
    body_size: float | None
    heading_sizes: list[float]       # largest first: level 1, 2, ...
    duration_ms: int
    warnings: list[str] = []


# --- helpers ------------------------------------------------------------------------------------------

def _round(size: float, step: float) -> float:
    return round(size / step) * step if step > 0 else size


def _center_in(o: dict, boxes: list[BBox]) -> bool:
    x, y = (float(o["x0"]) + float(o["x1"])) / 2, (float(o["top"]) + float(o["bottom"])) / 2
    return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)


def render(words: list[Word], *, bold: bool = True) -> str:
    """Words → text; consecutive bold words become one **…** run (also across lines)."""
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            out.append("**" + "".join(run).strip() + "**")
            run.clear()

    for i, w in enumerate(words):
        sep = " " if (w.space_before and i and not w.script) else ""
        if w.script:
            mark = "_" if w.script == "sub" else "^"
            w = w.model_copy(update={"text": mark + (w.text if len(w.text) == 1 else "{" + w.text + "}")})
        if bold and w.bold:
            if not run and sep:
                out.append(sep)
                sep = ""
            run.append(sep + w.text)
        else:
            flush()
            out.append(sep + w.text)
    flush()
    return "".join(out)


def _plain(words: list[Word]) -> str:
    return render(words, bold=False)


def _words(page, params: TextParams) -> list[Word]:
    raw = page.extract_words(extra_attrs=["fontname", "size"], keep_blank_chars=False, use_text_flow=False)
    return [Word(text=w["text"], x0=float(w["x0"]), x1=float(w["x1"]), top=float(w["top"]),
                 bottom=float(w["bottom"]), size=float(w["size"]), bold=bool(_BOLD.search(str(w["fontname"]))))
            for w in raw if str(w["text"]).strip()]


def words_to_lines(words: list[Word], params: TextParams, boxes: list[BBox] | None = None) -> list[Line]:
    """Rows by vertical middle, split at large horizontal gaps (columns), words of different framed boxes
    never on one line. Each word gets space_before from the gap to its left neighbour."""
    boxes = boxes or []

    def box_of(w: Word) -> int | None:
        x, y = (w.x0 + w.x1) / 2, (w.top + w.bottom) / 2
        return next((i for i, b in enumerate(boxes) if b[0] <= x <= b[2] and b[1] <= y <= b[3]), None)

    by_box: dict[int | None, list[Word]] = {}
    for w in words:
        by_box.setdefault(box_of(w), []).append(w)
    lines: list[Line] = []
    for box, ws in by_box.items():
        rows: list[list[Word]] = []
        mids: list[float] = []
        for w in sorted(ws, key=lambda w: ((w.top + w.bottom) / 2, w.x0)):
            mid = (w.top + w.bottom) / 2
            if rows and abs(mid - mids[-1]) <= params.same_row_ratio * max(w.size, rows[-1][-1].size):
                rows[-1].append(w)
            else:
                rows.append([w])
                mids.append(mid)
        for row in _attach_scripts(rows, params):
            row.sort(key=lambda w: w.x0)
            segment: list[Word] = []
            for w in row:
                if segment:
                    gap = w.x0 - segment[-1].x1
                    size = max(w.size, segment[-1].size)
                    if gap > params.column_gap_em * size:
                        lines.append(_line(segment, box, params))
                        segment = []
                    else:
                        w = w.model_copy(update={"space_before": gap > params.word_space_em * size})
                segment.append(w)
            if segment:
                lines.append(_line(segment, box, params))
    lines.sort(key=lambda l: (l.top, l.x0))
    return lines


def _attach_scripts(rows: list[list[Word]], params: TextParams) -> list[list[Word]]:
    """A row of small words that overlaps a neighbouring row vertically is its sub/superscripts."""
    def span(row: list[Word]) -> tuple[float, float]:
        return min(w.top for w in row), max(w.bottom for w in row)

    out: list[list[Word]] = []
    for row in rows:
        small = max(w.size for w in row)
        target = out[-1] if out else None
        if target is not None and small <= params.script_size_ratio * statistics.median(w.size for w in target):
            t0, t1 = span(target)
            r0, r1 = span(row)
            if r0 < t1 and r1 > t0:                # overlaps the row above: subscripts
                mid = (t0 + t1) / 2
                target.extend(w.model_copy(update={"script": "sub" if (w.top + w.bottom) / 2 > mid else "sup"})
                              for w in row)
                continue
        out.append(row)
    # superscript rows come before their row (sorted by middle): attach them to the row below
    merged: list[list[Word]] = []
    for row in out:
        prev = merged[-1] if merged else None
        if (prev is not None and max(w.size for w in prev) <= params.script_size_ratio *
                statistics.median(w.size for w in row)):
            p0, p1 = span(prev)
            r0, r1 = span(row)
            if p0 < r1 and p1 > r0:
                merged[-1] = row + [w.model_copy(update={"script": "sup"}) for w in prev]
                continue
        merged.append(row)
    for row in merged:                             # scripts close enough to fall in the row itself
        body = [w for w in row if not w.script]
        if len(body) < 2:
            continue
        ref = max(w.size for w in body)                # the row's text size
        large = [w for w in body if w.size > params.script_size_ratio * ref]
        mid = statistics.median((w.top + w.bottom) / 2 for w in large)
        for i, w in enumerate(row):
            if w.script or w.size > params.script_size_ratio * ref:
                continue
            offset = (w.top + w.bottom) / 2 - mid
            if abs(offset) > 0.15 * ref:
                row[i] = w.model_copy(update={"script": "sub" if offset > 0 else "sup"})
    return merged


def _line(words: list[Word], box: int | None, params: TextParams) -> Line:
    weights: Counter[float] = Counter()
    for w in words:
        weights[_round(w.size, params.size_round_pt)] += len(w.text)
    words = [words[0].model_copy(update={"space_before": True})] + words[1:]
    return Line(words=words, x0=min(w.x0 for w in words), x1=max(w.x1 for w in words),
                top=min(w.top for w in words), bottom=max(w.bottom for w in words),
                size=weights.most_common(1)[0][0], box=box)


# --- tables -------------------------------------------------------------------------------------------

def _cluster(values: list[float], tol: float = 1.0) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def _cell_text(words: list[Word], cell: BBox, params: TextParams) -> str:
    inside = [w for w in words if cell[0] <= (w.x0 + w.x1) / 2 <= cell[2] and cell[1] <= (w.top + w.bottom) / 2 <= cell[3]]
    text = " ".join(render(l.words) for l in words_to_lines(inside, params)) if inside else ""
    return text.replace("|", "\\|").strip()


def table_markdown(cells: list[BBox], words: list[Word], params: TextParams) -> str:
    """Grid from the cell edges; a slot covered by a merged cell repeats that cell's text (in both
    directions). The first row is the header."""
    if not cells:
        return ""
    xs = _cluster([v for c in cells for v in (c[0], c[2])])
    ys = _cluster([v for c in cells for v in (c[1], c[3])])
    texts: dict[BBox, str] = {}
    grid: list[list[str]] = []
    for top, bottom in zip(ys, ys[1:]):
        row = []
        for left, right in zip(xs, xs[1:]):
            cx, cy = (left + right) / 2, (top + bottom) / 2
            cell = next((c for c in cells if c[0] <= cx <= c[2] and c[1] <= cy <= c[3]), None)
            if cell is None:
                row.append("")
                continue
            if cell not in texts:
                texts[cell] = _cell_text(words, cell, params)
            row.append(texts[cell])
        grid.append(row)
    grid = [r for r in grid if any(r)]
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    keep = [k for k in range(width) if any(k < len(r) and r[k] for r in grid)]
    grid = [[r[k] if k < len(r) else "" for k in keep] for r in grid]

    def row(cells_: list[str]) -> str:
        return "| " + " | ".join(cells_) + " |"

    return "\n".join([row(grid[0]), row(["---"] * len(keep))] + [row(r) for r in grid[1:]])


# --- pass 1: one page (CPU pool) ----------------------------------------------------------------------

def read_page(pdf_path: str, page_no: int, skip: list[BBox], boxes: list[BBox], params: TextParams) -> PageText:
    """Words, lines, tables and size histogram of one page. `skip` = vector-figure zones (their characters
    are not read here); `boxes` = framed text boxes. Module-level, arguments only: runs in the pool."""
    warnings: list[str] = []
    import pdfplumber   # legacy text_layer mode only (decision 007): never loaded in models mode

    with pdfplumber.open(pdf_path, pages=[page_no]) as pdf:
        page = pdf.pages[0]
        width, height = float(page.width), float(page.height)
        try:
            found = page.find_tables()
        except Exception as e:  # noqa: BLE001 - table detection is best effort
            found = []
            warnings.append(f"page {page_no}: table detection failed ({type(e).__name__})")
        table_boxes: list[BBox] = [tuple(float(v) for v in t.bbox) for t in found]  # type: ignore[misc]
        all_words = _words(page, params)
        tables = []
        for t, tb in zip(found, table_boxes):
            md = table_markdown([tuple(float(v) for v in c) for c in t.cells], all_words, params)  # type: ignore[misc]
            if md:
                tables.append(TableText(bbox=tb, markdown=md))
        excluded = table_boxes + list(skip)
        text_page = page.filter(lambda o: o.get("object_type") != "char" or not _center_in(o, excluded))
        words = _words(text_page, params)
        sizes: Counter[float] = Counter()
        for c in text_page.chars:
            if str(c.get("text", "")).strip():
                sizes[_round(float(c["size"]), params.size_round_pt)] += 1
        page.close()
    return PageText(page=page_no, width=width, height=height, lines=words_to_lines(words, params, boxes),
                    tables=tables, boxes=list(boxes), sizes=dict(sizes), warnings=warnings)


# --- pass 2: whole document (calling process) ---------------------------------------------------------

def body_size(pages: list[PageText]) -> float | None:
    total: Counter[float] = Counter()
    for p in pages:
        total.update(p.sizes)
    return max(total, key=lambda s: (total[s], -s)) if total else None


def is_formula(text: str, params: TextParams) -> bool:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    n = sum(1 for c in chars if c in _MATH or "GREEK" in unicodedata.name(c, ""))
    return n >= params.formula_min_symbols and n / len(chars) >= params.formula_min_symbol_ratio


def _list_marker(text: str) -> re.Match | None:
    return _BULLET.match(text) or _NUMBER.match(text)


class _Para:
    def __init__(self, kind: Literal["text", "list", "formula", "heading"], line: Line) -> None:
        self.kind, self.lines, self.box, self.size = kind, [line], line.box, line.size
        self.items: list[list[Line]] = [[line]] if kind == "list" else []

    @property
    def last(self) -> Line:
        return self.lines[-1]

    @property
    def x0(self) -> float:
        return min(l.x0 for l in self.lines)

    @property
    def x1(self) -> float:
        return max(l.x1 for l in self.lines)

    @property
    def bbox(self) -> BBox:
        return (self.x0, self.lines[0].top, self.x1, max(l.bottom for l in self.lines))


def _kind(line: Line, heading_min: float, params: TextParams) -> str:
    text = _plain(line.words)
    if is_formula(text, params):                  # before headings: an equation may be set large
        return "formula"
    if line.box is None and line.size >= heading_min:
        return "heading"
    if _list_marker(text):
        return "list"
    return "text"


def _joins(p: _Para, line: Line, kind: str, params: TextParams) -> bool:
    prev = p.last
    size = max(line.size, prev.size)
    gap = line.top - prev.bottom
    max_gap = params.list_item_gap_ratio if (p.kind == "list" and kind == "list") else params.paragraph_gap_ratio
    if p.box != line.box or gap > max_gap * size or gap < -0.5 * size:
        return False
    if min(p.x1, line.x1) <= max(p.x0, line.x0):                   # no horizontal overlap: other column
        return False
    if abs(line.size - p.size) > params.size_tolerance_pt or p.kind == "formula" or kind == "formula":
        return False
    if p.kind == "heading" or kind == "heading":
        return p.kind == kind == "heading"
    if p.kind == "list":
        if kind == "list":
            return True                                           # next item of the same list
        return line.x0 > p.items[-1][0].x0 + 0.5 * size           # indented continuation of the item
    if kind == "list":
        return False
    first = p.lines[0].words
    hanging = len(p.lines) >= 1 and len(first) > 1 and abs(line.x0 - first[1].x0) <= 0.3 * size
    if line.x0 > p.x0 + params.indent_em * size and not hanging:   # indented line: new paragraph, unless it
        return False                                              # aligns with the 2nd word ("4 Pourquoi…")
    width = p.x1 - p.x0
    prev_text = _plain(prev.words).rstrip()
    if len(p.lines) > 1 and prev_text.endswith(_SENTENCE_END) and prev.x1 - p.x0 < params.short_line_ratio * width:
        return False
    return True


def _paragraphs(lines: list[Line], heading_min: float, params: TextParams) -> list[_Para]:
    paras: list[_Para] = []
    for line in lines:
        kind = _kind(line, heading_min, params)
        candidates = [p for p in paras if _joins(p, line, kind, params)]
        if candidates:
            p = min(candidates, key=lambda p: line.top - p.last.bottom)
            p.lines.append(line)
            if p.kind == "list":
                if kind == "list":
                    p.items.append([line])
                else:
                    p.items[-1].append(line)
        else:
            paras.append(_Para(kind, line))                       # type: ignore[arg-type]
    return paras


def _join_lines(lines: list[Line]) -> list[Word]:
    """Words of several lines; a line ending with '-' is glued to the next one (hyphen kept)."""
    words: list[Word] = []
    for line in lines:
        ws = list(line.words)
        if words:
            last = words[-1].text
            glued = len(last) > 1 and last.endswith("-") and last[-2].isalpha()   # "connais-" + "sance"
            ws[0] = ws[0].model_copy(update={"space_before": not glued})
        words.extend(ws)
    return words


def _list_text(p: _Para) -> str:
    items = []
    for item in p.items:
        text = render(_join_lines(item))
        m = _BULLET.match(_plain(item[0].words))
        if m:
            text = "- " + _BULLET.sub("", text, count=1) if _BULLET.match(text) else "- " + text
        items.append(text)
    return "\n".join(items)


def build_blocks(pages: list[PageText], *, doc_id: str, params: TextParams | None = None,
                 section_path: list[str] | None = None) -> tuple[list[Block], float | None, list[float]]:
    """Blocks of the whole document from the pages read in pass 1: (blocks, body size, heading sizes)."""
    params = params or TextParams.from_config()
    body = body_size(pages)
    heading_min = params.heading_size_ratio * body if body else float("inf")
    per_page = [(p, _paragraphs(p.lines, heading_min, params)) for p in pages]
    heading_sizes = sorted({para.size for _, paras in per_page for para in paras if para.kind == "heading"},
                           reverse=True)
    bold_level = min(len(heading_sizes) + 1, params.heading_max_level)
    stack: list[tuple[int, str]] = [(i + 1, t) for i, t in enumerate(section_path or [])]
    blocks: list[Block] = []

    for page, paras in per_page:
        items: list[tuple[BBox, BlockType, str, int | None, bool]] = []
        for t in page.tables:
            items.append((t.bbox, "table", t.markdown, None, False))
        boxed: dict[int, list[_Para]] = {}
        for para in paras:
            if para.box is not None:
                boxed.setdefault(para.box, []).append(para)
                continue
            words = _join_lines(para.lines)
            if para.kind == "heading":
                level = heading_sizes.index(para.size) + 1
                items.append((para.bbox, "heading", _plain(words), min(level, params.heading_max_level), False))
            elif para.kind == "formula":
                items.append((para.bbox, "formula", _plain(words), None, False))
            elif para.kind == "list":
                items.append((para.bbox, "list", _list_text(para), None, False))
            else:
                text = _plain(words)
                if (len(para.lines) == 1 and all(w.bold for w in words)
                        and len(text) <= params.heading_bold_max_chars and not text.rstrip().endswith(".")):
                    items.append((para.bbox, "heading", text, bold_level, False))
                else:
                    items.append((para.bbox, "paragraph", render(words), None, False))
        for box, box_paras in boxed.items():                       # "À retenir": one important block
            box_paras.sort(key=lambda p: (p.lines[0].top, p.x0))
            parts = [_list_text(p) if p.kind == "list" else render(_join_lines(p.lines)) for p in box_paras]
            items.append((page.boxes[box], "paragraph", "\n\n".join(parts), None, True))

        items.sort(key=lambda it: (it[0][1], it[0][0]))
        n = 0
        for bbox, type_, raw, level, important in items:
            text = normalize_text(raw)
            if not text.strip():
                continue
            if type_ == "heading":
                assert level is not None
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
            lang = detect_language(text) if type_ != "formula" else "unknown"
            blocks.append(Block(
                id=block_id(doc_id, page.page, n), type=type_, text=text, level=level, page=page.page,
                bbox=bbox, extractor=EXTRACTOR, confidence=1.0, important=important, language=lang,
                section_path=[t for _, t in stack],
            ))
            n += 1
    return blocks, body, heading_sizes


# --- whole document -----------------------------------------------------------------------------------

def page_zones(classification: PdfClassification, margin: float) -> dict[int, tuple[list[BBox], list[BBox]]]:
    """page → (figure zones to skip, with margin; framed text boxes) from the P1-T13 result."""
    out: dict[int, tuple[list[BBox], list[BBox]]] = {}
    for p in classification.pages:
        skip = [(f.bbox[0] - margin, f.bbox[1] - margin, f.bbox[2] + margin, f.bbox[3] + margin) for f in p.figures]
        boxes = [c.bbox for c in p.candidates
                 if c.decision != "figure" and (c.code_verdict == "boxed_text" or c.clip_kind in ("encadre", "texte"))]
        out[p.page] = (skip, boxes)
    return out


def extract_text_layer(pdf_path: str | Path, analysis: PdfAnalysis, classification: PdfClassification, *,
                       doc_id: str, parallel: bool = True, job_id: str | None = None) -> TextLayer:
    """Blocks of the TEXT and MIXED pages: pass 1 in the CPU pool (one task per page), pass 2 here."""
    t0 = time.perf_counter()
    params = TextParams.from_config()
    margin = float(get_settings().section("pdf").get("vector_crop_margin_pt", 0))
    zones = page_zones(classification, margin)
    numbers = [p.page for p in classification.pages if p.page_class in READ_CLASSES]
    path = str(pdf_path)
    work = partial(read_page, params=params)
    args = [(path, n, zones.get(n, ([], []))[0], zones.get(n, ([], []))[1]) for n in numbers]
    if parallel and len(numbers) > 1:
        pages = list(get_pool().map(work, *zip(*args)))
    else:
        pages = [work(*a) for a in args]
    blocks, body, heading_sizes = build_blocks(pages, doc_id=doc_id, params=params)
    ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.text_layer", duration_ms=ms, job_id=job_id)
    log.info("text layer: %d pages, %d blocks in %d ms (body %.1f pt)", len(pages), len(blocks), ms, body or 0)
    return TextLayer(blocks=blocks, pages=numbers, body_size=body, heading_sizes=heading_sizes, duration_ms=ms,
                     warnings=[w for p in pages for w in p.warnings])
