"""PDF page analysis (P1-T11).

Two modes (`pdf.extraction_mode`, decision 007):
- **models** (default): pypdfium2 only opens the PDF, reads the page size and renders the preview. Nothing is
  read from the text layer: every page is then read by the models like a scanned page (P1-T16).
- **text_layer** (legacy, decision 004, disabled): pdfplumber also reads the text, images, drawings and tables.
  pdfplumber is imported only in that mode.

PyMuPDF is not used (AGPL, decision 004). All bboxes are in PDF points with the origin at the TOP-LEFT.
`analyze_page` runs in the CPU process pool: it is a module-level function that gets everything as arguments
and opens the PDF by path.
"""

import hashlib
import logging
import re
import time
import unicodedata
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Iterable, Literal

import pypdfium2 as pdfium
from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.vector_figures import VectorCandidate, VectorParams, page_candidates
from assistant.core.runtime import metrics
from assistant.core.runtime.cpu_pool import get_pool

log = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]
ExtractionMode = Literal["models", "text_layer"]
_CID = re.compile(r"^\(cid:\d+\)$")


def extraction_mode() -> ExtractionMode:
    """pdf.extraction_mode from config.yaml (decision 007). Unknown values raise: a typo must not silently
    switch the route."""
    mode = str(get_settings().section("pdf").get("extraction_mode", "models"))
    if mode not in ("models", "text_layer"):
        raise ValueError(f"pdf.extraction_mode must be 'models' or 'text_layer', not {mode!r}")
    return mode  # type: ignore[return-value]


class ImageInfo(BaseModel):
    xref: int                  # PDF object id of the image stream (0 for inline images)
    bbox: BBox                 # placement on the page, clipped to the page (points, top-left origin)
    width_px: int
    height_px: int
    page_ratio: float          # bbox area / page area
    digest: str                # cheap hash of the raw image stream bytes (duplicate / logo detection only)


class PageAnalysis(BaseModel):
    page: int                  # 1-based
    width: float
    height: float
    text_chars: int            # non-whitespace characters of the text layer
    text_words: int
    garbage_ratio: float       # share of U+FFFD, private-use, control and (cid:N) glyphs among text_chars
    images: list[ImageInfo]
    image_coverage: float      # union area of images / page area (cap at 1)
    drawings: int              # lines + rectangles + curves
    tables: int
    table_bboxes: list[BBox] = []   # find_tables() bboxes (points)
    vector_candidates: list[VectorCandidate] = []   # P1-T13 step WHERE (vector_figures.py)
    preview_path: str          # PNG rendered at pdf.render_dpi_preview
    mode: ExtractionMode = "text_layer"   # models: only width, height and the preview are filled
    local_ocr_words_outside_images: int | None = None   # filled by P1-T12
    duration_ms: int = 0
    warnings: list[str] = []


class IgnoredImage(BaseModel):
    page: int
    xref: int
    digest: str
    reason: Literal["logo", "small_px", "small_area"]


class PdfAnalysis(BaseModel):
    pages: list[PageAnalysis]
    significant: dict[int, list[ImageInfo]]   # page → images worth processing
    ignored: list[IgnoredImage]
    duration_ms: int
    mode: ExtractionMode = "text_layer"


# --- helpers --------------------------------------------------------------------------------------------

def _is_garbage(text: str) -> bool:
    if _CID.match(text):
        return True
    for ch in text:
        cp = ord(ch)
        if ch == "�" or 0xE000 <= cp <= 0xF8FF or cp >= 0xF0000 or unicodedata.category(ch) == "Cc":
            return True
    return False


def text_stats(char_texts: Iterable[str]) -> tuple[int, float]:
    """(non-whitespace character count, garbage ratio). One pdfplumber char = one entry, '(cid:N)' included."""
    total = bad = 0
    for t in char_texts:
        if not t or (not _CID.match(t) and not t.strip()):
            continue
        total += 1
        bad += _is_garbage(t)
    return total, (bad / total if total else 0.0)


def union_area(rects: list[BBox]) -> float:
    """Exact area of the union of axis-aligned rectangles (x0, top, x1, bottom), by coordinate compression."""
    rects = [r for r in rects if r[2] > r[0] and r[3] > r[1]]
    xs = sorted({x for r in rects for x in (r[0], r[2])})
    area = 0.0
    for a, b in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rects if r[0] <= a and r[2] >= b)
        covered, end = 0.0, float("-inf")
        for top, bottom in spans:
            if top > end:
                covered += bottom - top
                end = bottom
            elif bottom > end:
                covered += bottom - end
                end = bottom
        area += covered * (b - a)
    return area


def _clip(b: BBox, page: BBox) -> BBox:
    return (max(b[0], page[0]), max(b[1], page[1]), min(b[2], page[2]), min(b[3], page[3]))


def _digest(stream) -> str:
    try:
        raw = stream.get_rawdata() or b""
    except Exception:  # noqa: BLE001 - a broken stream only loses duplicate detection
        raw = b""
    return hashlib.blake2b(raw, digest_size=16).hexdigest() if raw else ""


# --- per page (runs in the process pool) --------------------------------------------------------------

def render_page_only(pdf_path: str, page_no: int, preview_dir: str, *, dpi: int) -> PageAnalysis:
    """models mode (decision 007): open the PDF with pypdfium2, read the page size, render the preview.
    No text, image, drawing or table is read from the PDF itself."""
    t0 = time.perf_counter()
    preview = Path(preview_dir) / f"p{page_no}.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(pdf_path)
    try:
        page = doc[page_no - 1]
        width, height = float(page.get_width()), float(page.get_height())
        page.render(scale=dpi / 72).to_pil().save(preview)
    finally:
        doc.close()
    return PageAnalysis(
        page=page_no, width=width, height=height, text_chars=0, text_words=0, garbage_ratio=0.0, images=[],
        image_coverage=0.0, drawings=0, tables=0, preview_path=str(preview), mode="models",
        duration_ms=int((time.perf_counter() - t0) * 1000),
    )


def analyze_page(pdf_path: str, page_no: int, preview_dir: str, *, dpi: int,
                 vector: VectorParams | None = None) -> PageAnalysis:
    """text_layer mode (legacy, decision 004): pdfplumber reads the page, pypdfium2 renders the preview."""
    t0 = time.perf_counter()
    warnings: list[str] = []
    preview = Path(preview_dir) / f"p{page_no}.png"
    import pdfplumber   # legacy text_layer mode only (decision 007): never loaded in models mode

    with pdfplumber.open(pdf_path, pages=[page_no]) as pdf:
        page = pdf.pages[0]
        width, height = float(page.width), float(page.height)
        page_box: BBox = tuple(float(v) for v in page.bbox)  # type: ignore[assignment]
        area = max((page_box[2] - page_box[0]) * (page_box[3] - page_box[1]), 1e-9)
        text_chars, garbage = text_stats(c["text"] for c in page.chars)
        words = len(page.extract_words())

        images: list[ImageInfo] = []
        for im in page.images:
            box = _clip((float(im["x0"]), float(im["top"]), float(im["x1"]), float(im["bottom"])), page_box)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue                                    # entirely outside the page
            w_px, h_px = (int(v) for v in (im.get("srcsize") or (0, 0)))
            stream = im.get("stream")
            images.append(ImageInfo(
                xref=int(getattr(stream, "objid", None) or 0), bbox=box, width_px=w_px, height_px=h_px,
                page_ratio=(box[2] - box[0]) * (box[3] - box[1]) / area, digest=_digest(stream),
            ))
        drawings = len(page.lines) + len(page.rects) + len(page.curves)
        try:
            table_bboxes: list[BBox] = [tuple(float(v) for v in t.bbox) for t in page.find_tables()]  # type: ignore[misc]
        except Exception as e:  # noqa: BLE001 - table detection is best effort
            table_bboxes = []
            warnings.append(f"page {page_no}: table detection failed ({type(e).__name__})")
        tables = len(table_bboxes)
        candidates = page_candidates(page, table_bboxes, vector) if vector is not None else []
        page.close()

    preview.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(pdf_path)
    try:
        doc[page_no - 1].render(scale=dpi / 72).to_pil().save(preview)
    finally:
        doc.close()

    return PageAnalysis(
        page=page_no, width=width, height=height, text_chars=text_chars, text_words=words,
        garbage_ratio=garbage, images=images,
        image_coverage=min(1.0, union_area([i.bbox for i in images]) / area),
        drawings=drawings, tables=tables, table_bboxes=table_bboxes, vector_candidates=candidates,
        preview_path=str(preview),
        duration_ms=int((time.perf_counter() - t0) * 1000), warnings=warnings,
    )


# --- whole document (main process) --------------------------------------------------------------------

def select_significant(pages: list[PageAnalysis]) -> tuple[dict[int, list[ImageInfo]], list[IgnoredImage]]:
    """Drop logos (same image on ≥ repeated_image_page_ratio of the pages and on ≥ repeated_image_min_pages
    pages), images smaller than min_image_px on a side, and images below min_image_page_ratio of the page."""
    cfg = get_settings().section("pdf")
    ratio, min_pages = float(cfg["repeated_image_page_ratio"]), int(cfg["repeated_image_min_pages"])
    min_px, min_area = int(cfg["min_image_px"]), float(cfg["min_image_page_ratio"])
    on_pages: dict[str, set[int]] = defaultdict(set)
    for p in pages:
        for im in p.images:
            if im.digest:
                on_pages[im.digest].add(p.page)

    significant: dict[int, list[ImageInfo]] = {}
    ignored: list[IgnoredImage] = []
    for p in pages:
        keep = []
        for im in p.images:
            seen = len(on_pages.get(im.digest, ()))
            if im.digest and seen >= min_pages and seen / len(pages) >= ratio:
                reason = "logo"
            elif min(im.width_px, im.height_px) < min_px:
                reason = "small_px"
            elif im.page_ratio < min_area:
                reason = "small_area"
            else:
                keep.append(im)
                continue
            ignored.append(IgnoredImage(page=p.page, xref=im.xref, digest=im.digest, reason=reason))  # type: ignore[arg-type]
        significant[p.page] = keep
    return significant, ignored


def page_count(pdf_path: str | Path) -> int:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def analyze_pdf(pdf_path: str | Path, preview_dir: str | Path, *, parallel: bool = True,
                job_id: str | None = None, mode: ExtractionMode | None = None) -> PdfAnalysis:
    """Analyse every page (one task per page in the CPU pool, or in this process if parallel=False),
    then select the significant images (none in models mode). `mode` defaults to pdf.extraction_mode."""
    t0 = time.perf_counter()
    path, out = str(pdf_path), str(preview_dir)
    n = page_count(path)
    cfg = get_settings().section("pdf")
    dpi = int(cfg["render_dpi_preview"])
    mode = mode or extraction_mode()
    if mode == "models":
        work = partial(render_page_only, dpi=dpi)
    else:
        work = partial(analyze_page, dpi=dpi, vector=VectorParams.from_config(cfg))
    numbers = list(range(1, n + 1))
    if parallel and n > 1:
        pages = list(get_pool().map(work, [path] * n, numbers, [out] * n))
    else:
        pages = [work(path, i, out) for i in numbers]
    significant, ignored = select_significant(pages)
    ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.analyze", duration_ms=ms, job_id=job_id)
    log.info("pdf analysed (%s): %d pages in %d ms (%d images ignored)", mode, n, ms, len(ignored))
    return PdfAnalysis(pages=pages, significant=significant, ignored=ignored, duration_ms=ms, mode=mode)
