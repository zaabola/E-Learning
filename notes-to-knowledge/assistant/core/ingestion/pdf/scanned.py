"""SCANNED and COMPLEX pages (P1-T16, decisions 006 and 007).

In models mode (pdf.extraction_mode, decision 007) EVERY page of a PDF comes here as SCANNED. COMPLEX only exists
in the legacy text_layer mode.

1. **Prepare** (CPU, one pool task per page, `prepare_scanned_page`): render the page at pdf.render_dpi_ocr with
   pypdfium2. COMPLEX pages (legacy) also read their text layer (pdfplumber lines and tables, P1-T14 code): it
   gives the positions and the reference words of the check, and its blocks are kept for comparison.
2. **Read** (async, one task per page, `process_page`; job tasks in P1-T20):
   - SCANNED: the OCR v2 starts at once; with layout.enabled the local layout runs meanwhile (Tesseract +
     SigLIP 2, P1-T28), then **Super VL, the only reader** (Nano Omni is only its fallback, models.vision),
     transcribes the page with the zones in its prompt. Without a document language, the OCR text gives it;
   - COMPLEX (legacy): no OCR v2; SigLIP 2 classifies the P1-T13 figure zones and the significant images;
   - a truncated reply is retried with max_tokens doubled (scanned.max_tokens_cap), then the page is cut in two
     overlapping halves; a partial text is never turned into blocks (only kept in the page debug);
   - markdown_to_blocks(extractor="vlm"); `attach_bboxes` matches OCR / text-layer / Tesseract lines to blocks;
   - figure zones: re-rendered from the PDF at pdf.figure_crop_dpi, described by Super VL (describe-v3: labels
     read on the image, no OCR labels, only the drawn arrows); that block replaces the transcription's
     "> **Figure :**" block; formula zones give their rectangle (P3-T07);
   - `vision_ocr_check` compares the words of the vision with the OCR (or the text layer): dev UI debug only,
     no IR warning (one reader, no comparison ⚠, decision 007).
   Every model call goes through the cache and the limiter (providers). Nothing raises: failures become
   warnings for the IR.

Bboxes are in PDF points, top-left origin. Block ids are `{doc}:p{page}:b{n}` (P1-T17 assigns the final ones).
Block.debug is for the dev UI only: never shown to students, never indexed (P1-T18, P1-T19).
"""

import asyncio
import contextlib
import logging
import re
import statistics
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
from PIL import Image
from pydantic import BaseModel
from rapidfuzz import fuzz

from assistant.core.config import get_settings
from assistant.core.ingestion.cleanup import MODEL_ERRORS, guarded_cleanup
from assistant.core.ingestion.ir_store import block_id
from assistant.core.ingestion.normalize import detect_language, fold, normalize_text
from assistant.core.ingestion.pdf.analyze import BBox, PdfAnalysis
from assistant.core.ingestion.pdf.classify import PdfClassification
from assistant.core.ingestion.pdf.text_layer import TextParams, build_blocks, read_page, render
from assistant.core.ingestion.text import markdown_to_blocks
from assistant.core.models import Block, Lang
from assistant.core.providers.ocr import OcrLine, OcrResult, ocr_nvidia, sort_rows
from assistant.core.ingestion.prompts import DESCRIBE_FIGURE_IMAGE_VERSION
from assistant.core.providers.vision import TruncatedOutputError, describe_figure_image, transcribe_page
from assistant.core.runtime import metrics
from assistant.core.runtime.cpu_pool import get_pool

log = logging.getLogger(__name__)

PageKind = Literal["SCANNED", "COMPLEX"]
READ_CLASSES: tuple[str, ...] = ("SCANNED", "COMPLEX")
_ZONE_NAMES = {"texte": "printed text", "manuscrit": "handwriting", "figure": "figure", "formule": "formula",
               "tableau": "table", "encadre": "framed box"}
_NOT_COMPARED = ("figure_description", "formula", "code")
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")
_INLINE_MATH = re.compile(r"\$[^$\n]+\$")
_WORD = re.compile(r"[^\W_]+")


def _cfg() -> dict:
    return get_settings().section("scanned")


def _short(model: str | None) -> str:
    return (model or "?").split("/")[-1]


# --- data ----------------------------------------------------------------------------------------------

class PreparedPage(BaseModel):
    page: int
    page_class: PageKind
    pdf_path: str | None = None                  # figure zones are re-rendered from it (pdf.figure_crop_dpi)
    image_path: str | None = None
    size_px: tuple[int, int] = (0, 0)
    width_pt: float = 0.0
    height_pt: float = 0.0
    ref_lines: list[OcrLine] = []                # COMPLEX: text-layer lines and tables, in pixels of the image
    text_layer_blocks: list[Block] = []          # COMPLEX: P1-T14 blocks, for comparison only (never indexed)
    region_boxes_px: list[BBox] = []             # COMPLEX: P1-T13 figure zones + significant images (pixels)
    error: str | None = None


class Reading(BaseModel):
    """One vision transcription of a page, with the truncation strategy."""
    role: str
    text: str | None = None                      # complete Markdown; None when it failed or stayed truncated
    model: str | None = None                     # model(s) that answered
    cached: bool = False                         # every call came from the cache
    duration_ms: int = 0
    attempts: list[str] = []                     # "4096 tokens : coupée", "moitié haute 8192 : ok", ...
    split: bool = False
    dedup_lines: int = 0                         # duplicated overlap lines removed when the halves were joined
    truncated: bool = False                      # still truncated after the split: text is None
    partial: str | None = None                   # debug only, never indexed
    error: str | None = None


class OcrInfo(BaseModel):
    lines: list[OcrLine] = []                    # pixels of the page image
    model: str | None = None
    cached: bool = False
    duration_ms: int = 0
    mean_confidence: float | None = None
    error: str | None = None


class CheckResult(BaseModel):
    source: Literal["ocr", "text_layer"]
    done: bool                                   # both sides had enough words: warnings are possible
    reason: str | None = None                    # why it was not done
    vision_words: int = 0                        # distinct compared words of the vision (figures, formulas excluded)
    ref_words: int = 0
    extra_ratio: float | None = None             # vision words absent from the reference
    missing_ratio: float | None = None           # reference words absent from the whole vision text
    extra_examples: list[str] = []
    missing_examples: list[str] = []
    warnings: list[str] = []                     # dev UI debug only, never IR warnings (decision 007)


class ScannedPage(BaseModel):
    page: int
    page_class: PageKind
    image_path: str | None = None
    size_px: tuple[int, int] = (0, 0)
    width_pt: float = 0.0
    height_pt: float = 0.0
    blocks: list[Block] = []
    warnings: list[str] = []
    vision: Reading | None = None
    ocr: OcrInfo | None = None                   # SCANNED only
    ref_source: Literal["ocr", "text_layer"] | None = None
    check: CheckResult | None = None
    lang_hint: Lang = "unknown"                  # language given to the vision (document, else the page OCR)
    layout_zones: list[dict] = []
    layout_ms: int | None = None
    layout_wait_ms: int = 0                      # P1-T20: time waiting for a layout slot (ingest.max_concurrent_layouts)
    layout_timings: dict[str, int] = {}          # Tesseract, CLIP (load + zones)
    text_layer_text: str | None = None           # COMPLEX: P1-T14 reading of the page, for comparison
    fallback: Literal["ocr", "text_layer"] | None = None   # vision failed: blocks come from here
    duration_ms: int = 0


class ScannedResult(BaseModel):
    pages: list[ScannedPage]
    blocks: list[Block]
    warnings: list[str]
    duration_ms: int


# --- 1. prepare (CPU pool) ----------------------------------------------------------------------------

def prepare_scanned_page(pdf_path: str, page_no: int, page_class: PageKind, regions_pt: list[BBox], out_dir: str,
                         *, dpi: int, params: TextParams, doc_id: str) -> PreparedPage:
    """Render one page (and read the text layer of a COMPLEX page). Module-level, arguments only: pool."""
    out = PreparedPage(page=page_no, page_class=page_class, pdf_path=pdf_path)
    try:
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        doc = pdfium.PdfDocument(pdf_path)
        try:
            page = doc[page_no - 1]
            out.width_pt, out.height_pt = float(page.get_width()), float(page.get_height())
            img = page.render(scale=dpi / 72).to_pil().convert("RGB")
        finally:
            doc.close()
        path = folder / f"p{page_no}.png"
        img.save(path)
        out.image_path, out.size_px = str(path), img.size
        s = img.width / out.width_pt
        if page_class == "COMPLEX":
            text = read_page(pdf_path, page_no, [], [], params)
            out.ref_lines = [OcrLine(text=render(l.words, bold=False), confidence=1.0,
                                     bbox=(l.x0 * s, l.top * s, l.x1 * s, l.bottom * s)) for l in text.lines]
            out.ref_lines += [OcrLine(text=t.markdown, confidence=1.0, bbox=tuple(v * s for v in t.bbox))  # type: ignore[arg-type]
                              for t in text.tables]
            out.text_layer_blocks = build_blocks([text], doc_id=doc_id, params=params)[0]
            out.region_boxes_px = [tuple(v * s for v in b) for b in regions_pt]  # type: ignore[misc]
    except Exception as e:  # noqa: BLE001 - one bad page never stops the document
        out.error = f"{type(e).__name__}: {str(e)[:160]}"
    return out


# --- words ---------------------------------------------------------------------------------------------

def words(text: str) -> list[tuple[str, str]]:
    """(folded, original) words: LaTeX commands removed, accents and case folded, O and 0 identical (the OCR
    confuses them). One-letter words are dropped (l', d', a...), digits are kept."""
    text = _LATEX_CMD.sub(" ", text)
    out = []
    for m in _WORD.finditer(text):
        f = fold(m.group()).replace("0", "o")
        if len(f) >= 2 or f.isdigit():
            out.append((f, m.group()))
    return out


def _word_set(texts: list[str]) -> set[str]:
    return {f for t in texts for f, _ in words(t)}


# --- layout zones in the prompt -----------------------------------------------------------------------

def _position(b: BBox, size: tuple[int, int], y0: float = 0.0, height: float | None = None) -> str:
    height = height or size[1]
    cx, cy = (b[0] + b[2]) / 2 / size[0], ((b[1] + b[3]) / 2 - y0) / height
    v = "top" if cy < 1 / 3 else "middle" if cy < 2 / 3 else "bottom"
    h = "left" if cx < 1 / 3 else "centre" if cx < 2 / 3 else "right"
    return f"{v} {h}"


def zones_summary(zones: list, size: tuple[int, int], y0: float = 0.0, y1: float | None = None) -> str:
    """One line per zone whose centre is between y0 and y1 (pixels), with its position in that band."""
    y1 = size[1] if y1 is None else y1
    rows = []
    for z in sorted(zones, key=lambda z: (z.bbox[1], z.bbox[0])):
        cy = (z.bbox[1] + z.bbox[3]) / 2
        if y0 <= cy <= y1:
            rows.append(f"- zone {len(rows) + 1}: {_ZONE_NAMES.get(z.kind, z.kind)}, "
                        f"{_position(z.bbox, size, y0, y1 - y0)}")
    return "\n".join(rows)


# --- 2. reading with the truncation strategy ----------------------------------------------------------

def merge_halves(top: str, bottom: str, *, max_lines: int, min_ratio: float) -> tuple[str, int]:
    """Join the transcriptions of the two halves. The overlap appears twice: the first lines of the bottom
    half that match one of the last lines of the top half are dropped, and a cut last line of the top half is
    dropped when the bottom half has it whole."""
    t_lines = top.rstrip().split("\n")
    b_lines = bottom.strip("\n").split("\n")
    tail = [fold(l).strip() for l in t_lines if l.strip()][-max_lines:]
    dropped = 0
    blank = False                                # a blank line after a dropped one separates two paragraphs
    while b_lines and dropped < max_lines:
        if not b_lines[0].strip():
            b_lines.pop(0)
            blank = True
            continue
        first = fold(b_lines[0]).strip()
        if any(fuzz.ratio(first, t) >= min_ratio for t in tail):
            b_lines.pop(0)
            dropped += 1
            blank = False
        else:
            break
    if blank and dropped:
        b_lines.insert(0, "")
    if t_lines and b_lines and t_lines[-1].strip():
        last, first = fold(t_lines[-1]).strip(), fold(b_lines[0]).strip()
        if len(last) < len(first) and fuzz.partial_ratio(last, first) >= min_ratio:
            t_lines.pop()
            dropped += 1
    return "\n".join(t_lines).rstrip() + "\n" + "\n".join(b_lines), dropped


ZonesFor = Callable[[float, float | None], str | None]


async def read_with_retries(img: Image.Image, *, lang: Lang, zones_for: ZonesFor, role: str = "vision",
                            job_id: str | None = None) -> Reading:
    """transcribe_page; truncated → max_tokens doubled (cap) → two overlapping halves. Never raises."""
    s = get_settings()
    cfg = _cfg()
    base = int(s.model(role).max_tokens or 4096)
    cap = max(base, int(cfg["max_tokens_cap"]))
    r = Reading(role=role)
    t0 = time.perf_counter()
    models: list[str] = []
    cached: list[bool] = []

    async def one(image: Image.Image, max_tokens: int, part: Literal["top", "bottom"] | None, zones: str | None):
        rep = await transcribe_page(image, lang_hint=lang, zones=zones, part=part, max_tokens=max_tokens,
                                    role=role, job_id=job_id)
        models.append(rep.model)
        cached.append(rep.cached)
        return rep.text

    try:
        tokens = base
        try:
            r.text = await one(img, tokens, None, zones_for(0, None))
            r.attempts.append(f"{tokens} tokens : ok")
        except TruncatedOutputError as e:
            r.attempts.append(f"{tokens} tokens : coupée ({len(e.partial)} car.)")
            r.partial = e.partial
            if min(tokens * 2, cap) > tokens:
                tokens = min(tokens * 2, cap)
                try:
                    r.text = await one(img, tokens, None, zones_for(0, None))
                    r.attempts.append(f"{tokens} tokens : ok")
                except TruncatedOutputError as e2:
                    r.attempts.append(f"{tokens} tokens : coupée ({len(e2.partial)} car.)")
                    r.partial = e2.partial
        if r.text is None:
            r.split = True
            w, h = img.size
            overlap = int(h * float(cfg["split_overlap_ratio"]))
            mid = h // 2
            bands = {"top": (0, min(h, mid + overlap)), "bottom": (max(0, mid - overlap), h)}
            texts: dict[str, str] = {}
            partials: list[str] = []
            for part, (y0, y1) in bands.items():
                name = "moitié haute" if part == "top" else "moitié basse"
                try:
                    texts[part] = await one(img.crop((0, y0, w, y1)), tokens, part, zones_for(y0, y1))  # type: ignore[arg-type]
                    r.attempts.append(f"{name} {tokens} tokens : ok")
                except TruncatedOutputError as e:
                    r.attempts.append(f"{name} {tokens} tokens : coupée ({len(e.partial)} car.)")
                    partials.append(e.partial)
            if len(texts) == 2:
                r.text, r.dedup_lines = merge_halves(texts["top"], texts["bottom"],
                                                     max_lines=int(cfg["split_dedup_max_lines"]),
                                                     min_ratio=float(cfg["split_dedup_min_ratio"]))
                r.partial = None
            else:
                r.truncated = True
                r.partial = "\n".join([texts.get("top", "")] + partials).strip()
    except MODEL_ERRORS as e:
        r.text = None
        r.error = f"{type(e).__name__}: {str(e)[:160]}"
    r.model = ", ".join(dict.fromkeys(models)) or None
    r.cached = bool(cached) and all(cached)
    r.duration_ms = int((time.perf_counter() - t0) * 1000)
    return r


async def _run_ocr(img: Image.Image, job_id: str | None) -> OcrInfo:
    t0 = time.perf_counter()
    try:
        res = await ocr_nvidia(img, job_id=job_id)
    except MODEL_ERRORS as e:
        return OcrInfo(error=f"{type(e).__name__}: {str(e)[:160]}", duration_ms=int((time.perf_counter() - t0) * 1000))
    return OcrInfo(lines=res.lines, model=res.model, cached=res.cached,
                   duration_ms=int((time.perf_counter() - t0) * 1000),
                   mean_confidence=round(res.mean_confidence, 4) if res.lines else None)


# --- check and positions -----------------------------------------------------------------------------

def vision_ocr_check(blocks: list[Block], ref_lines: list[OcrLine], page: int,
                     source: Literal["ocr", "text_layer"] = "ocr") -> CheckResult:
    """Words of the vision vs. words of the OCR (or text layer), folded, O = 0.
    - extra: vision words (figures, formulas and code excluded: the OCR cannot read them back) absent from the
      reference → "the vision may have invented text";
    - missing: reference words absent from the whole vision text (figure labels are in the descriptions)
      → "the vision may have forgotten text"."""
    cfg, pdf = _cfg(), get_settings().section("pdf")
    ref_name = "l'OCR" if source == "ocr" else "la couche texte"
    vision = _word_set([_INLINE_MATH.sub(" ", b.text) for b in blocks if b.type not in _NOT_COMPARED])
    whole = _word_set([b.text for b in blocks])
    ref = _word_set([l.text for l in ref_lines])
    res = CheckResult(source=source, done=False, vision_words=len(vision), ref_words=len(ref))
    if vision:
        extra = sorted(vision - ref)
        res.extra_ratio = round(len(extra) / len(vision), 4)
        res.extra_examples = extra[:12]
    if ref:
        missing = sorted(ref - whole)
        res.missing_ratio = round(len(missing) / len(ref), 4)
        res.missing_examples = missing[:12]
    min_words = int(cfg["check_min_words"])
    if len(vision) < min_words or len(ref) < min_words:
        res.reason = f"trop peu de mots pour comparer (vision {len(vision)}, {ref_name} {len(ref)}, minimum {min_words})"
        return res
    res.done = True
    if res.extra_ratio is not None and res.extra_ratio > float(pdf["vision_ocr_extra_ratio"]):
        res.warnings.append(f"p. {page} : la vision a peut-être inventé du texte ({res.extra_ratio:.0%} de ses "
                            f"mots absents de {ref_name} : {', '.join(res.extra_examples[:6])})")
    if res.missing_ratio is not None and res.missing_ratio > float(pdf["vision_ocr_missing_ratio"]):
        res.warnings.append(f"p. {page} : la vision a peut-être oublié du texte ({res.missing_ratio:.0%} des mots "
                            f"de {ref_name} absents : {', '.join(res.missing_examples[:6])})")
    return res


def _union(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _to_pt(b: tuple[float, float, float, float], scale: float) -> BBox:
    return (round(b[0] * scale, 2), round(b[1] * scale, 2), round(b[2] * scale, 2), round(b[3] * scale, 2))


def attach_bboxes(blocks: list[Block], lines: list[OcrLine], scale: float, source: str, *, fuzzy: bool = False) -> int:
    """Best effort: each line (reading order) goes to the first block, from the current one on, that contains
    at least scanned.bbox_line_min_share of its words (else the best block anywhere above that share). With
    `fuzzy` (scanned.bbox_fuzzy; only lines ≥ bbox_fuzzy_min_chars, so a short footer "page 3" is never placed),
    garbled lines (OCR v2 on handwriting: "Coeemee ls saatient") fall back to a character-level fuzzy match: the block
    with the best rapidfuzz partial_ratio, if ≥ bbox_fuzzy_min and ahead of the second by bbox_fuzzy_margin.
    A block's bbox is the union of its lines, in points (`scale` = points per pixel). Returns the blocks placed."""
    cfg = _cfg()
    share = float(cfg["bbox_line_min_share"])
    fuzzy_min, margin = float(cfg["bbox_fuzzy_min"]), float(cfg["bbox_fuzzy_margin"])
    min_chars = int(cfg["bbox_fuzzy_min_chars"])
    max_gap = float(cfg["bbox_max_gap_ratio"])
    vocab = [{f for f, _ in words(b.text)} for b in blocks]
    folded = [fold(b.text) for b in blocks]
    owned: dict[int, list] = {}
    how: dict[int, set[str]] = {}
    cursor = 0
    for row in sort_rows(lines):
        for line in row:
            ws = {f for f, _ in words(line.text)}
            if not ws or not blocks:
                continue
            height = max(line.bbox[3] - line.bbox[1], 1.0)

            def near(i: int) -> bool:
                # a block's lines are contiguous: a line far below / above them (a footer "page 3") is not its own
                if i not in owned:
                    return True
                u = _union(owned[i])
                return max(0.0, line.bbox[1] - u[3], u[1] - line.bbox[3]) <= max_gap * height

            scores = [len(ws & v) / len(ws) if near(i) else 0.0 for i, v in enumerate(vocab)]
            pick = next((i for i in range(cursor, len(blocks)) if scores[i] >= share), None)
            if pick is None:
                best = max(range(len(blocks)), key=lambda i: scores[i])
                pick = best if scores[best] >= share else None
            kind = "words"
            text = fold(line.text).strip()
            if pick is None and fuzzy and len(text) >= min_chars:
                fz = sorted(((fuzz.partial_ratio(text, f) if near(i) else 0.0, i) for i, f in enumerate(folded)),
                            reverse=True)
                second = fz[1][0] if len(fz) > 1 else 0.0
                if fz[0][0] >= fuzzy_min and fz[0][0] - second >= margin:
                    pick, kind = fz[0][1], "fuzzy"
            if pick is None:
                continue
            owned.setdefault(pick, []).append(line.bbox)
            how.setdefault(pick, set()).add(kind)
            cursor = pick
    for i, b in enumerate(blocks):
        if i in owned:
            b.bbox = _to_pt(_union(owned[i]), scale)
            b.debug.update({"bbox_from": source, "bbox_lines": len(owned[i]), "bbox_match": sorted(how[i])})
        elif "bbox_from" not in b.debug:
            b.debug["bbox_from"] = "none"
    return len(owned)


# --- fallbacks and zones ------------------------------------------------------------------------------

async def ocr_blocks(ocr: OcrInfo, *, doc_id: str, page: int, lang: Lang, scale: float,
                     job_id: str | None) -> list[Block]:
    """Printed page whose vision failed: OCR rows grouped into paragraphs (vertical gaps), each cleaned by the
    guarded `fast` pass when its confidence is low (cleanup.py)."""
    rows = sort_rows(ocr.lines)
    if not rows:
        return []
    height = statistics.median(max(l.bbox[3] - l.bbox[1], 1.0) for l in ocr.lines)
    gap = float(_cfg()["ocr_paragraph_gap_ratio"])
    groups: list[list[list[OcrLine]]] = [[rows[0]]]
    for prev, row in zip(rows, rows[1:]):
        top = min(l.bbox[1] for l in row)
        bottom = max(l.bbox[3] for l in prev)
        if top - bottom > gap * height:
            groups.append([row])
        else:
            groups[-1].append(row)
    blocks = []
    for g in groups:
        lines = [l for row in g for l in row]
        raw = "\n".join(" ".join(l.text for l in row) for row in g)
        conf = statistics.fmean(l.confidence for l in lines)
        clean = await guarded_cleanup(raw, lang=lang, confidence=conf, job_id=job_id)
        text = normalize_text(clean.text)
        blocks.append(Block(id="", type="paragraph", text=text, page=page, bbox=_to_pt(_union([l.bbox for l in lines]), scale),
                            extractor="nemotron-ocr+llm" if clean.applied else "nemotron-ocr",
                            confidence=round(conf, 4), language=detect_language(text),
                            debug={"model": ocr.model, "cached": ocr.cached, "bbox_from": "ocr",
                                   "cleanup": clean.model_dump(exclude={"text"})}))
    return blocks


def render_zone(pdf_path: str, page_no: int, bbox_pt: BBox, dpi: int, out_path: Path) -> str:
    """Render one zone of a PDF page (points, top-left origin) at `dpi` with pypdfium2 and save it as PNG."""
    doc = pdfium.PdfDocument(pdf_path)
    try:
        page = doc[page_no - 1]
        w, h = float(page.get_width()), float(page.get_height())
        x0, y0, x1, y1 = max(0.0, bbox_pt[0]), max(0.0, bbox_pt[1]), min(w, bbox_pt[2]), min(h, bbox_pt[3])
        img = page.render(scale=dpi / 72, crop=(x0, h - y1, w - x1, y0)).to_pil().convert("RGB")
    finally:
        doc.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return str(out_path)


async def _figure_crop(z, *, pdf_path: str | None, page: int, scale: float) -> tuple[str, int | None]:
    """The figure zone re-rendered from the PDF at pdf.figure_crop_dpi (decision 007), padded like the layout crop.
    Without a PDF (photo) or when rendering fails, the layout crop (page image resolution). Returns (path, dpi)."""
    dpi = int(get_settings().section("pdf").get("figure_crop_dpi") or 0)
    if not pdf_path or dpi <= 0:
        return z.crop_path, None
    pad = int(get_settings().section("layout").get("crop_padding_px", 0)) * scale
    box = (z.bbox[0] * scale - pad, z.bbox[1] * scale - pad, z.bbox[2] * scale + pad, z.bbox[3] * scale + pad)
    out = Path(z.crop_path).with_name(f"{Path(z.crop_path).stem}_{dpi}dpi.png")
    try:
        return await asyncio.to_thread(render_zone, pdf_path, page, box, dpi, out), dpi
    except Exception as e:  # noqa: BLE001 - keep the layout crop
        log.warning("figure zone rendering failed (page %d): %s", page, type(e).__name__)
        return z.crop_path, None


async def _describe_zone(z, context: str, *, pdf_path: str | None, page: int, scale: float, lang: Lang,
                         where: str, warnings: list[str], job_id: str | None) -> tuple[str | None, dict, str]:
    """describe-v3 on one figure zone (Super VL reads the labels itself, no OCR labels, decision 007).
    Returns (text or None when the description failed, debug, crop path)."""
    path, dpi = await _figure_crop(z, pdf_path=pdf_path, page=page, scale=scale)
    crop = Image.open(path)
    crop.load()
    debug: dict = {"crop_dpi": dpi, "prompt": DESCRIBE_FIGURE_IMAGE_VERSION}
    t0 = time.perf_counter()
    try:
        rep = await describe_figure_image(crop, context=context, lang=lang, job_id=job_id)
    except TruncatedOutputError as e:
        warnings.append(f"{where} : description d'une figure tronquée ({len(e.partial)} caractères), non gardée")
        return None, debug, path
    except MODEL_ERRORS as e:
        warnings.append(f"{where} : description d'une figure impossible ({type(e).__name__})")
        return None, debug, path
    debug.update({"model": rep.model, "cached": rep.cached, "duration_ms": int((time.perf_counter() - t0) * 1000)})
    return normalize_text(rep.text), debug, path


async def attach_zones(blocks: list[Block], lay, img: Image.Image, scale: float, *, page: int, doc_id: str,
                       lang: Lang, pdf_path: str | None, use_clip: bool, warnings: list[str],
                       job_id: str | None) -> list[Block]:
    """Figure zones (decision 007): for each one, in reading order, the zone is re-rendered from the PDF at
    pdf.figure_crop_dpi and Super VL describes it (describe-v3, labels read on the image, only the drawn arrows);
    that block REPLACES the transcription's n-th "> **Figure :**" block (whose text stays in Block.debug), or is
    inserted when the transcription has no block for it. If the description fails, the transcription's block is
    kept with the zone's crop and rectangle. Formula zones → formula blocks when the counts match (P3-T07)."""
    from assistant.core.ingestion.pdf.images import _verify            # shared SigLIP 2 check (P1-T15)

    where = f"p. {page}"
    figures = sorted([z for z in lay.zones if z.kind == "figure" and z.crop_path], key=lambda z: (z.bbox[1], z.bbox[0]))
    fig_blocks = [b for b in blocks if b.type == "figure_description"]
    max_ctx = int(get_settings().section("pdf_images")["context_max_chars"])
    context = "\n".join(b.text for b in blocks if b.type in ("heading", "paragraph", "list"))[:max_ctx]
    described = await asyncio.gather(*(_describe_zone(z, context, pdf_path=pdf_path, page=page, scale=scale,
                                                      lang=lang, where=where, warnings=warnings, job_id=job_id)
                                       for z in figures))
    for k, (z, (text, debug, path)) in enumerate(zip(figures, described)):
        old = fig_blocks[k] if k < len(fig_blocks) else None
        box = _to_pt(z.bbox, scale)
        zone_debug = {"bbox_from": "layout", "zone_score": round(z.score, 3)}
        if text is None:
            if old is not None:                  # keep Super VL's inline description, placed on the zone
                old.bbox, old.image_path = box, path
                old.debug.update(zone_debug)
            continue
        nb = Block(id="", type="figure_description", text=text, page=page, bbox=box, extractor="vlm",
                   image_path=path, language=detect_language(text), debug={**zone_debug, **debug})
        if old is not None:
            nb.debug["replaces"] = old.text
            blocks[blocks.index(old)] = nb
        else:
            nb.debug["added"] = "zone figure sans bloc dans la transcription"
            pos = sum(1 for b in blocks if b.bbox is not None and b.bbox[1] <= box[1])
            blocks.insert(pos, nb)
    if use_clip:
        for b in blocks:
            if b.type == "figure_description" and b.image_path:
                crop = Image.open(b.image_path)
                crop.load()
                await _verify(crop, b.text, b, warnings, where)
    formulas = sorted([z for z in lay.zones if z.kind == "formule" and z.crop_path], key=lambda z: (z.bbox[1], z.bbox[0]))
    f_blocks = [b for b in blocks if b.type == "formula"]
    if formulas and len(formulas) == len(f_blocks):
        for b, z in zip(f_blocks, formulas):
            b.bbox, b.image_path = _to_pt(z.bbox, scale), z.crop_path
            b.debug["bbox_from"] = "layout"
    return blocks


# --- one page -----------------------------------------------------------------------------------------

async def process_page(prep: PreparedPage, *, doc_id: str, lang: Lang, use_layout: bool, use_clip: bool,
                       job_id: str | None = None, layout_slot: asyncio.Semaphore | None = None) -> ScannedPage:
    """`layout_slot` (P1-T20): bounds the local layouts (Tesseract + SigLIP 2) running at the same time in the
    process (ingest.max_concurrent_layouts); the time spent waiting for it is ScannedPage.layout_wait_ms."""
    t0 = time.perf_counter()
    n = prep.page
    out = ScannedPage(page=n, page_class=prep.page_class, image_path=prep.image_path, size_px=prep.size_px,
                      width_pt=prep.width_pt, height_pt=prep.height_pt)
    if prep.error or not prep.image_path:
        out.warnings.append(f"p. {n} : rendu de la page impossible ({prep.error})")
        return out
    img = Image.open(prep.image_path)
    img.load()
    scale = prep.width_pt / img.width
    scanned = prep.page_class == "SCANNED"
    if not scanned:
        out.text_layer_text = "\n\n".join(b.text for b in prep.text_layer_blocks)

    # OCR v2 (SCANNED) starts now: it runs during the local layout and the vision.
    ocr_task = asyncio.create_task(_run_ocr(img, job_id)) if scanned else None

    lay = None
    if use_layout:
        from assistant.core.ingestion import layout

        tl = time.perf_counter()
        crops = Path(prep.image_path).with_suffix("")
        async with layout_slot or contextlib.nullcontext():
            out.layout_wait_ms = int((time.perf_counter() - tl) * 1000)
            tl = time.perf_counter()
            try:
                if scanned:
                    lay = await asyncio.to_thread(layout.analyze_layout, img, osd=False, out_dir=crops)
                elif prep.region_boxes_px:
                    zones = await asyncio.to_thread(layout.classify_regions, img, prep.region_boxes_px, out_dir=crops)
                    lay = layout.Layout(size=img.size, zones=zones, timings_ms={})
            except Exception as e:  # noqa: BLE001 - Tesseract / SigLIP 2 problems: read without the layout
                out.warnings.append(f"p. {n} : mise en page locale impossible ({type(e).__name__}), lecture sans zones")
            out.layout_ms = int((time.perf_counter() - tl) * 1000)
        if lay is not None:
            out.layout_zones = [{"kind": z.kind, "score": round(z.score, 3), "bbox": [round(v) for v in z.bbox],
                                 "crop_path": z.crop_path} for z in lay.zones]
            out.layout_timings = dict(lay.timings_ms)

    def zones_for(y0: float, y1: float | None) -> str | None:
        return zones_summary(lay.zones, img.size, y0, y1) if lay is not None and lay.zones else None

    if ocr_task is not None and lang == "unknown":
        # models mode: no text layer gives the document language, the OCR text of the page does (decision 007)
        out.ocr = await ocr_task
        if out.ocr.lines:
            lang = detect_language(OcrResult(lines=out.ocr.lines).text)
    out.lang_hint = lang
    out.vision = await read_with_retries(img, lang=lang, zones_for=zones_for, job_id=job_id)
    if ocr_task is not None and out.ocr is None:
        out.ocr = await ocr_task
    vision = out.vision

    if scanned:
        ref = out.ocr.lines if out.ocr and out.ocr.error is None else None
        out.ref_source = "ocr"
    else:
        ref, out.ref_source = prep.ref_lines, "text_layer"

    blocks: list[Block] = []
    if vision.text is not None:
        blocks = markdown_to_blocks(vision.text, doc_id=doc_id, extractor="vlm", page=n)
        for b in blocks:
            b.debug.update({"model": vision.model, "cached": vision.cached, "duration_ms": vision.duration_ms,
                            "source": prep.page_class.lower()})
    if blocks and ref is not None:
        out.check = vision_ocr_check(blocks, ref, n, out.ref_source)
    cfg = _cfg()

    if vision.text is None:
        why = vision.error or "réponse coupée même en deux moitiés"
        conf = out.ocr.mean_confidence if out.ocr else None
        min_conf = float(cfg["ocr_fallback_min_conf"])
        if scanned and out.ocr and out.ocr.lines and conf is not None and conf >= min_conf:
            blocks = await ocr_blocks(out.ocr, doc_id=doc_id, page=n, lang=lang, scale=scale, job_id=job_id)
            out.fallback = "ocr"
            out.warnings.append(f"p. {n} : vision en échec ({why}) : texte de l'OCR, non vérifié")
        elif scanned and out.ocr and out.ocr.lines:
            out.warnings.append(f"⚠ p. {n} : page non lue ({why}). Le texte de l'OCR n'est pas pris (confiance "
                                f"{conf:.2f} < {min_conf:.2f}, page peut-être manuscrite) : à relancer")
        elif not scanned and prep.text_layer_blocks:
            blocks = [b.model_copy(deep=True) for b in prep.text_layer_blocks]
            out.fallback = "text_layer"
            out.warnings.append(f"p. {n} : vision en échec ({why}) : texte de la couche PDF (tableaux et schémas "
                                "peut-être mal lus)")
        else:
            out.warnings.append(f"p. {n} : page non lue (vision : {why} ; OCR : "
                                f"{out.ocr.error if out.ocr and out.ocr.error else 'aucun texte'})")
    else:
        if scanned and ref is None:
            out.warnings.append(f"p. {n} : OCR en échec ({out.ocr.error if out.ocr else '?'}) : blocs sans position")
        # out.check stays in the dev UI debug: no IR warning (one reader, no comparison ⚠, decision 007)
        lines = list(ref or [])
        if lay is not None:
            lines += [l for z in lay.zones for l in z.lines]
        attach_bboxes(blocks, lines, scale, "ocr" if scanned else "text_layer", fuzzy=bool(cfg.get("bbox_fuzzy", True)))
        if lay is not None:
            blocks = await attach_zones(blocks, lay, img, scale, page=n, doc_id=doc_id, lang=lang, pdf_path=prep.pdf_path,
                                        use_clip=use_clip, warnings=out.warnings, job_id=job_id)

    for k, b in enumerate(blocks):
        b.id = block_id(doc_id, n, k)
    out.blocks = blocks
    out.duration_ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.scanned_page", duration_ms=out.duration_ms, job_id=job_id)
    return out


# --- whole document -----------------------------------------------------------------------------------

def _doc_lang(text_blocks: list[Block]) -> Lang:
    langs = [b.language for b in text_blocks if b.language in ("fr", "en")]
    return max(set(langs), key=langs.count) if langs else "unknown"  # type: ignore[return-value]


def prepare_pages(pdf_path: str | Path, analysis: PdfAnalysis, classification: PdfClassification, out_dir: str | Path,
                  *, doc_id: str, parallel: bool = True) -> list[PreparedPage]:
    work = partial(prepare_scanned_page, dpi=int(get_settings().section("pdf")["render_dpi_ocr"]),
                   params=TextParams.from_config(), doc_id=doc_id)
    args = []
    for p in classification.pages:
        if p.page_class not in READ_CLASSES:
            continue
        regions = [f.bbox for f in p.figures] + [i.bbox for i in analysis.significant.get(p.page, [])]
        args.append((str(pdf_path), p.page, p.page_class, regions, str(out_dir)))
    if parallel and len(args) > 1:
        return list(get_pool().map(work, *zip(*args)))
    return [work(*a) for a in args]


async def process_scanned_pages(pdf_path: str | Path, analysis: PdfAnalysis, classification: PdfClassification,
                                text_blocks: list[Block], out_dir: str | Path, *, doc_id: str,
                                use_layout: bool | None = None, use_clip: bool | None = None,
                                parallel: bool = True, job_id: str | None = None) -> ScannedResult:
    """Prepare (pool) then read every SCANNED / COMPLEX page concurrently (the limiter bounds the API calls).
    `text_blocks` (P1-T14) only give the document language. `use_layout` / `use_clip` default to layout.enabled."""
    t0 = time.perf_counter()
    enabled = bool(get_settings().section("layout").get("enabled", False))
    use_layout = enabled if use_layout is None else use_layout
    use_clip = enabled if use_clip is None else use_clip
    prepared = await asyncio.to_thread(prepare_pages, pdf_path, analysis, classification, out_dir,
                                       doc_id=doc_id, parallel=parallel)
    lang = _doc_lang(text_blocks)

    async def run(prep: PreparedPage) -> ScannedPage:
        try:
            return await process_page(prep, doc_id=doc_id, lang=lang, use_layout=use_layout, use_clip=use_clip,
                                      job_id=job_id)
        except Exception as e:  # noqa: BLE001 - one bad page never stops the document
            log.exception("scanned page failed (page %d)", prep.page)
            return ScannedPage(page=prep.page, page_class=prep.page_class, image_path=prep.image_path,
                               warnings=[f"p. {prep.page} : erreur inattendue ({type(e).__name__})"])

    pages = list(await asyncio.gather(*(run(p) for p in prepared)))
    ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.scanned", duration_ms=ms, job_id=job_id)
    return ScannedResult(pages=pages, blocks=[b for p in pages for b in p.blocks],
                         warnings=[w for p in pages for w in p.warnings], duration_ms=ms)
