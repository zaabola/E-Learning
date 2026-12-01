"""Images and vector figures of MIXED pages (P1-T15).

1. **Prepare** (CPU, one task per page in the pool, `prepare_page`):
   - significant images (P1-T11) are extracted at their native resolution with pypdfium2
     (`get_bitmap(render=False)`), matched to pdfplumber's image by bbox and pixel size; the bbox is
     rendered at pdf.render_dpi_ocr instead when that fails or the image is odd (tiny, CMYK...);
   - vector figures (P1-T13) reuse their crop (`crop_path`) and get the EXACT text of their labels from the
     text layer (pdfplumber words inside the zone, rebuilt into lines as in P1-T14). No OCR on them.
2. **Process** (async, one task per image or figure, `process_item`; job tasks in P1-T20):
   - vector figure → describe_figure(crop, page text as context, exact labels) → figure_description;
   - image, layout.enabled false (guide flow) → OCR; enough text → image_text (guarded cleanup when the
     confidence is low); little text, or a chart / diagram → describe_figure → figure_description;
   - image, layout.enabled true → local layout first (P1-T28, decision 003): one OCR for the whole image,
     each "figure" zone is cut out and described with the OCR lines inside it as labels, the other lines
     form the image_text block;
   - SigLIP 2 (only when layout.enabled) compares the image with the start of the description; the score
     goes into Block.debug, and a ⚠ is raised only when layout.clip_verify_threshold is set.
   Every model call goes through the cache and the limiter (providers). A failed call never raises: it
   becomes a warning for the IR.

Blocks keep the bbox of their image or zone (PDF points, top-left origin) so P1-T17 can place them in
reading order. Block ids are provisional (`doc:p<page>:i<item>b<k>`); P1-T17 assigns the final ones.
"""

import asyncio
import logging
import re
import statistics
import time
from functools import partial
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
from PIL import Image
from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.ingestion.cleanup import MODEL_ERRORS, guarded_cleanup
from assistant.core.ingestion.normalize import detect_language, normalize_text
from assistant.core.ingestion.pdf.analyze import BBox, ImageInfo, PdfAnalysis
from assistant.core.ingestion.pdf.classify import PdfClassification
from assistant.core.ingestion.pdf.text_layer import TextParams, Word, render, words_to_lines
from assistant.core.models import Block, Lang
from assistant.core.providers.ocr import OcrLine, OcrResult, ocr_nvidia
from assistant.core.providers.vision import TruncatedOutputError, VisionReply, describe_figure
from assistant.core.runtime import metrics
from assistant.core.runtime.cpu_pool import get_pool

log = logging.getLogger(__name__)

_OK_MODES = {"RGB", "L", "RGBA", "LA", "P", "1"}
_NUMERIC = re.compile(r"^[\s\d.,:;%+\-−×/()°€$]+$")
_MD = re.compile(r"[*_`#>|\[\]]+")


class VisualItem(BaseModel):
    kind: Literal["embedded_image", "vector_figure"]
    page: int
    index: int                                   # position among the page's items
    bbox: BBox                                   # PDF points, top-left origin
    image_path: str
    size_px: tuple[int, int]
    extraction: Literal["native", "render", "crop"]
    labels: str = ""                             # vector figures: exact text-layer labels, one line each
    xref: int = 0
    digest: str = ""
    warnings: list[str] = []


class ItemResult(BaseModel):
    item: VisualItem
    blocks: list[Block] = []
    warnings: list[str] = []
    duration_ms: int = 0


class PdfImagesResult(BaseModel):
    items: list[ItemResult]
    blocks: list[Block]
    warnings: list[str]
    clip_used: bool
    duration_ms: int


def _cfg() -> dict:
    return get_settings().section("pdf_images")


# --- 1. prepare (CPU pool) ----------------------------------------------------------------------------

def _native_image(page, height: float, info: ImageInfo, min_px: int) -> Image.Image | None:
    """The pypdfium2 image object placed at info.bbox with the same pixel size, at native resolution."""
    for obj in page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_IMAGE]):
        left, bottom, right, top = obj.get_bounds()
        box = (left, height - top, right, height - bottom)          # → top-left origin
        if any(abs(a - b) > 1.5 for a, b in zip(box, info.bbox)):
            continue
        if info.width_px and tuple(obj.get_px_size()) != (info.width_px, info.height_px):
            continue
        try:
            img = obj.get_bitmap(render=False).to_pil()
        except Exception as e:  # noqa: BLE001 - JPX, masks, odd filters: fall back to rendering
            log.debug("native extraction failed: %s", type(e).__name__)
            return None
        if img.mode not in _OK_MODES or min(img.size) < min_px:
            return None
        return img
    return None


def _render_bbox(page, bbox: BBox, width: float, height: float, dpi: int) -> Image.Image:
    crop = (max(0.0, bbox[0]), max(0.0, height - bbox[3]), max(0.0, width - bbox[2]), max(0.0, bbox[1]))
    return page.render(scale=dpi / 72, crop=crop).to_pil().convert("RGB")


def zone_labels(page, zone: BBox, params: TextParams) -> str:
    """Exact text-layer labels inside a zone of an open pdfplumber page, one line per text line."""
    words = [Word(text=w["text"], x0=float(w["x0"]), x1=float(w["x1"]), top=float(w["top"]),
                  bottom=float(w["bottom"]), size=float(w["size"]), bold=False)
             for w in page.extract_words(extra_attrs=["size"])
             if zone[0] <= (w["x0"] + w["x1"]) / 2 <= zone[2] and zone[1] <= (w["top"] + w["bottom"]) / 2 <= zone[3]]
    # lines of one element (a box label on two lines) are joined: vertically close and overlapping
    elements: list[list] = []
    for line in words_to_lines(words, params):
        for el in reversed(elements):
            last = el[-1]
            gap = line.top - last.bottom
            if (-0.5 * line.size <= gap <= params.paragraph_gap_ratio * line.size
                    and min(last.x1, line.x1) > max(last.x0, line.x0)):
                el.append(line)
                break
        else:
            elements.append([line])
    return "\n".join(" ".join(render(l.words, bold=False) for l in el) for el in elements)


def prepare_page(pdf_path: str, page_no: int, images: list[ImageInfo], figures: list[tuple[BBox, str | None]],
                 out_dir: str, *, dpi: int, min_px: int, margin: float, params: TextParams) -> list[VisualItem]:
    """Images (native resolution, or rendered) and vector figures (crop + exact labels) of one page.
    Module-level, arguments only: runs in the CPU pool."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    items: list[VisualItem] = []
    doc = pdfium.PdfDocument(pdf_path)
    try:
        page = doc[page_no - 1]
        width, height = page.get_width(), page.get_height()
        for n, info in enumerate(images):
            img = _native_image(page, height, info, min_px)
            how = "native"
            if img is None:
                img, how = _render_bbox(page, info.bbox, width, height, dpi), "render"
            path = folder / f"p{page_no}_img{n + 1}.png"
            img.save(path)
            items.append(VisualItem(kind="embedded_image", page=page_no, index=len(items), bbox=info.bbox,
                                    image_path=str(path), size_px=img.size, extraction=how, xref=info.xref,
                                    digest=info.digest))
        if figures:
            import pdfplumber   # legacy text_layer mode only (decision 007): never loaded in models mode

            with pdfplumber.open(pdf_path, pages=[page_no]) as pdf:
                plumber_page = pdf.pages[0]
                for n, (bbox, crop_path) in enumerate(figures):
                    zone = (bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin)
                    how = "crop"
                    if not crop_path or not Path(crop_path).exists():
                        path = folder / f"p{page_no}_figure{n + 1}.png"
                        _render_bbox(page, zone, width, height, dpi).save(path)
                        crop_path, how = str(path), "render"
                    with Image.open(crop_path) as im:
                        size = im.size
                    items.append(VisualItem(kind="vector_figure", page=page_no, index=len(items), bbox=bbox,
                                            image_path=crop_path, size_px=size, extraction=how,
                                            labels=zone_labels(plumber_page, zone, params)))
                plumber_page.close()
    finally:
        doc.close()
    return items


# --- 2. process (async) -------------------------------------------------------------------------------

def looks_like_chart(lines: list[OcrLine], size: tuple[int, int]) -> bool:
    """Little text for the image size, or mostly short labels / numbers → a chart or diagram."""
    cfg = _cfg()
    chars = sum(len(l.text.strip()) for l in lines)
    mpx = max(size[0] * size[1] / 1e6, 1e-6)
    if chars / mpx < float(cfg["chart_max_chars_per_mpx"]):
        return True
    if len(lines) < int(cfg["chart_min_lines"]):
        return False
    short = sum(1 for l in lines if len(l.text.strip()) <= int(cfg["chart_short_line_chars"])
                or _NUMERIC.match(l.text))
    return short / len(lines) >= float(cfg["chart_short_line_ratio"])


def _caption(text: str) -> str:
    """Start of a description, without Markdown headings and marks, for SigLIP 2 (64 tokens at most).
    Heading lines ("# Description de la figure") carry no content and are dropped."""
    body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    plain = re.sub(r"\s+", " ", _MD.sub(" ", body)).strip()
    return plain[: int(_cfg()["clip_verify_caption_chars"])]


async def _verify(img: Image.Image, text: str, block: Block, warnings: list[str], where: str) -> None:
    """SigLIP 2 similarity image ↔ description into block.debug; ⚠ only when the threshold is set."""
    from assistant.core.ingestion import layout            # torch loads here, on demand

    try:
        score = (await asyncio.to_thread(layout.image_text_similarity, img, [_caption(text)]))[0]
    except Exception as e:  # noqa: BLE001 - the check must never break the extraction
        warnings.append(f"{where} : vérification SigLIP 2 impossible ({type(e).__name__})")
        return
    block.debug["clip_score"] = round(float(score), 4)
    threshold = get_settings().section("layout").get("clip_verify_threshold")
    block.debug["clip_threshold"] = threshold
    if threshold is not None and score < float(threshold):
        block.confidence = round(float(score), 4)
        warnings.append(f"⚠ {where} : description peu cohérente avec l'image "
                        f"(SigLIP 2 {score:.3f} < {float(threshold):.3f})")


def _new_block(item: VisualItem, k: int, type_: str, text: str, *, doc_id: str, lang: Lang, extractor: str,
               bbox: BBox | None = None, confidence: float | None = None, image_path: str | None = None,
               debug: dict | None = None) -> Block:
    text = normalize_text(text)
    language = detect_language(text) if lang in ("unknown", "mixed") else lang
    return Block(id=f"{doc_id}:p{item.page}:i{item.index}b{k}", type=type_, text=text,  # type: ignore[arg-type]
                 page=item.page, bbox=bbox or item.bbox, extractor=extractor, confidence=confidence,
                 image_path=image_path, language=language, debug={"source": item.kind, **(debug or {})})


async def _describe(img: Image.Image, *, context: str, lang: Lang, labels: str, where: str,
                    warnings: list[str], job_id: str | None) -> tuple[VisionReply | None, int]:
    t0 = time.perf_counter()
    try:
        reply = await describe_figure(img, context=context, lang=lang,
                                      labels=labels[: int(_cfg()["labels_max_chars"])] or None, job_id=job_id)
    except TruncatedOutputError as e:
        warnings.append(f"{where} : description tronquée par max_tokens ({len(e.partial)} caractères), non gardée")
        return None, int((time.perf_counter() - t0) * 1000)
    except MODEL_ERRORS as e:
        warnings.append(f"{where} : description impossible ({type(e).__name__}: {str(e)[:120]})")
        return None, int((time.perf_counter() - t0) * 1000)
    return reply, int((time.perf_counter() - t0) * 1000)


async def _ocr(img: Image.Image, where: str, warnings: list[str], job_id: str | None) -> tuple[OcrResult | None, int]:
    t0 = time.perf_counter()
    try:
        res = await ocr_nvidia(img, job_id=job_id)
    except MODEL_ERRORS as e:
        warnings.append(f"{where} : OCR impossible ({type(e).__name__}), passage à la description")
        res = None
    return res, int((time.perf_counter() - t0) * 1000)


async def _image_text_block(item: VisualItem, k: int, ocr: OcrResult, lines: list[OcrLine], ocr_ms: int, *,
                            doc_id: str, lang: Lang, job_id: str | None, bbox: BBox | None = None) -> Block:
    raw = OcrResult(lines=lines).text
    confidence = statistics.fmean(l.confidence for l in lines) if lines else 0.0
    clean = await guarded_cleanup(raw, lang=lang, confidence=confidence, job_id=job_id)
    return _new_block(item, k, "image_text", clean.text, doc_id=doc_id, lang=lang, bbox=bbox,
                      extractor="nemotron-ocr+llm" if clean.applied else "nemotron-ocr",
                      confidence=round(confidence, 4),
                      debug={"model": ocr.model, "cached": ocr.cached, "duration_ms": ocr_ms, "raw_ocr": raw,
                             "cleanup": clean.model_dump(exclude={"text"})})


def _figure_block(item: VisualItem, k: int, reply: VisionReply, ms: int, *, doc_id: str, lang: Lang,
                  image_path: str, labels: str, bbox: BBox | None = None, extra: dict | None = None) -> Block:
    return _new_block(item, k, "figure_description", reply.text, doc_id=doc_id, lang=lang, bbox=bbox,
                      extractor="vlm", image_path=image_path,
                      debug={"model": reply.model, "cached": reply.cached, "duration_ms": ms,
                             "labels": labels, **(extra or {})})


def _px_to_pt(item: VisualItem, box: tuple[float, float, float, float]) -> BBox:
    sx = (item.bbox[2] - item.bbox[0]) / max(item.size_px[0], 1)
    sy = (item.bbox[3] - item.bbox[1]) / max(item.size_px[1], 1)
    return (item.bbox[0] + box[0] * sx, item.bbox[1] + box[1] * sy,
            item.bbox[0] + box[2] * sx, item.bbox[1] + box[3] * sy)


async def process_item(item: VisualItem, *, doc_id: str, context: str, lang: Lang, use_layout: bool | None = None,
                       use_clip: bool | None = None, job_id: str | None = None) -> ItemResult:
    """Blocks of one image or vector figure. `use_layout` / `use_clip` default to layout.enabled."""
    t0 = time.perf_counter()
    enabled = bool(get_settings().section("layout").get("enabled", False))
    use_layout = enabled if use_layout is None else use_layout
    use_clip = enabled if use_clip is None else use_clip
    where = f"p. {item.page}, {'figure vectorielle' if item.kind == 'vector_figure' else 'image'} {item.index + 1}"
    warnings = list(item.warnings)
    blocks: list[Block] = []
    img = Image.open(item.image_path)
    img.load()

    if item.kind == "vector_figure":
        reply, ms = await _describe(img, context=context, lang=lang, labels=item.labels, where=where,
                                    warnings=warnings, job_id=job_id)
        if reply is not None:
            blocks.append(_figure_block(item, 0, reply, ms, doc_id=doc_id, lang=lang, image_path=item.image_path,
                                        labels=item.labels, extra={"extraction": item.extraction}))
            if use_clip:
                await _verify(img, reply.text, blocks[-1], warnings, where)
    elif use_layout:
        blocks = await _with_layout(item, img, doc_id=doc_id, context=context, lang=lang, where=where,
                                    warnings=warnings, use_clip=use_clip, job_id=job_id)
    else:
        blocks = await _guide_flow(item, img, doc_id=doc_id, context=context, lang=lang, where=where,
                                   warnings=warnings, use_clip=use_clip, job_id=job_id)
    ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.image_item", duration_ms=ms, job_id=job_id)
    return ItemResult(item=item, blocks=blocks, warnings=warnings, duration_ms=ms)


async def _guide_flow(item: VisualItem, img: Image.Image, *, doc_id: str, context: str, lang: Lang, where: str,
                      warnings: list[str], use_clip: bool, job_id: str | None) -> list[Block]:
    min_chars = int(get_settings().section("pdf")["ocr_text_min_chars"])
    ocr, ocr_ms = await _ocr(img, where, warnings, job_id)
    blocks: list[Block] = []
    text = ocr.text if ocr else ""
    describe = True
    if ocr and len(text.strip()) >= min_chars:
        blocks.append(await _image_text_block(item, 0, ocr, ocr.lines, ocr_ms, doc_id=doc_id, lang=lang,
                                              job_id=job_id))
        describe = looks_like_chart(ocr.lines, img.size)
        blocks[-1].debug["chart_like"] = describe
    if describe:
        reply, ms = await _describe(img, context=context, lang=lang, labels=text, where=where,
                                    warnings=warnings, job_id=job_id)
        if reply is not None:
            blocks.append(_figure_block(item, len(blocks), reply, ms, doc_id=doc_id, lang=lang,
                                        image_path=item.image_path, labels=text,
                                        extra={"extraction": item.extraction}))
            if use_clip:
                await _verify(img, reply.text, blocks[-1], warnings, where)
    return blocks


async def _with_layout(item: VisualItem, img: Image.Image, *, doc_id: str, context: str, lang: Lang, where: str,
                       warnings: list[str], use_clip: bool, job_id: str | None) -> list[Block]:
    """Local layout first (decision 003): figure zones described with their OCR lines, the rest is OCR text."""
    from assistant.core.ingestion import layout

    crops = Path(item.image_path).with_suffix("")
    t0 = time.perf_counter()
    try:
        lay = await asyncio.to_thread(layout.analyze_layout, img, osd=False, out_dir=crops)
    except Exception as e:  # noqa: BLE001 - Tesseract / CLIP problems fall back to the guide flow
        warnings.append(f"{where} : mise en page locale impossible ({type(e).__name__}), flux d'origine")
        return await _guide_flow(item, img, doc_id=doc_id, context=context, lang=lang, where=where,
                                 warnings=warnings, use_clip=use_clip, job_id=job_id)
    layout_ms = int((time.perf_counter() - t0) * 1000)
    zones = [{"kind": z.kind, "score": round(z.score, 3), "bbox": [round(v) for v in z.bbox]} for z in lay.zones]
    figures = [z for z in lay.zones if z.kind == "figure" and z.crop_path]
    if not figures:
        blocks = await _guide_flow(item, img, doc_id=doc_id, context=context, lang=lang, where=where,
                                   warnings=warnings, use_clip=use_clip, job_id=job_id)
        for b in blocks:
            b.debug.update({"layout_zones": zones, "layout_ms": layout_ms})
        return blocks

    ocr, ocr_ms = await _ocr(img, where, warnings, job_id)
    lines = ocr.lines if ocr else []

    def inside(line: OcrLine, box) -> bool:
        cx, cy = (line.bbox[0] + line.bbox[2]) / 2, (line.bbox[1] + line.bbox[3]) / 2
        return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]

    summary = "; ".join(f"{z['kind']} {z['score']} at {tuple(z['bbox'])}" for z in zones)
    zone_context = f"{context}\n\nLocal layout of the image (zones, pixels): {summary}"
    blocks: list[Block] = []
    outside = [l for l in lines if not any(inside(l, z.bbox) for z in figures)]
    min_chars = int(get_settings().section("pdf")["ocr_text_min_chars"])
    if ocr and len(OcrResult(lines=outside).text.strip()) >= min_chars:
        blocks.append(await _image_text_block(item, 0, ocr, outside, ocr_ms, doc_id=doc_id, lang=lang, job_id=job_id))
    for z in figures:
        labels = OcrResult(lines=[l for l in lines if inside(l, z.bbox)]).text
        crop = Image.open(z.crop_path)
        crop.load()
        reply, ms = await _describe(crop, context=zone_context, lang=lang, labels=labels, where=where,
                                    warnings=warnings, job_id=job_id)
        if reply is None:
            continue
        blocks.append(_figure_block(item, len(blocks), reply, ms, doc_id=doc_id, lang=lang, image_path=z.crop_path,
                                    labels=labels, bbox=_px_to_pt(item, z.bbox),
                                    extra={"zone_score": round(z.score, 3)}))
        if use_clip:
            await _verify(crop, reply.text, blocks[-1], warnings, where)
    for b in blocks:
        b.debug.update({"layout_zones": zones, "layout_ms": layout_ms})
    return blocks


# --- whole document -----------------------------------------------------------------------------------

def page_contexts(text_blocks: list[Block], max_chars: int) -> dict[int, tuple[str, Lang]]:
    """page → (text of the page from the P1-T14 blocks, language of the page)."""
    out: dict[int, tuple[str, Lang]] = {}
    pages = sorted({b.page for b in text_blocks if b.page is not None})
    for n in pages:
        blocks = [b for b in text_blocks if b.page == n and b.type in ("heading", "paragraph", "list")]
        text = "\n".join(b.text for b in blocks)[:max_chars]
        langs = [b.language for b in blocks if b.language in ("fr", "en")]
        lang: Lang = max(set(langs), key=langs.count) if langs else "unknown"
        out[n] = (text, lang)
    return out


def prepare_items(pdf_path: str | Path, analysis: PdfAnalysis, classification: PdfClassification,
                  out_dir: str | Path, *, parallel: bool = True) -> list[VisualItem]:
    """Items of every MIXED page (one pool task per page)."""
    s = get_settings()
    pdf_cfg = s.section("pdf")
    work = partial(prepare_page, dpi=int(pdf_cfg["render_dpi_ocr"]), min_px=int(pdf_cfg["min_image_px"]),
                   margin=float(pdf_cfg.get("vector_crop_margin_pt", 0)), params=TextParams.from_config())
    args = []
    for p in classification.pages:
        if p.page_class != "MIXED":
            continue
        figures = [(f.bbox, f.crop_path) for f in p.figures]
        args.append((str(pdf_path), p.page, analysis.significant.get(p.page, []), figures, str(out_dir)))
    if parallel and len(args) > 1:
        pages = list(get_pool().map(work, *zip(*args)))
    else:
        pages = [work(*a) for a in args]
    return [item for page in pages for item in page]


async def process_mixed_pages(pdf_path: str | Path, analysis: PdfAnalysis, classification: PdfClassification,
                              text_blocks: list[Block], out_dir: str | Path, *, doc_id: str,
                              use_layout: bool | None = None, use_clip: bool | None = None,
                              parallel: bool = True, job_id: str | None = None) -> PdfImagesResult:
    """Prepare (pool) then process every item concurrently (the limiter bounds the API calls)."""
    t0 = time.perf_counter()
    items = await asyncio.to_thread(prepare_items, pdf_path, analysis, classification, out_dir, parallel=parallel)
    contexts = page_contexts(text_blocks, int(_cfg()["context_max_chars"]))
    enabled = bool(get_settings().section("layout").get("enabled", False))
    use_clip = enabled if use_clip is None else use_clip

    async def run(item: VisualItem) -> ItemResult:
        context, lang = contexts.get(item.page, ("", "unknown"))
        try:
            return await process_item(item, doc_id=doc_id, context=context, lang=lang, use_layout=use_layout,
                                      use_clip=use_clip, job_id=job_id)
        except Exception as e:  # noqa: BLE001 - one bad image never stops the document
            log.exception("image item failed (page %d)", item.page)
            return ItemResult(item=item, warnings=[f"p. {item.page}, élément {item.index + 1} : erreur "
                                                    f"inattendue ({type(e).__name__})"])

    results = list(await asyncio.gather(*(run(i) for i in items)))
    ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.images", duration_ms=ms, job_id=job_id)
    return PdfImagesResult(items=results, blocks=[b for r in results for b in r.blocks],
                           warnings=[w for r in results for w in r.warnings], clip_used=bool(use_clip and items),
                           duration_ms=ms)
