"""Page classifier (P1-T13): TEXT / MIXED / SCANNED / COMPLEX for each page, with the reason.

**models mode** (pdf.extraction_mode, decision 007, default): there is no text layer, so every page is SCANNED
and read by the models (P1-T16). The figures are found later, on the page image, by the local layout
(Tesseract zones classified by SigLIP 2, P1-T28) inside the P1-T16 pipeline. Nothing below runs.

**text_layer mode** (legacy, decision 004). Rules, in order (thresholds in config.yaml `pdf:`):
1. SCANNED: too little text, damaged text, or one significant image covering most of the page.
   The missed-text rule (P1-T12) is not applied while P1-T12 is postponed.
2. COMPLEX: many tables or many drawings.
3. MIXED: significant images and/or vector figures.
4. TEXT otherwise.

Vector figures (note of P1-T13): the code finds WHERE (vector_figures.py, inside analyze_page in the CPU
pool) and decides the clear cases; SigLIP 2 says WHAT only for the "unclear" candidates, through
`layout.classify_regions`, **in the calling process** (ingest job or dev UI): the model is loaded once per
process, never in the pool. With layout.enabled: false, an unclear candidate is not accepted and the page
keeps its class with the warning "figure vectorielle possible, non vérifiée".
"""

import logging
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.analyze import BBox, ImageInfo, PageAnalysis, PdfAnalysis
from assistant.core.ingestion.pdf.vector_figures import CodeVerdict, VectorSignals
from assistant.core.runtime import metrics

log = logging.getLogger(__name__)

PageClassName = Literal["TEXT", "MIXED", "SCANNED", "COMPLEX"]
UNVERIFIED_WARNING = "figure vectorielle possible, non vérifiée"
MODELS_REASON = ("mode modèles : page lue par les modèles (Super VL + OCR v2), schémas trouvés par la mise "
                 "en page (Tesseract + SigLIP 2)")


class VectorFigure(BaseModel):
    bbox: BBox                                 # points, top-left origin (no margin)
    area_ratio: float
    signals: VectorSignals
    code_verdict: CodeVerdict
    decision: Literal["figure", "not_figure", "unverified"]
    decided_by: Literal["code", "clip"] | None = None     # None: unverified (layout off)
    clip_kind: str | None = None               # SigLIP 2 class when CLIP decided
    score: float | None = None                 # SigLIP 2 score of clip_kind
    scores: dict[str, float] = {}
    crop_path: str | None = None               # PNG of the zone (figures only), for P1-T15


class PageClass(BaseModel):
    page: int
    page_class: PageClassName
    reason: str                                # French, shown in the dev UI and the page report
    figures: list[VectorFigure] = []           # accepted vector figures (P1-T15 treats them as images)
    candidates: list[VectorFigure] = []        # every candidate zone with its decision
    warnings: list[str] = []

    def report_fields(self) -> dict:
        """Fields for models.PageReport (filled by the ingest job, P1-T20)."""
        return {
            "page_class": self.page_class, "reason": self.reason, "warnings": list(self.warnings),
            "vector_figures": [{"bbox": f.bbox, "score": f.score, "decided_by": f.decided_by,
                                "signals": f.signals.model_dump(), "crop_path": f.crop_path} for f in self.figures],
        }


class PdfClassification(BaseModel):
    pages: list[PageClass]
    clip_used: bool                            # SigLIP 2 ran on at least one candidate
    duration_ms: int


def _pct(x: float) -> str:
    return f"{round(x * 100)} %"


def _plural(n: int, singular: str, plural: str | None = None) -> str:
    return f"{n} {singular if n <= 1 else (plural or singular + 's')}"


def classify(a: PageAnalysis, significant_images: list[ImageInfo],
             figures: list[VectorFigure] | None = None) -> tuple[PageClassName, str]:
    """Class of one page and the reason. `figures` = accepted vector figures of the page."""
    cfg = get_settings().section("pdf")
    figures = figures or []
    min_chars, max_garbage = int(cfg["min_text_chars"]), float(cfg["max_garbage_ratio"])
    if a.text_chars < min_chars:
        return "SCANNED", f"peu de texte ({a.text_chars} caractères < {min_chars})"
    if a.garbage_ratio > max_garbage:
        return "SCANNED", f"texte abîmé ({_pct(a.garbage_ratio)} de glyphes illisibles > {_pct(max_garbage)})"
    coverage = float(cfg["scanned_image_coverage"])
    big = max((i.page_ratio for i in significant_images), default=0.0)
    if big >= coverage:
        return "SCANNED", f"image couvrant {_pct(big)} de la page (≥ {_pct(coverage)})"
    # missed_text (P1-T12) is postponed: PageAnalysis.local_ocr_words_outside_images stays None.
    min_tables, min_drawings = int(cfg["complex_min_tables"]), int(cfg["complex_min_drawings"])
    if a.tables >= min_tables:
        return "COMPLEX", f"{a.tables} tableaux (≥ {min_tables})"
    if a.drawings >= min_drawings:
        return "COMPLEX", f"{a.drawings} dessins (≥ {min_drawings})"
    parts = []
    if significant_images:
        parts.append(_plural(len(significant_images), "image significative", "images significatives"))
    if figures:
        parts.append(f"figure vectorielle ({_plural(len(figures), 'zone')})")
    if parts:
        return "MIXED", " + ".join(parts)
    details = []
    if a.tables:
        details.append(_plural(a.tables, "tableau", "tableaux"))
    if not significant_images and a.images:
        details.append(_plural(len(a.images), "image ignorée", "images ignorées"))
    return "TEXT", "couche texte seule" + (f" ({', '.join(details)})" if details else "")


def _render_page(pdf_path: str, page_no: int, dpi: int):
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_path)
    try:
        return doc[page_no - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        doc.close()


def _px(b: BBox, scale: float, margin: float, page: PageAnalysis) -> BBox:
    x0, y0 = max(0.0, b[0] - margin), max(0.0, b[1] - margin)
    x1, y1 = min(page.width, b[2] + margin), min(page.height, b[3] + margin)
    return (x0 * scale, y0 * scale, x1 * scale, y1 * scale)


def classify_pdf(pdf_path: str | Path, analysis: PdfAnalysis, out_dir: str | Path | None = None, *,
                 use_clip: bool | None = None, job_id: str | None = None) -> PdfClassification:
    """Classify every page of an analysed PDF. Runs in the calling process (not the pool).

    - Clear candidates are decided by the code (figure / framed text box).
    - Unclear candidates: SigLIP 2 (`layout.classify_regions`) when `use_clip` (default: layout.enabled),
      on the page rendered at pdf.render_dpi_ocr; otherwise they stay "unverified" with a page warning.
    - `out_dir`: accepted figures are saved there as `p<page>_figure<n>.png` (VectorFigure.crop_path).
    """
    t0 = time.perf_counter()
    if analysis.mode == "models":
        pages = [PageClass(page=a.page, page_class="SCANNED", reason=MODELS_REASON) for a in analysis.pages]
        ms = int((time.perf_counter() - t0) * 1000)
        metrics.record("pdf.classify", duration_ms=ms, job_id=job_id)
        return PdfClassification(pages=pages, clip_used=False, duration_ms=ms)
    s = get_settings()
    cfg = s.section("pdf")
    if use_clip is None:
        use_clip = bool(s.section("layout").get("enabled", False))
    dpi = int(cfg["render_dpi_ocr"])
    scale, margin = dpi / 72, float(cfg.get("vector_crop_margin_pt", 0))
    folder = Path(out_dir) if out_dir is not None else None
    clip_used = False
    pages: list[PageClass] = []
    for a in analysis.pages:
        warnings: list[str] = []
        cands = [VectorFigure(bbox=c.bbox, area_ratio=c.area_ratio, signals=c.signals, code_verdict=c.verdict,
                              decision="figure" if c.verdict == "figure" else
                              "not_figure" if c.verdict == "boxed_text" else "unverified",
                              decided_by=None if c.verdict == "unclear" else "code")
                 for c in a.vector_candidates]
        unclear = [f for f in cands if f.code_verdict == "unclear"]
        img = None
        if unclear and use_clip:
            from assistant.core.ingestion import layout   # torch / open_clip only load here, on demand

            img = _render_page(str(pdf_path), a.page, dpi)
            zones = layout.classify_regions(img, [_px(f.bbox, scale, margin, a) for f in unclear])
            clip_used = True
            for f, z in zip(unclear, zones):
                f.decided_by, f.clip_kind, f.score, f.scores = "clip", z.kind, z.score, z.scores
                f.decision = "figure" if z.kind == "figure" else "not_figure"
        elif unclear:
            warnings.append(f"{UNVERIFIED_WARNING} ({_plural(len(unclear), 'zone')})")
        figures = [f for f in cands if f.decision == "figure"]
        if figures and folder is not None:
            if img is None:
                img = _render_page(str(pdf_path), a.page, dpi)
            folder.mkdir(parents=True, exist_ok=True)
            for n, f in enumerate(figures, start=1):
                path = folder / f"p{a.page}_figure{n}.png"
                img.crop(tuple(int(round(v)) for v in _px(f.bbox, scale, margin, a))).save(path)
                f.crop_path = str(path)
        page_class, reason = classify(a, analysis.significant.get(a.page, []), figures)
        pages.append(PageClass(page=a.page, page_class=page_class, reason=reason, figures=figures,
                               candidates=cands, warnings=warnings))
    ms = int((time.perf_counter() - t0) * 1000)
    metrics.record("pdf.classify", duration_ms=ms, job_id=job_id)
    log.info("pdf classified: %d pages in %d ms (clip used: %s)", len(pages), ms, clip_used)
    return PdfClassification(pages=pages, clip_used=clip_used, duration_ms=ms)
