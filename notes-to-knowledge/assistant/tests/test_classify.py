"""P1-T13: page classifier and vector figures (WHERE = code, WHAT = SigLIP 2 for unclear zones only).

Default suite: PDFs built with reportlab, analysed sequentially, fake CLIP. No Internet, no torch.
`local_models`: the real course PDF with the real SigLIP 2 (python -m pytest -m local_models).
"""

import io
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from assistant.core.config import ROOT
from assistant.core.ingestion.pdf import vector_figures as vf
from assistant.core.ingestion.pdf.analyze import (
    ImageInfo, PageAnalysis, PdfAnalysis, analyze_page, analyze_pdf, select_significant,
)
from assistant.core.ingestion.pdf.classify import UNVERIFIED_WARNING, classify, classify_pdf

# Legacy text_layer route (pdfplumber, decision 004), disabled by default since decision 007.
pytestmark = pytest.mark.usefixtures("text_layer_mode")

W, H = 595.0, 842.0
PARA = "La photosynthèse transforme l’énergie lumineuse en énergie chimique « stockée » dans la cellule."
SAMPLES = ROOT / "data" / "samples"


# --- synthetic PDFs ----------------------------------------------------------------------------------

def _png(size, color) -> ImageReader:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    buf.seek(0)
    return ImageReader(buf)


def _text(c: canvas.Canvas, y: float = 780, lines: int = 2) -> None:
    c.setFont("Helvetica", 11)
    for i in range(lines):
        c.drawString(60, y - 16 * i, PARA)


def _table(c: canvas.Canvas, x: float, top: float, rows: int = 3) -> None:
    """A ruled 3-column table whose top edge is at `top` (reportlab y)."""
    xs = [x, x + 150, x + 300, x + 450]
    ys = [top - 22 * i for i in range(rows + 1)]
    c.grid(xs, ys)
    c.setFont("Helvetica", 9)
    for r in range(rows):
        for k in range(3):
            c.drawString(xs[k] + 5, ys[r] - 15, f"Étape {r}.{k}")


def _boxed_text(c: canvas.Canvas, y: float) -> None:
    """An "À retenir" frame: one rectangle full of text, nothing joining it to anything."""
    c.rect(60, y, 460, 64)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(70, y + 46, "À retenir")
    c.setFont("Helvetica", 11)
    c.drawString(70, y + 28, "La chlorophylle absorbe la lumière rouge et bleue ; elle réfléchit le vert.")
    c.drawString(70, y + 10, "Les thylakoïdes portent les photosystèmes I et II, le stroma le cycle de Calvin.")


def _arrowhead(c: canvas.Canvas, x: float, y: float) -> None:
    p = c.beginPath()
    p.moveTo(x, y)
    p.lineTo(x - 5, y + 3)
    p.lineTo(x - 5, y - 3)
    p.close()
    c.drawPath(p, fill=1, stroke=0)


def _diagram(c: canvas.Canvas, y: float) -> None:
    """Three boxes joined by arrows, and a fourth box below (vector diagram)."""
    c.setFont("Helvetica", 9)
    for i, label in enumerate(["Lumière", "Chlorophylle", "Glucose"]):
        x = 70 + 170 * i
        c.rect(x, y + 90, 110, 50)
        c.drawString(x + 10, y + 112, label)
        if i:
            c.line(x - 60, y + 115, x - 2, y + 115)
            _arrowhead(c, x, y + 115)
    c.rect(240, y, 110, 50)
    c.drawString(250, y + 22, "Stroma")
    c.line(295, y + 90, 295, y + 52)


def _chart(c: canvas.Canvas, y: float) -> None:
    """Axes and a curve: not clearly a diagram nor a text box → "unclear"."""
    c.line(80, y, 380, y)
    c.line(80, y, 80, y + 200)
    p = c.beginPath()
    p.moveTo(80, y)
    p.curveTo(150, y + 180, 250, y + 20, 370, y + 190)
    c.drawPath(p, stroke=1, fill=0)


def _build(path: Path, pages: list) -> Path:
    c = canvas.Canvas(str(path), pagesize=(W, H))
    for draw in pages:
        draw(c)
        c.showPage()
    c.save()
    return path


def p_text(c):
    _text(c, lines=6)


def p_mixed_image(c):
    _text(c)
    c.drawImage(_png((200, 150), (200, 30, 30)), 100, 300, 300, 225)


def p_scanned_image(c):
    c.drawImage(_png((310, 438), (240, 240, 230)), 0, 0, W, H)
    _text(c)                          # a text layer too (e.g. a scan with a title): coverage decides


def p_little_text(c):
    c.setFont("Helvetica", 11)
    c.drawString(60, 780, "Page 4")


def p_complex(c):
    _text(c)
    _table(c, 60, 700)
    _table(c, 60, 560)
    _table(c, 60, 420)


def p_table_only(c):
    _text(c)
    _table(c, 60, 700)


def p_boxed(c):
    _text(c)
    _boxed_text(c, 500)


def p_diagram(c):
    _text(c)
    _diagram(c, 450)
    _boxed_text(c, 200)


def p_chart(c):
    _text(c)
    _chart(c, 400)


@pytest.fixture(scope="module")
def course(tmp_path_factory) -> tuple[Path, PdfAnalysis]:
    """Built and analysed once for the module. analyze_page gets its settings as arguments and writes no
    metrics, so nothing here touches the per-test data directory."""
    import yaml

    folder = tmp_path_factory.mktemp("course")
    pdf = _build(folder / "cours.pdf", [p_text, p_mixed_image, p_scanned_image, p_little_text, p_complex,
                                        p_table_only, p_boxed, p_diagram, p_chart])
    cfg = yaml.safe_load((ROOT / "assistant" / "config.yaml").read_text(encoding="utf-8"))["pdf"]
    pages = [analyze_page(str(pdf), n, str(folder / "previews"), dpi=int(cfg["render_dpi_preview"]),
                          vector=vf.VectorParams.from_config(cfg)) for n in range(1, 10)]
    significant, ignored = select_significant(pages)
    return pdf, PdfAnalysis(pages=pages, significant=significant, ignored=ignored, duration_ms=0)


@pytest.fixture
def no_clip(monkeypatch, tmp_settings):
    from assistant.core.ingestion import layout

    tmp_settings.raw["layout"]["enabled"] = False         # these tests check the "switch off" behaviour

    def boom(*a, **k):
        raise AssertionError("SigLIP 2 must not be called")

    monkeypatch.setattr(layout, "classify_regions", boom)
    monkeypatch.setattr(layout, "get_clip", boom)


class FakeRegions:
    """Stands in for layout.classify_regions: answers `kind` for every box and records the calls."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.calls: list[tuple[tuple[int, int], list]] = []

    def __call__(self, img, boxes, *, out_dir=None):
        from assistant.core.ingestion.layout import Zone

        self.calls.append((img.size, list(boxes)))
        return [Zone(kind=self.kind, bbox=b, score=0.9, scores={self.kind: 0.9}, source="given") for b in boxes]


# --- default suite -----------------------------------------------------------------------------------

EXPECTED = {
    1: ("TEXT", "couche texte seule"),
    2: ("MIXED", "1 image significative"),
    3: ("SCANNED", "image couvrant 100 %"),
    4: ("SCANNED", "peu de texte"),
    5: ("COMPLEX", "3 tableaux"),
    6: ("TEXT", "1 tableau"),
    7: ("TEXT", "couche texte seule"),
    8: ("MIXED", "figure vectorielle (1 zone)"),
    9: ("TEXT", "couche texte seule"),
}


def test_one_page_per_class_with_layout_off(course, tmp_path, no_clip):
    pdf, analysis = course
    res = classify_pdf(pdf, analysis, tmp_path / "figures")
    got = {p.page: p for p in res.pages}
    for page, (cls, reason) in EXPECTED.items():
        assert got[page].page_class == cls, (page, got[page].reason)
        assert reason in got[page].reason, (page, got[page].reason)
    assert not res.clip_used

    boxed = got[7].candidates
    assert [c.code_verdict for c in boxed] == ["boxed_text"] and boxed[0].decided_by == "code"
    assert got[7].figures == [] and got[7].warnings == []

    fig = got[8].figures[0]
    assert fig.code_verdict == "figure" and fig.decided_by == "code" and fig.score is None
    assert fig.signals.boxes == 4 and fig.signals.connectors == 3 and fig.signals.small_shapes == 2
    assert fig.crop_path and Image.open(fig.crop_path).size[0] > 400        # rendered at render_dpi_ocr
    assert [c.code_verdict for c in got[8].candidates] == ["figure", "boxed_text"]   # the box stays out
    assert 120 < fig.bbox[1] < 300                                           # top-left origin, points

    chart = got[9]
    assert chart.candidates[0].decision == "unverified" and chart.candidates[0].decided_by is None
    assert chart.warnings == [f"{UNVERIFIED_WARNING} (1 zone)"]


def test_table_cells_are_not_candidates(course):
    _, analysis = course
    table_page = analysis.pages[5]
    assert table_page.tables == 1 and table_page.table_bboxes and table_page.vector_candidates == []


def test_clip_only_on_unclear_zones_when_layout_on(course, tmp_path, tmp_settings, monkeypatch):
    from assistant.core.ingestion import layout

    tmp_settings.raw["layout"]["enabled"] = True
    fake = FakeRegions("figure")
    monkeypatch.setattr(layout, "classify_regions", fake)
    pdf, analysis = course
    res = classify_pdf(pdf, analysis, tmp_path / "figures")
    assert len(fake.calls) == 1                                  # only the chart page (clear cases: code)
    size, boxes = fake.calls[0]
    assert size[0] == round(W * 200 / 72) and len(boxes) == 1    # page rendered at pdf.render_dpi_ocr
    chart = res.pages[8]
    assert chart.page_class == "MIXED" and chart.warnings == [] and res.clip_used
    assert chart.figures[0].decided_by == "clip" and chart.figures[0].score == pytest.approx(0.9)
    assert chart.figures[0].crop_path
    assert res.pages[7].figures[0].decided_by == "code"          # clear figure: no CLIP


def test_clip_says_not_a_figure(course, tmp_settings, monkeypatch):
    from assistant.core.ingestion import layout

    monkeypatch.setattr(layout, "classify_regions", FakeRegions("encadre"))
    pdf, analysis = course
    res = classify_pdf(pdf, analysis, use_clip=True)             # forced (dev UI), layout.enabled is false
    chart = res.pages[8]
    assert chart.page_class == "TEXT" and chart.warnings == []
    assert chart.candidates[0].decision == "not_figure" and chart.candidates[0].clip_kind == "encadre"


def test_report_fields(course, no_clip):
    from assistant.core.models import PageReport

    pdf, analysis = course
    page = classify_pdf(pdf, analysis).pages[7]
    report = PageReport(page=page.page, **page.report_fields())
    assert report.page_class == "MIXED" and report.reason == "figure vectorielle (1 zone)"
    assert report.vector_figures[0]["signals"]["boxes"] == 4
    assert PageReport(page=1).reason is None and PageReport(page=1).vector_figures == []


def _analysis(**kw) -> PageAnalysis:
    base = dict(page=1, width=W, height=H, text_chars=800, text_words=120, garbage_ratio=0.0, images=[],
                image_coverage=0.0, drawings=10, tables=0, preview_path="p1.png")
    base.update(kw)
    return PageAnalysis(**base)


def test_rules_and_reasons():
    img = ImageInfo(xref=1, bbox=(0, 0, 500, 700), width_px=1000, height_px=1400, page_ratio=0.8, digest="d")
    assert classify(_analysis(text_chars=12), []) == ("SCANNED", "peu de texte (12 caractères < 50)")
    cls, reason = classify(_analysis(garbage_ratio=0.35), [])
    assert cls == "SCANNED" and reason.startswith("texte abîmé (35 %")
    assert classify(_analysis(), [img]) == ("SCANNED", "image couvrant 80 % de la page (≥ 70 %)")
    assert classify(_analysis(drawings=150), []) == ("COMPLEX", "150 dessins (≥ 150)")
    assert classify(_analysis(drawings=149), [])[0] == "TEXT"
    small = img.model_copy(update={"page_ratio": 0.2})
    assert classify(_analysis(), [small, small]) == ("MIXED", "2 images significatives")
    assert classify(_analysis(tables=1, images=[small]), []) == ("TEXT", "couche texte seule (1 tableau, 1 image ignorée)")


P = vf.VectorParams(group_gap_pt=16, min_area_ratio=0.03, box_min_pt=15, boxed_text_min_text_ratio=0.15,
                    figure_min_boxes=2, figure_min_connectors=1)
PAGE = (0.0, 0.0, W, H)


def test_grouping_gap_and_area():
    a, b = ("rects", (100, 100, 200, 150)), ("rects", (100, 165, 200, 215))    # 15 pt apart → one zone
    far = ("rects", (100, 400, 200, 450))
    groups = vf.group_drawings([a, far, b], 16)
    assert sorted(len(m) for _, m in groups) == [1, 2]
    rule = ("lines", (62, 45, 533, 45))                                          # header rule: no area
    assert vf.find_candidates([rule], [], [], PAGE, P) == []


def test_frame_lines_are_not_connectors():
    box = (60, 500, 520, 564)
    frame = [("lines", (60, 500, 520, 500)), ("lines", (60, 564, 520, 564)),
             ("lines", (60, 500, 60, 564)), ("lines", (520, 500, 520, 564))]
    chars = [(70 + 6 * i, 510, 76 + 6 * i, 521) for i in range(70)] + \
            [(70 + 6 * i, 530, 76 + 6 * i, 541) for i in range(70)]
    cand = vf.find_candidates([("rects", box)] + frame, [], chars, PAGE, P)[0]
    assert cand.signals.boxes == 1 and cand.signals.connectors == 0
    assert cand.verdict == "boxed_text"
    empty = vf.find_candidates([("rects", box)] + frame, [], [], PAGE, P)[0]
    assert empty.verdict == "unclear"                                            # an empty frame: CLIP decides


def test_cpu_pool_start_metric(monkeypatch):
    from assistant.core.runtime import cpu_pool, metrics

    seen = []
    monkeypatch.setattr(metrics, "record", lambda stage, **kw: seen.append((stage, kw)))
    cpu_pool.shutdown()
    try:
        cpu_pool.get_pool()
        cpu_pool.get_pool()
    finally:
        cpu_pool.shutdown()
    assert [s for s, _ in seen] == ["cpu_pool.start"] and seen[0][1]["duration_ms"] >= 0


def test_analysis_never_imports_torch():
    """SigLIP 2 must not load in the CPU pool: the analysis and classifier modules don't import torch."""
    code = ("import sys; import assistant.core.ingestion.pdf.analyze, assistant.core.ingestion.pdf.classify; "
            "print('torch' in sys.modules, 'open_clip' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert out.stdout.split() == ["False", "False"], out.stderr


# --- real course PDF + SigLIP 2 (python -m pytest -m local_models) -----------------------------------

COURSE_EXPECTED = {n: "TEXT" for n in range(1, 14)} | {4: "MIXED", 7: "MIXED"}


@pytest.fixture(scope="module")
def course_pdf():
    path = SAMPLES / "cours_modeles_du_monde.pdf"
    if not path.exists():
        pytest.skip(f"{path} not found")
    pytest.importorskip("open_clip")
    return path


@pytest.mark.local_models
@pytest.mark.parametrize("use_clip", [False, True])
def test_real_course_pages(course_pdf, tmp_path, use_clip):
    analysis = analyze_pdf(course_pdf, tmp_path / "previews", parallel=False)
    res = classify_pdf(course_pdf, analysis, tmp_path / "figures", use_clip=use_clip)
    got = {p.page: p.page_class for p in res.pages}
    assert got == COURSE_EXPECTED, {p.page: p.reason for p in res.pages}
    for n in (4, 7):
        page = res.pages[n - 1]
        assert page.reason == "figure vectorielle (1 zone)" and Path(page.figures[0].crop_path).exists()
    assert all(not p.warnings for p in res.pages)


@pytest.mark.local_models
def test_real_siglip_agrees_with_code_verdicts(course_pdf, tmp_path):
    """Send every candidate of the course to SigLIP 2: on the question that decides the page class
    (figure or not), the code's clear verdicts must match the model. A framed box may come out "encadre" or
    "texte" (p. 1: texte 0.47); both mean "not a figure"."""
    from assistant.core.config import get_settings
    from assistant.core.ingestion import layout
    from assistant.core.ingestion.pdf.classify import _px, _render_page

    dpi = int(get_settings().section("pdf")["render_dpi_ocr"])
    margin = float(get_settings().section("pdf")["vector_crop_margin_pt"])
    analysis = analyze_pdf(course_pdf, tmp_path / "previews", parallel=False)
    disagree = []
    for a in analysis.pages:
        if not a.vector_candidates:
            continue
        img = _render_page(str(course_pdf), a.page, dpi)
        zones = layout.classify_regions(img, [_px(c.bbox, dpi / 72, margin, a) for c in a.vector_candidates])
        for c, z in zip(a.vector_candidates, zones):
            print(f"p{a.page} code={c.verdict} clip={z.kind} {z.score:.2f}")
            if (z.kind == "figure") != (c.verdict == "figure"):
                disagree.append((a.page, c.verdict, z.kind, round(z.score, 2)))
    assert not disagree


@pytest.mark.local_models
def test_real_second_sample(tmp_path):
    path = SAMPLES / "cours.pdf"
    if not path.exists():
        pytest.skip(f"{path} not found")
    analysis = analyze_pdf(path, tmp_path / "previews", parallel=False)
    got = {p.page: p.page_class for p in classify_pdf(path, analysis).pages}
    assert got == {1: "TEXT", 2: "MIXED", 3: "TEXT", 4: "SCANNED"}
