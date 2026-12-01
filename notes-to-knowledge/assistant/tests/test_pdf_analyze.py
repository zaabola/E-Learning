"""P1-T11: PDF page analysis on PDFs built in the test with reportlab + Pillow (decision 004)."""

import io
from pathlib import Path

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from assistant.core.ingestion.pdf.analyze import analyze_pdf, text_stats, union_area

# Legacy text_layer route (pdfplumber, decision 004), disabled by default since decision 007.
pytestmark = pytest.mark.usefixtures("text_layer_mode")

W, H = 595.0, 842.0
LINE = "La photosynthèse transforme l’énergie lumineuse"


def _png(size: tuple[int, int], color) -> ImageReader:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    buf.seek(0)
    return ImageReader(buf)


def _course_pdf(path: Path) -> Path:
    """p1: text only (+ logo); p2: a big image (+ logo + a 30 px image); p3: text + logo."""
    logo = _png((200, 200), (20, 60, 160))
    c = canvas.Canvas(str(path), pagesize=(W, H))
    # page 1
    c.drawImage(logo, 440, 690, 130, 130)
    c.setFont("Helvetica", 12)
    c.drawString(60, 700, LINE)
    c.drawString(60, 680, "Chapitre deux")
    c.showPage()
    # page 2
    c.drawImage(logo, 440, 690, 130, 130)
    c.drawImage(_png((800, 600), (200, 30, 30)), 100, 200, 300, 400)    # 300 × 400 pt
    c.drawImage(_png((30, 30), (0, 160, 0)), 450, 100, 120, 120)        # big on the page, but 30 px
    c.showPage()
    # page 3
    c.drawImage(logo, 440, 690, 130, 130)
    c.setFont("Helvetica", 12)
    c.drawString(60, 700, "Fin du cours")
    c.showPage()
    c.save()
    return path


@pytest.fixture
def course(tmp_path) -> Path:
    return _course_pdf(tmp_path / "cours.pdf")


def test_text_page(course, tmp_path):
    p1 = analyze_pdf(course, tmp_path / "prev", parallel=False).pages[0]
    expected_chars = len((LINE + "Chapitre deux").replace(" ", ""))
    assert p1.text_chars == expected_chars
    assert p1.text_words == len(LINE.split()) + 2
    assert p1.garbage_ratio == 0.0
    assert (p1.width, p1.height) == (W, H)
    assert p1.drawings == 0 and p1.tables == 0 and p1.warnings == []


def test_significant_image_and_coverage(course, tmp_path):
    res = analyze_pdf(course, tmp_path / "prev", parallel=False)
    p2 = res.pages[1]
    assert len(p2.images) == 3
    big = next(i for i in p2.images if i.width_px == 800)
    assert big.height_px == 600
    assert big.bbox == pytest.approx((100, H - 600, 400, H - 200))      # top-left origin
    assert big.page_ratio == pytest.approx(300 * 400 / (W * H))
    # union of the three placements (they don't overlap)
    expected = (300 * 400 + 130 * 130 + 120 * 120) / (W * H)
    assert p2.image_coverage == pytest.approx(expected)
    assert [i.width_px for i in res.significant[2]] == [800]


def test_logo_and_tiny_image_ignored(course, tmp_path):
    res = analyze_pdf(course, tmp_path / "prev", parallel=False)
    reasons = {(i.page, i.reason) for i in res.ignored}
    assert {(1, "logo"), (2, "logo"), (3, "logo")} <= reasons
    assert (2, "small_px") in reasons
    assert res.significant[1] == [] and res.significant[3] == []
    logos = {i.digest for i in res.ignored if i.reason == "logo"}
    assert len(logos) == 1                                               # same digest on every page


def test_single_page_pdf_has_no_false_logo(tmp_path):
    path = tmp_path / "one.pdf"
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.drawImage(_png((800, 600), "blue"), 100, 200, 300, 400)
    c.showPage()
    c.save()
    res = analyze_pdf(path, tmp_path / "prev", parallel=False)
    assert res.ignored == [] and len(res.significant[1]) == 1


def test_image_outside_page_is_clipped(tmp_path):
    path = tmp_path / "clip.pdf"
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.drawImage(_png((400, 400), "blue"), 495, 742, 200, 200)            # sticks out top-right
    c.showPage()
    c.save()
    img = analyze_pdf(path, tmp_path / "prev", parallel=False).pages[0].images[0]
    assert img.bbox == pytest.approx((495, 0, W, 100))
    assert img.page_ratio == pytest.approx(100 * 100 / (W * H))


def test_previews_exist(course, tmp_path):
    res = analyze_pdf(course, tmp_path / "prev", parallel=False)
    for p in res.pages:
        png = Path(p.preview_path)
        assert png.exists() and png.parent == tmp_path / "prev"
        with Image.open(png) as im:
            # render_dpi_preview = 100; PDFium rounds the pixel size up
            assert abs(im.size[0] - W * 100 / 72) <= 1 and abs(im.size[1] - H * 100 / 72) <= 1


def test_parallel_matches_sequential(course, tmp_path):
    seq = analyze_pdf(course, tmp_path / "seq", parallel=False)
    par = analyze_pdf(course, tmp_path / "par", parallel=True)

    def strip(a):
        return [p.model_dump(exclude={"duration_ms", "preview_path"}) for p in a.pages]

    assert strip(par) == strip(seq)
    assert par.significant == seq.significant and par.ignored == seq.ignored
    assert all(Path(p.preview_path).exists() for p in par.pages)


def test_text_stats_counts_cid_and_skips_spaces():
    chars = ["a", " ", "\n", "b", "(cid:12)", "�", "", "é"]
    total, ratio = text_stats(chars)
    assert total == 6                     # a, b, (cid:12), U+FFFD, U+E000, é
    assert ratio == pytest.approx(3 / 6)


def test_union_area_overlaps():
    assert union_area([(0, 0, 10, 10), (5, 5, 15, 15)]) == pytest.approx(175)
    assert union_area([(0, 0, 10, 10), (0, 0, 10, 10)]) == pytest.approx(100)
    assert union_area([(0, 0, 10, 10), (2, 2, 4, 4)]) == pytest.approx(100)
    assert union_area([]) == 0
