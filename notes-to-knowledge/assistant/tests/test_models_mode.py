"""Decision 007: models mode of the PDF route (pdf.extraction_mode: models).

P1-T11 keeps only opening the PDF and rendering the pages (pypdfium2); P1-T13 makes every page SCANNED (the
figures are found later by the local layout); pdfplumber is never loaded.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from assistant.core.config import ROOT
from assistant.core.ingestion.pdf.analyze import analyze_pdf, extraction_mode
from assistant.core.ingestion.pdf.classify import MODELS_REASON, classify_pdf
from assistant.core.ingestion.pdf.scanned import prepare_pages


def _pdf(path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=(595, 842))
    c.setFont("Helvetica", 12)
    c.drawString(60, 780, "La photosynthese transforme l'energie lumineuse.")   # a real text layer...
    c.rect(60, 500, 200, 100)
    c.showPage()
    c.setFont("Helvetica", 12)
    c.drawString(60, 780, "Le cycle de Calvin a lieu dans le stroma.")
    c.save()
    return path


def test_default_mode_is_models():
    assert extraction_mode() == "models"


def test_unknown_mode_raises(tmp_settings):
    tmp_settings.raw["pdf"]["extraction_mode"] = "pdfplumber"
    with pytest.raises(ValueError, match="extraction_mode"):
        extraction_mode()


def test_analyze_only_opens_and_renders(tmp_path):
    pdf = _pdf(tmp_path / "doc.pdf")
    res = analyze_pdf(pdf, tmp_path / "previews", parallel=False)
    assert res.mode == "models" and len(res.pages) == 2
    for p in res.pages:
        assert p.mode == "models" and (p.width, p.height) == pytest.approx((595, 842))
        # ...but nothing is read from it: no text, image, drawing or table
        assert (p.text_chars, p.text_words, p.drawings, p.tables, p.images, p.vector_candidates) == (0, 0, 0, 0, [], [])
        with Image.open(p.preview_path) as img:
            assert img.size == pytest.approx((595 * 100 / 72, 842 * 100 / 72), abs=1)   # render_dpi_preview = 100
    assert res.significant == {1: [], 2: []} and res.ignored == []


def test_every_page_is_scanned(tmp_path):
    pdf = _pdf(tmp_path / "doc.pdf")
    analysis = analyze_pdf(pdf, tmp_path / "previews", parallel=False)
    res = classify_pdf(pdf, analysis, tmp_path / "figures")
    assert [(p.page, p.page_class, p.reason) for p in res.pages] == [(1, "SCANNED", MODELS_REASON),
                                                                       (2, "SCANNED", MODELS_REASON)]
    assert not res.clip_used and all(p.figures == [] and p.candidates == [] for p in res.pages)


def test_prepare_renders_every_page_for_the_models(tmp_path):
    pdf = _pdf(tmp_path / "doc.pdf")
    analysis = analyze_pdf(pdf, tmp_path / "previews", parallel=False)
    prepared = prepare_pages(pdf, analysis, classify_pdf(pdf, analysis), tmp_path / "pages", doc_id="d",
                             parallel=False)
    assert [p.page for p in prepared] == [1, 2]
    for p in prepared:
        assert p.error is None and p.page_class == "SCANNED" and p.ref_lines == [] and p.text_layer_blocks == []
        assert p.size_px == pytest.approx((595 * 200 / 72, 842 * 200 / 72), abs=1)   # render_dpi_ocr = 200


def test_pdfplumber_never_loaded_in_models_mode(tmp_path):
    """Fresh interpreter: import the whole PDF route, analyse, classify and prepare in models mode."""
    pdf = _pdf(tmp_path / "doc.pdf")
    code = (
        "import sys\n"
        "from assistant.core.ingestion.pdf import analyze, classify, images, scanned, text_layer\n"
        "from assistant.app import debug_pdf, debug_classify, debug_scanned, debug_text_layer, debug_pdf_images\n"
        f"a = analyze.analyze_pdf(r'{pdf}', r'{tmp_path / 'prev'}', parallel=False)\n"
        f"c = classify.classify_pdf(r'{pdf}', a)\n"
        f"scanned.prepare_pages(r'{pdf}', a, c, r'{tmp_path / 'pages'}', doc_id='d', parallel=False)\n"
        "assert a.mode == 'models'\n"
        "print('pdfplumber' in sys.modules, 'pdfminer' in sys.modules)\n"
    )
    env_data = str(tmp_path / "data")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                         env={**os.environ, "ASSISTANT_DATA_DIR": env_data})
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False False"
