"""P1-T15: images and vector figures of MIXED pages.

Default suite: fake OCR (HTTP), fake VLM / LLM (OpenAI client) and fake SigLIP 2, so every call still goes
through the real cache and limiter. The fakes answer by the colour of the image they receive, so the
concurrent tasks can run in any order. Live test: python -m pytest -m live -k images.
"""

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from assistant.core.config import ROOT
from assistant.core.ingestion import cleanup, layout
from assistant.core.ingestion.pdf import images as pdf_images
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.ingestion.pdf.images import looks_like_chart, process_mixed_pages
from assistant.core.ingestion.pdf.text_layer import extract_text_layer
from assistant.core.providers import llm, ocr
from assistant.core.providers.ocr import OcrLine

# Legacy text_layer route (pdfplumber, decision 004), disabled by default since decision 007.
pytestmark = pytest.mark.usefixtures("text_layer_mode")

W, H = 595.0, 842.0
RED, BLUE, GREEN, GREY = (220, 30, 30), (30, 30, 220), (30, 180, 30), (128, 128, 128)
VISION = "nvidia/nemotron-3.5-super-vl-120b-a12b"
COURSE = ROOT / "data" / "samples" / "cours_modeles_du_monde.pdf"


def _det(text: str, conf: float, y: float) -> dict:
    return {"text_prediction": {"text": text, "confidence": conf},
            "bounding_box": {"points": [{"x": 0.05, "y": y}, {"x": 0.95, "y": y},
                                        {"x": 0.95, "y": y + 0.08}, {"x": 0.05, "y": y + 0.08}]}}


TEXT_LINES = ["La phase lumineuse a lieu dans les thylakoïdes.", "Le cycle de Calvin a lieu dans le stroma.",
              "Le code secret est ZEBRA-42."]
OCR_BY_COLOUR = {

    RED: [_det(t, 0.95, 0.1 + 0.2 * i) for i, t in enumerate(TEXT_LINES)],                 # a text slide
    BLUE: [],                                                                              # a photo
    GREEN: [_det(t, 0.9, 0.1 + 0.15 * i) for i, t in enumerate(["0", "10", "20", "30", "Jan", "Fév"])],  # a chart
    GREY: [_det("La chlorophyle absorbe la lumiere.", 0.6, 0.2)],                          # low confidence
}


def _colour(img: Image.Image) -> tuple[int, int, int]:
    return img.convert("RGB").getpixel((img.width // 2, img.height // 2))


def _closest(c) -> tuple[int, int, int]:
    return min(OCR_BY_COLOUR, key=lambda k: sum(abs(a - b) for a, b in zip(k, c)))


def _decode(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


class FakeOcrHttp:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []
        self.fail: int | None = None             # HTTP status to return instead of an answer

    async def post(self, url, json):
        colour = _closest(_colour(_decode(json["input"][0]["url"])))
        self.calls.append(colour)
        req = httpx.Request("POST", url)
        if self.fail:
            return httpx.Response(self.fail, json={"detail": "boom"}, request=req)
        return httpx.Response(200, json={"data": [{"index": 0, "text_detections": OCR_BY_COLOUR[colour]}]},
                              request=req)


class FakeOpenAI:
    """Vision calls (list content with an image) and text calls (`fast` cleanup)."""

    def __init__(self) -> None:
        self.vision_prompts: list[str] = []
        self.text_prompts: list[str] = []
        self.fail_vision: Exception | None = None
        self.cleanup_reply = "La chlorophylle absorbe la lumière."

    async def create(self, **kw):
        content = kw["messages"][-1]["content"] if isinstance(kw["messages"][0]["content"], str) else \
            kw["messages"][0]["content"]
        if isinstance(content, list):
            prompt = content[0]["text"]
            self.vision_prompts.append(prompt)
            if self.fail_vision:
                raise self.fail_vision
            text = "Schéma : « Lumière » → « Chlorophylle » → « Glucose »." if "Lumière" in prompt else \
                "Une photo de feuille verte."
        else:
            self.text_prompts.append(content)
            text = self.cleanup_reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


@pytest.fixture
def fakes(monkeypatch, tmp_settings):
    tmp_settings.raw["layout"]["enabled"] = False         # guide flow by default; tests opt in explicitly
    http, client = FakeOcrHttp(), FakeOpenAI()
    monkeypatch.setattr(ocr, "http_client", lambda: http)
    monkeypatch.setattr(llm, "openai_client",
                        lambda: SimpleNamespace(chat=SimpleNamespace(completions=client)))

    def no_clip(*a, **k):
        raise AssertionError("SigLIP 2 must not run with layout.enabled false")

    monkeypatch.setattr(layout, "image_text_similarity", no_clip)
    monkeypatch.setattr(layout, "classify_regions", no_clip)
    monkeypatch.setattr(layout, "analyze_layout", no_clip)
    return SimpleNamespace(http=http, llm=client)


def _png(colour, size=(400, 300)) -> ImageReader:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "PNG")
    buf.seek(0)
    return ImageReader(buf)


def _text(c, y=780):
    c.setFont("Helvetica", 11)
    for i in range(3):
        c.drawString(60, y - 16 * i, "La photosynthèse transforme l’énergie lumineuse en énergie chimique.")


def _figure(c):
    c.setFont("Helvetica", 9)
    for i, label in enumerate(["Lumière", "Chlorophylle", "Glucose"]):
        x = 70 + 170 * i
        c.rect(x, 600, 110, 50)
        c.drawString(x + 10, 622, label)
        if i:
            c.line(x - 60, 625, x - 2, 625)
    c.rect(240, 510, 110, 50)
    c.drawString(250, 532, "Stroma")
    c.line(295, 600, 295, 562)


def _page_images(*colours):
    def draw(c):
        _text(c)
        for i, colour in enumerate(colours):
            c.drawImage(_png(colour), 60 + 250 * (i % 2), 450 - 220 * (i // 2), 200, 150)
    return draw


def _page_figure(c):
    _text(c)
    _figure(c)


def _build(tmp_path: Path, pages) -> Path:
    path = tmp_path / "cours.pdf"
    c = canvas.Canvas(str(path), pagesize=(W, H))
    for draw in pages:
        draw(c)
        c.showPage()
    c.save()
    return path


async def _run(tmp_path, pdf: Path, **kw):
    analysis = analyze_pdf(pdf, tmp_path / "previews", parallel=False)
    classification = classify_pdf(pdf, analysis, tmp_path / "figures")
    text = extract_text_layer(pdf, analysis, classification, doc_id="doc", parallel=False)
    return await process_mixed_pages(pdf, analysis, classification, text.blocks, tmp_path / "items", doc_id="doc",
                                     parallel=False, **kw)


# --- default suite -----------------------------------------------------------------------------------

async def test_vector_figure_uses_crop_and_exact_labels(tmp_path, fakes):
    res = await _run(tmp_path, _build(tmp_path, [_page_figure]))
    assert fakes.http.calls == []                                    # no OCR on vector figures
    [block] = res.blocks
    assert block.type == "figure_description" and block.extractor == "vlm" and block.page == 1
    assert block.image_path and Path(block.image_path).exists() and "figures" in block.image_path   # P1-T13 crop
    assert block.text.startswith("Schéma : « Lumière » → « Chlorophylle »")
    assert 120 < block.bbox[1] < 200 and block.bbox[0] == pytest.approx(70, abs=1)
    prompt = fakes.llm.vision_prompts[0]
    assert "Labels written in the figure" in prompt
    for label in ("Lumière", "Chlorophylle", "Glucose", "Stroma"):
        assert label in prompt
    assert "A → B" in prompt and "La photosynthèse transforme" in prompt     # arrows rule + page context
    assert block.debug["source"] == "vector_figure" and block.debug["model"] == VISION
    assert block.debug["cached"] is False and "clip_score" not in block.debug
    assert res.items[0].item.labels.splitlines() == ["Lumière", "Chlorophylle", "Glucose", "Stroma"]


async def test_images_text_photo_and_chart(tmp_path, fakes):
    res = await _run(tmp_path, _build(tmp_path, [_page_images(RED, BLUE, GREEN)]))
    by_item = {r.item.index: r for r in res.items}
    assert all(r.item.extraction == "native" and r.item.size_px == (400, 300) for r in res.items)

    slide = by_item[0].blocks
    assert [b.type for b in slide] == ["image_text"]                            # text only, no description
    assert slide[0].text == "\n".join(TEXT_LINES).replace("’", "'")
    assert slide[0].extractor == "nemotron-ocr" and slide[0].confidence == pytest.approx(0.95)
    assert slide[0].debug["raw_ocr"].startswith("La phase lumineuse") and slide[0].debug["cleanup"]["attempted"] is False

    photo = by_item[1].blocks
    assert [b.type for b in photo] == ["figure_description"] and photo[0].text == "Une photo de feuille verte."
    assert photo[0].image_path and Path(photo[0].image_path).exists()

    chart = by_item[2].blocks
    assert [b.type for b in chart] == ["image_text", "figure_description"]   # labels kept + chart described
    assert chart[0].debug["chart_like"] is True
    chart_prompt = next(p for p in fakes.llm.vision_prompts if "Jan" in p)
    assert "Labels written in the figure" in chart_prompt                    # OCR lines given as labels
    assert res.warnings == []


async def test_second_run_comes_from_the_cache(tmp_path, fakes):
    pdf = _build(tmp_path, [_page_figure, _page_images(RED, BLUE)])
    first = await _run(tmp_path, pdf)
    calls = (len(fakes.http.calls), len(fakes.llm.vision_prompts))
    second = await _run(tmp_path, pdf)
    assert (len(fakes.http.calls), len(fakes.llm.vision_prompts)) == calls   # no new request
    assert [b.text for b in second.blocks] == [b.text for b in first.blocks]
    assert all(b.debug["cached"] for b in second.blocks)
    assert not any(b.debug["cached"] for b in first.blocks)


async def test_model_errors_become_warnings(tmp_path, fakes):
    req = httpx.Request("POST", "https://x/v1/chat/completions")
    fakes.llm.fail_vision = openai.BadRequestError("HTTP 400", response=httpx.Response(400, request=req), body=None)
    fakes.http.fail = 422                                                    # non-retryable OCR error
    res = await _run(tmp_path, _build(tmp_path, [_page_figure, _page_images(RED)]))
    assert res.blocks == []
    assert any("figure vectorielle 1 : description impossible (BadRequestError" in w for w in res.warnings)
    assert any("OCR impossible (HTTPStatusError), passage à la description" in w for w in res.warnings)
    assert any("image 1 : description impossible" in w for w in res.warnings)


async def test_low_confidence_ocr_is_cleaned_with_guard(tmp_path, fakes):
    res = await _run(tmp_path, _build(tmp_path, [_page_images(GREY)]))
    block = res.blocks[0]
    assert block.text == "La chlorophylle absorbe la lumière." and block.extractor == "nemotron-ocr+llm"
    assert block.debug["raw_ocr"] == "La chlorophyle absorbe la lumiere." and block.debug["cleanup"]["applied"]
    assert len(fakes.llm.text_prompts) == 1 and "French" in fakes.llm.text_prompts[0]


async def test_cleanup_guard_rejects_rewrites(fakes):
    fakes.llm.cleanup_reply = "La chlorophylle, pigment vert des plantes, absorbe surtout la lumière rouge et bleue."
    res = await cleanup.guarded_cleanup("La chlorophyle absorbe la lumiere.", lang="fr", confidence=0.6)
    assert res.text == "La chlorophyle absorbe la lumiere." and not res.applied and res.attempted
    assert "trop différent" in res.reason
    skipped = await cleanup.guarded_cleanup("Texte sûr.", lang="fr", confidence=0.95)
    assert not skipped.attempted and fakes.llm.text_prompts and len(fakes.llm.text_prompts) == 1


@pytest.mark.parametrize("threshold, warned", [(None, False), (0.5, True)])
async def test_siglip_score_kept_and_warning_only_with_threshold(tmp_path, fakes, monkeypatch, tmp_settings,
                                                                 threshold, warned):
    tmp_settings.raw["layout"]["clip_verify_threshold"] = threshold
    seen = []

    def similarity(img, texts):
        seen.append(texts[0])
        return [0.2]

    monkeypatch.setattr(layout, "image_text_similarity", similarity)
    res = await _run(tmp_path, _build(tmp_path, [_page_figure]), use_clip=True)
    block = res.blocks[0]
    assert block.debug["clip_score"] == 0.2 and seen[0].startswith("Schéma : « Lumière » → «")
    assert "**" not in seen[0] and len(seen[0]) <= 200
    assert any("SigLIP 2 0.200 < 0.500" in w for w in res.warnings) is warned
    assert block.confidence == (0.2 if warned else None)


async def test_layout_path_splits_figure_zone_and_text(tmp_path, fakes, monkeypatch):
    """layout.enabled: the figure zone found by the local layout is cut out and described with the OCR lines
    inside it; the lines outside form the image_text block."""
    def fake_layout(img, *, osd, out_dir):
        assert osd is False
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        crop = out / "zone_01_figure.png"
        Image.new("RGB", (200, 100), BLUE).save(crop)
        w, h = img.size
        return layout.Layout(size=img.size, timings_ms={"total": 5}, zones=[
            layout.Zone(kind="texte", bbox=(0, 0, w, 0.45 * h), score=0.9, source="tesseract_text"),
            layout.Zone(kind="figure", bbox=(0, 0.45 * h, w, h), score=0.95, source="tesseract_graphic",
                        crop_path=str(crop)),
        ])

    monkeypatch.setattr(layout, "analyze_layout", fake_layout)
    res = await _run(tmp_path, _build(tmp_path, [_page_images(RED)]), use_layout=True, use_clip=False)
    text, figure = res.blocks
    assert text.type == "image_text" and text.text.startswith("La phase lumineuse")
    assert "ZEBRA-42" not in text.text                                          # its line is in the figure zone
    assert figure.type == "figure_description" and figure.image_path.endswith("zone_01_figure.png")
    assert figure.debug["labels"] == "Le code secret est ZEBRA-42."
    assert figure.bbox[1] > text.bbox[1] and figure.debug["layout_zones"][1]["kind"] == "figure"
    assert "Local layout of the image" in fakes.llm.vision_prompts[0]


def test_chart_rule():
    def line(t):
        return OcrLine(text=t, confidence=0.9, bbox=(0, 0, 10, 10))

    long = [line("La phase lumineuse a lieu dans les thylakoïdes du chloroplaste.")] * 3
    assert not looks_like_chart(long, (400, 300))
    assert looks_like_chart([line("0"), line("10"), line("20"), line("Temps (s)")] * 3, (400, 300))
    assert looks_like_chart(long[:1], (4000, 3000))                     # few characters for a huge image


def test_prepare_renders_when_native_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_images, "_native_image", lambda *a, **k: None)
    pdf = _build(tmp_path, [_page_images(RED)])
    analysis = analyze_pdf(pdf, tmp_path / "previews", parallel=False)
    classification = classify_pdf(pdf, analysis)
    [item] = pdf_images.prepare_items(pdf, analysis, classification, tmp_path / "items", parallel=False)
    assert item.extraction == "render"
    assert item.size_px == pytest.approx((200 * 200 / 72, 150 * 200 / 72), abs=1.5)   # pdf.render_dpi_ocr


# --- live (python -m pytest -m live -k images) --------------------------------------------------------

@pytest.mark.live
async def test_live_images_course_page_4(tmp_path):
    if not COURSE.exists():
        pytest.skip(f"{COURSE} not found")
    analysis = analyze_pdf(COURSE, tmp_path / "previews", parallel=False)
    classification = classify_pdf(COURSE, analysis, tmp_path / "figures", use_clip=False)
    classification.pages = [p for p in classification.pages if p.page == 4]
    text = extract_text_layer(COURSE, analysis, classification, doc_id="cours", parallel=False)
    res = await process_mixed_pages(COURSE, analysis, classification, text.blocks, tmp_path / "items",
                                    doc_id="cours", parallel=False, use_clip=False)
    assert res.warnings == []
    [block] = res.blocks
    print("\n" + block.text)
    for label in ("Acteur", "Modele du monde", "Module de cout"):
        assert label in block.text, label
    assert "→" in block.text or " vers " in block.text
