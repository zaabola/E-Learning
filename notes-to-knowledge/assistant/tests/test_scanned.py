"""P1-T16: pages read by the models (decision 007: every PDF page in models mode; Super VL the only reader, Nano
Omni only its fallback; figures re-rendered at 300 dpi and described by describe-v3, without OCR labels), and COMPLEX
pages of the legacy text_layer mode.

Default suite: fake VLM (OpenAI client), fake OCR (HTTP) and fake layout / SigLIP 2, so every call still goes
through the real cache and limiter. Live tests: python -m pytest -m live -k scanned.
"""

from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas

from assistant.core.config import ROOT
from assistant.core.ingestion import layout
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.scanned import merge_halves, process_scanned_pages, vision_ocr_check
from assistant.core.ingestion.text import markdown_to_blocks
from assistant.core.providers import llm, ocr
from assistant.core.providers.ocr import OcrLine

SVL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
NANO = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
IMG_W, IMG_H = 1000, 1400                  # page image; the PDF page is 360 × 504 pt (200 dpi)
PT = 72 / 200                              # points per pixel
COURSE = ROOT / "data" / "samples" / "cours.pdf"
NOTES = ROOT / "data" / "samples" / "notes_manuscrites.pdf"

PAGE = ("# La photosynthèse\n\n"
        "La photosynthèse transforme l’énergie lumineuse en énergie chimique dans les chloroplastes des cellules "
        "végétales.\n\n"
        "Le cycle de Calvin fixe le dioxyde de carbone et produit du glucose à partir de l’ATP.\n\n"
        "> **Figure :** Schéma : « Lumière » → « Chlorophylle ».")
PRINTED = [("La photosynthèse", 0.05, 0.1, 0.5), ("La photosynthèse transforme l'énergie lumineuse en énergie", 0.15, 0.1, 0.9),
           ("chimique dans les chloroplastes des cellules végétales.", 0.19, 0.1, 0.9),
           ("Le cycle de Calvin fixe le dioxyde de carbone et produit", 0.30, 0.1, 0.9),
           ("du glucose à partir de l'ATP.", 0.34, 0.1, 0.6)]
GARBLED = [("Lo pbotosyuthese", 0.05, 0.1, 0.5), ("Lo pbotoeee tranfoorme leeergie lumiuuse", 0.15, 0.1, 0.9),
           ("Le cyycle de Caluiu fiixe", 0.30, 0.1, 0.9)]


def _det(text: str, y: float, x0: float, x1: float, conf: float) -> dict:
    return {"text_prediction": {"text": text, "confidence": conf},
            "bounding_box": {"points": [{"x": x0, "y": y}, {"x": x1, "y": y}, {"x": x1, "y": y + 0.03},
                                        {"x": x0, "y": y + 0.03}]}}


def _dets(lines, conf: float) -> list[dict]:
    return [_det(t, y, x0, x1, conf) for t, y, x0, x1 in lines]


class FakeOcrHttp:
    def __init__(self) -> None:
        self.calls = 0
        self.fail: int | None = None
        self.detections: list[dict] = _dets(PRINTED, 0.95)

    async def post(self, url, json):
        self.calls += 1
        req = httpx.Request("POST", url)
        if self.fail:
            return httpx.Response(self.fail, json={"detail": "boom"}, request=req)
        return httpx.Response(200, json={"data": [{"index": 0, "text_detections": self.detections}]}, request=req)


def _reply(text: str, finish: str = "stop"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))


class FakeVision:
    """Answers by model and by prompt: full page, TOP / BOTTOM half, or figure description. A full page (or a
    half) is cut (finish_reason="length") when max_tokens is below min_tokens / half_min_tokens."""

    def __init__(self) -> None:
        self.calls: list[SimpleNamespace] = []
        self.pages: dict[str, str] = {SVL: PAGE}
        self.halves = {"top": "", "bottom": ""}
        self.min_tokens = 0
        self.half_min_tokens = 0
        self.missing: set[str] = set()           # models answering 404
        self.describe = "Schéma : « Feuille » → « Racine »."
        self.describe_fail = False

    async def create(self, **kw):
        content = next(m["content"] for m in kw["messages"] if m["role"] == "user")
        if isinstance(content, str):                         # `fast` cleanup: give the text back unchanged
            return _reply(content.rsplit("\n\n", 1)[-1])
        prompt, model, mt = content[0]["text"], kw["model"], kw["max_tokens"]
        part = "top" if "TOP half" in prompt else "bottom" if "BOTTOM half" in prompt else None
        self.calls.append(SimpleNamespace(model=model, max_tokens=mt, part=part, prompt=prompt))
        if model in self.missing:
            req = httpx.Request("POST", "https://x")
            raise openai.NotFoundError("gone", response=httpx.Response(404, request=req), body=None)
        if prompt.startswith("Describe this figure"):
            if self.describe_fail:
                req = httpx.Request("POST", "https://x")
                raise openai.NotFoundError("gone", response=httpx.Response(404, request=req), body=None)
            return _reply(self.describe)
        if part:
            text = self.halves[part]
            return _reply(text[:10], "length") if mt < self.half_min_tokens else _reply(text)
        text = self.pages.get(model, self.pages[SVL])
        return _reply(text[:20], "length") if mt < self.min_tokens else _reply(text)


@pytest.fixture
def fakes(monkeypatch, tmp_settings):
    tmp_settings.raw["layout"]["enabled"] = False         # no Tesseract / SigLIP 2 unless a test opts in
    http, vision = FakeOcrHttp(), FakeVision()
    monkeypatch.setattr(ocr, "http_client", lambda: http)
    monkeypatch.setattr(llm, "openai_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=vision)))

    def no_layout(*a, **k):
        raise AssertionError("the local layout must not run here")

    monkeypatch.setattr(layout, "analyze_layout", no_layout)
    monkeypatch.setattr(layout, "classify_regions", no_layout)
    monkeypatch.setattr(layout, "image_text_similarity", no_layout)
    return SimpleNamespace(http=http, vision=vision)


def _scanned_pdf(tmp_path: Path) -> Path:
    img = Image.new("RGB", (IMG_W, IMG_H), "white")
    ImageDraw.Draw(img).rectangle((100, 100, 900, 600), outline="black", width=4)
    path = tmp_path / "scan.pdf"
    img.save(path, "PDF", resolution=200.0)
    return path


async def _run(tmp_path: Path, pdf: Path | None = None, *, force: str | None = None, mode: str | None = None, **kw):
    pdf = pdf or _scanned_pdf(tmp_path)
    analysis = analyze_pdf(pdf, tmp_path / "previews", parallel=False, mode=mode)  # type: ignore[arg-type]
    classification = classify_pdf(pdf, analysis, tmp_path / "figures", use_clip=False)
    if force:
        for p in classification.pages:
            p.page_class = force
    assert all(p.page_class in ("SCANNED", "COMPLEX") for p in classification.pages)
    return await process_scanned_pages(pdf, analysis, classification, [], tmp_path / "out", doc_id="doc",
                                       parallel=False, **kw)


def _box(y: float, x0: float, x1: float) -> tuple:
    return (x0 * IMG_W * PT, y * IMG_H * PT, x1 * IMG_W * PT, (y + 0.03) * IMG_H * PT)


# --- printed scanned page -----------------------------------------------------------------------------

async def test_scanned_page_gives_vlm_blocks_with_bboxes(fakes, tmp_path):
    res = await _run(tmp_path)
    [page] = res.pages
    assert page.page_class == "SCANNED" and res.warnings == []
    assert [b.type for b in res.blocks] == ["heading", "paragraph", "paragraph", "figure_description"]
    assert {b.extractor for b in res.blocks} == {"vlm"}
    assert [b.id for b in res.blocks] == [f"doc:p1:b{k}" for k in range(4)]
    heading, p1, p2, fig = res.blocks
    assert heading.bbox == pytest.approx(_box(0.05, 0.1, 0.5), abs=0.1)
    u1, u2 = _box(0.15, 0.1, 0.9), _box(0.19, 0.1, 0.9)
    assert p1.bbox == pytest.approx((u1[0], u1[1], u2[2], u2[3]), abs=0.1)
    assert p2.bbox is not None and fig.bbox is None and fig.debug["bbox_from"] == "none"
    assert "l'énergie" in p1.text                            # ’ normalised, accents kept
    assert page.check.done and page.check.extra_ratio == 0 and page.check.missing_ratio == 0
    assert page.lang_hint == "fr"                             # models mode: the page OCR gives the language
    assert fakes.http.calls == 1 and [(c.model, c.max_tokens) for c in fakes.vision.calls] == [(SVL, 4096)]
    assert "Layout of the page" not in fakes.vision.calls[0].prompt


async def test_check_is_debug_only(fakes, tmp_path):
    """Decision 007: one reader, no comparison ⚠. The vision / OCR check is computed for the dev UI only."""
    extra = "Remarque importante : la respiration cellulaire libère beaucoup énergie sous forme molécules " \
            "adénosine triphosphate utilisables rapidement partout"
    fakes.http.detections = _dets(PRINTED + [(extra, 0.5, 0.1, 0.9)], 0.95)
    res = await _run(tmp_path)
    [page] = res.pages
    [flag] = page.check.warnings
    assert "oublié du texte" in flag and "adenosine" in flag
    assert res.warnings == []


def test_vision_ocr_check_rules(tmp_settings):
    blocks = markdown_to_blocks("Le CO2 est un gaz.\n\n$$ \\frac{O_2}{CO_2} $$\n\n> **Figure :** Flèche « Lumière »",
                                doc_id="d", extractor="vlm", page=1)
    lines = [OcrLine(text="Le C02 est un gaz. Lumière", confidence=0.9, bbox=(0, 0, 1, 1))]
    res = vision_ocr_check(blocks, lines, 1)
    assert res.extra_ratio == 0                 # C02 = CO2 (O/0), formula and figure not counted as extra
    assert res.missing_ratio == 0               # "Lumière" is in the figure description
    assert not res.done and "trop peu de mots" in res.reason

    tmp_settings.raw["scanned"]["check_min_words"] = 3
    invented = markdown_to_blocks("Le chat mange une souris grise dans la grange.", doc_id="d", extractor="vlm", page=1)
    res = vision_ocr_check(invented, [OcrLine(text="Le chat mange", confidence=0.9, bbox=(0, 0, 1, 1))], 7)
    assert res.done and res.extra_ratio > 0.3
    assert res.warnings and res.warnings[0].startswith("p. 7 : la vision a peut-être inventé du texte")


# --- truncation -----------------------------------------------------------------------------------------

async def test_truncated_reply_retried_with_more_tokens(fakes, tmp_path):
    fakes.vision.min_tokens = 8192
    res = await _run(tmp_path)
    [page] = res.pages
    assert [c.max_tokens for c in fakes.vision.calls] == [4096, 8192]
    assert page.vision.attempts[0].startswith("4096 tokens : coupée") and page.vision.attempts[1] == "8192 tokens : ok"
    assert not page.vision.split and len(res.blocks) == 4 and res.warnings == []


async def test_truncated_twice_then_split_in_halves(fakes, tmp_path):
    fakes.vision.min_tokens = 10**6
    fakes.vision.halves = {"top": "# La photosynthèse\n\nLa photosynthèse transforme l’énergie lumineuse en énergie\n"
                                  "chimique dans les chloroplastes des cellules végétales.",
                           "bottom": "chimique dans les chloroplastes des cellules végétales.\n\nLe cycle de Calvin "
                                     "fixe le dioxyde de carbone et produit du glucose à partir de l’ATP."}
    res = await _run(tmp_path)
    [page] = res.pages
    calls = fakes.vision.calls
    assert [(c.max_tokens, c.part) for c in calls] == [(4096, None), (8192, None), (8192, "top"), (8192, "bottom")]
    assert "TOP half" in calls[2].prompt and "BOTTOM half" in calls[3].prompt
    assert page.vision.split and page.vision.dedup_lines == 1 and page.vision.partial is None
    assert page.vision.text.count("chimique dans les chloroplastes") == 1
    assert [b.type for b in res.blocks] == ["heading", "paragraph", "paragraph"]


async def test_half_still_truncated_printed_page_falls_back_to_ocr(fakes, tmp_path):
    fakes.vision.min_tokens = fakes.vision.half_min_tokens = 10**6
    fakes.vision.halves = {"top": "Début de la page coupée", "bottom": "Fin de la page coupée"}
    res = await _run(tmp_path)
    [page] = res.pages
    assert page.vision.truncated and page.vision.text is None and page.vision.partial
    assert page.fallback == "ocr" and {b.extractor for b in res.blocks} == {"nemotron-ocr"}
    assert all(b.bbox is not None for b in res.blocks)
    assert any("vision en échec (réponse coupée même en deux moitiés)" in w for w in res.warnings)
    assert not any(page.vision.partial in b.text for b in res.blocks)


def test_merge_halves_drops_the_overlap():
    top = "# Titre\n\nPremière ligne du cours.\nDeuxième ligne, l’énergie « solaire »."
    bottom = "Deuxième ligne, l'énergie « solaire ».\nTroisième ligne."
    text, dropped = merge_halves(top, bottom, max_lines=6, min_ratio=90)
    assert dropped == 1 and text.count("Deuxième ligne") == 1 and text.endswith("Troisième ligne.")
    # a cut last line of the top half is replaced by the whole line of the bottom half
    text, dropped = merge_halves("Ligne A.\nLa respiration cellu", "La respiration cellulaire produit de l'ATP.",
                                 max_lines=6, min_ratio=90)
    assert dropped == 1 and text == "Ligne A.\nLa respiration cellulaire produit de l'ATP."


# --- failures -------------------------------------------------------------------------------------------

async def test_vision_failure_on_printed_page_uses_ocr_text(fakes, tmp_path):
    fakes.vision.missing = {SVL, NANO}
    res = await _run(tmp_path)
    [page] = res.pages
    assert page.vision.error and page.fallback == "ocr"
    assert [b.type for b in res.blocks] == ["paragraph", "paragraph", "paragraph"]   # vertical gaps
    assert {b.extractor for b in res.blocks} == {"nemotron-ocr"}
    assert "Calvin" in res.blocks[2].text and res.blocks[2].bbox is not None
    assert any("vision en échec" in w and "texte de l'OCR" in w for w in res.warnings)


async def test_vision_failure_with_unreliable_ocr_gives_no_block(fakes, tmp_path):
    """Handwriting: the OCR v2 reads it badly (confidence 0.62 on the real notes). Below
    scanned.ocr_fallback_min_conf its text is never taken: no block and a ⚠ "à relancer"."""
    fakes.vision.missing = {SVL, NANO}
    fakes.http.detections = _dets(GARBLED, 0.5)
    res = await _run(tmp_path)
    [page] = res.pages
    assert res.blocks == [] and page.fallback is None
    [w] = res.warnings
    assert w.startswith("⚠ p. 1 : page non lue") and "confiance 0.50 < 0.75" in w and "à relancer" in w


async def test_ocr_failure_keeps_vision_without_bboxes(fakes, tmp_path):
    fakes.http.fail = 422
    res = await _run(tmp_path)
    [page] = res.pages
    assert page.ocr.error and page.check is None and page.lang_hint == "unknown"
    assert len(res.blocks) == 4 and all(b.bbox is None for b in res.blocks)
    [w] = res.warnings
    assert "OCR en échec" in w and "blocs sans position" in w


# --- one reader (decision 007) ----------------------------------------------------------------------------

async def test_super_vl_is_the_only_reader_even_on_handwriting(fakes, tmp_path):
    """Garbled, low-confidence OCR (handwriting) used to trigger a second reading by Nano Omni: no more."""
    fakes.http.detections = _dets(GARBLED, 0.5)
    fakes.vision.pages[NANO] = PAGE.replace("du glucose", "du galactose")
    res = await _run(tmp_path)
    [page] = res.pages
    assert [c.model for c in fakes.vision.calls] == [SVL]
    assert not hasattr(page, "second") and not hasattr(page, "handwriting")
    assert "glucose" in res.blocks[2].text and all(b.confidence is None for b in res.blocks)
    assert res.warnings == []                                  # no ⚠ with two versions, no check warning
    assert any("fuzzy" in b.debug.get("bbox_match", []) for b in res.blocks)   # scanned.bbox_fuzzy


async def test_nano_omni_only_as_fallback(fakes, tmp_path):
    fakes.vision.missing = {SVL}
    res = await _run(tmp_path)
    [page] = res.pages
    assert page.vision.model == NANO and [c.model for c in fakes.vision.calls] == [SVL, NANO]
    assert len(res.blocks) == 4 and res.warnings == []


def test_config_has_no_second_reader():
    s = get_settings()
    assert "vision_check" not in s.raw["models"]
    assert NANO in s.model("vision").fallbacks
    assert not any(k.startswith("handwriting_") for k in s.section("scanned"))
    assert s.section("pdf")["extraction_mode"] == "models"


# --- COMPLEX and layout ---------------------------------------------------------------------------------

async def test_complex_page_uses_text_layer_not_ocr(fakes, tmp_path):
    pdf = tmp_path / "complex.pdf"
    c = canvas.Canvas(str(pdf), pageSize=(595, 842))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(60, 780, "La photosynthese")
    c.setFont("Helvetica", 11)
    for i, line in enumerate(["La photosynthese transforme l'energie lumineuse en energie",
                              "chimique dans les chloroplastes des cellules vegetales.", "",
                              "Le cycle de Calvin fixe le dioxyde de carbone et produit",
                              "du glucose a partir de l'ATP."]):
        c.drawString(60, 740 - 15 * i, line)
    c.save()
    res = await _run(tmp_path, pdf, force="COMPLEX", mode="text_layer")
    [page] = res.pages
    assert fakes.http.calls == 0 and page.ocr is None                    # no OCR v2 on COMPLEX pages
    assert page.ref_source == "text_layer" and page.check.source == "text_layer" and page.check.done
    assert res.warnings == []
    heading = res.blocks[0]
    assert heading.debug["bbox_from"] == "text_layer" and heading.bbox[1] == pytest.approx(842 - 780 - 16, abs=6)
    assert "cycle de Calvin" in page.text_layer_text


async def test_complex_vision_failure_falls_back_to_text_layer(fakes, tmp_path):
    pdf = tmp_path / "complex.pdf"
    c = canvas.Canvas(str(pdf), pageSize=(595, 842))
    c.drawString(60, 780, "Le cycle de Calvin a lieu dans le stroma.")
    c.save()
    fakes.vision.missing = {SVL, NANO}
    res = await _run(tmp_path, pdf, force="COMPLEX", mode="text_layer")
    assert res.pages[0].fallback == "text_layer" and res.blocks[0].text.startswith("Le cycle de Calvin")
    assert any("texte de la couche PDF" in w for w in res.warnings)


def _two_figure_zones(tmp_path: Path, monkeypatch) -> list[str]:
    crops = []
    for n, colour in enumerate(["red", "blue"]):
        path = tmp_path / f"crop{n}.png"
        Image.new("RGB", (200, 100), colour).save(path)
        crops.append(str(path))
    zones = [layout.Zone(kind="figure", bbox=(100, 900, 500, 1000), score=0.8, source="tesseract_graphic",
                         crop_path=crops[1]),
             layout.Zone(kind="figure", bbox=(100, 600, 500, 700), score=0.9, source="tesseract_graphic",
                         crop_path=crops[0]),
             layout.Zone(kind="texte", bbox=(100, 50, 900, 500), score=0.9, source="tesseract_text")]

    def fake_layout(img, *, osd=False, out_dir=None, fallback_lines=None):
        assert osd is False                                               # scanned pages keep their orientation
        return layout.Layout(size=img.size, zones=zones, timings_ms={"tesseract": 1})

    monkeypatch.setattr(layout, "analyze_layout", fake_layout)
    return crops


async def test_figure_zones_rendered_at_300_dpi_and_described_without_ocr(fakes, tmp_path, monkeypatch):
    crops = _two_figure_zones(tmp_path, monkeypatch)
    res = await _run(tmp_path, use_layout=True, use_clip=False)
    [page] = res.pages
    prompt = fakes.vision.calls[0].prompt
    assert "Layout of the page" in prompt and "- zone 2: figure, middle left" in prompt
    assert fakes.http.calls == 1                                          # the page OCR only: no OCR on the crops
    figs = [b for b in res.blocks if b.type == "figure_description"]
    assert [Path(f.image_path).name for f in figs] == ["crop0_300dpi.png", "crop1_300dpi.png"]
    first, second = figs
    # zone (100, 600, 500, 700) px at 200 dpi + 8 px padding, re-rendered from the PDF at 300 dpi
    with Image.open(first.image_path) as im:
        assert im.size == pytest.approx((416 * 1.5, 116 * 1.5), abs=3)
    # the transcription's "> **Figure :**" block is replaced; its text stays in the debug
    assert first.text == fakes.vision.describe and first.debug["replaces"].startswith("Schéma : « Lumière »")
    assert first.bbox == pytest.approx((100 * PT, 600 * PT, 500 * PT, 700 * PT), abs=0.1)
    assert first.debug["prompt"] == "describe-v3" and first.debug["crop_dpi"] == 300
    assert second.debug["added"] and "replaces" not in second.debug
    describes = [c for c in fakes.vision.calls if c.prompt.startswith("Describe this figure")]
    assert len(describes) == 2
    for c in describes:
        assert "Read every label yourself in the image" in c.prompt and "only rephrases the arrows" in c.prompt
        assert "Labels written in the figure" not in c.prompt and "cycle de Calvin" in c.prompt   # page context
    assert [b.id for b in res.blocks] == [f"doc:p1:b{k}" for k in range(len(res.blocks))]
    assert page.layout_zones and res.warnings == []


async def test_figure_crop_dpi_off_keeps_the_layout_crop(fakes, tmp_path, monkeypatch, tmp_settings):
    tmp_settings.raw["pdf"]["figure_crop_dpi"] = 0                       # e.g. a photo: no PDF to re-render
    crops = _two_figure_zones(tmp_path, monkeypatch)
    res = await _run(tmp_path, use_layout=True, use_clip=False)
    figs = [b for b in res.blocks if b.type == "figure_description"]
    assert [f.image_path for f in figs] == crops and {f.debug["crop_dpi"] for f in figs} == {None}


async def test_describe_failure_keeps_the_transcription_block(fakes, tmp_path, monkeypatch):
    _two_figure_zones(tmp_path, monkeypatch)
    fakes.vision.describe_fail = True
    res = await _run(tmp_path, use_layout=True, use_clip=False)
    figs = [b for b in res.blocks if b.type == "figure_description"]
    assert len(figs) == 1 and figs[0].text.startswith("Schéma : « Lumière »")
    assert Path(figs[0].image_path).name == "crop0_300dpi.png"
    assert sum("description d'une figure impossible" in w for w in res.warnings) == 2


# --- live (python -m pytest -m live -k scanned) ---------------------------------------------------------

@pytest.mark.live
async def test_live_scanned_course_page_4(tmp_path):
    if not COURSE.exists():
        pytest.skip(f"{COURSE} not found")
    analysis = analyze_pdf(COURSE, tmp_path / "previews", parallel=False)
    classification = classify_pdf(COURSE, analysis, tmp_path / "figures", use_clip=False)
    classification.pages = [p for p in classification.pages if p.page == 4]
    assert classification.pages[0].page_class == "SCANNED"
    res = await process_scanned_pages(COURSE, analysis, classification, [], tmp_path / "out", doc_id="cours",
                                      parallel=False, use_layout=False)
    [page] = res.pages
    print("\n" + "\n\n".join(b.text for b in res.blocks), "\n", page.check, res.warnings)
    assert res.warnings == [] and page.lang_hint == "fr"
    assert page.check.done and page.check.extra_ratio <= 0.1
    text = "\n".join(b.text for b in res.blocks)
    assert "respiration cellulaire" in text and "mitochondries" in text
    assert sum(b.bbox is not None for b in res.blocks) >= len(res.blocks) - 1


@pytest.mark.live
@pytest.mark.local_models
async def test_live_models_mode_course_diagrams(tmp_path):
    """Decision 007, real run: pages 4 and 7 of cours_modeles_du_monde.pdf (vector diagrams) are read by the
    models; each diagram is one layout "figure" zone, re-rendered at 300 dpi and described by describe-v3."""
    path = ROOT / "data" / "samples" / "cours_modeles_du_monde.pdf"
    if not path.exists():
        pytest.skip(f"{path} not found")
    analysis = analyze_pdf(path, tmp_path / "previews", parallel=False)
    assert analysis.mode == "models"
    classification = classify_pdf(path, analysis)
    classification.pages = [p for p in classification.pages if p.page in (4, 7)]
    res = await process_scanned_pages(path, analysis, classification, [], tmp_path / "out", doc_id="cours",
                                      parallel=False, use_layout=True, use_clip=True)
    texts = {}
    for page in res.pages:
        figs = [b for b in page.blocks if b.type == "figure_description"]
        print(f"\n=== p. {page.page}", [z["kind"] for z in page.layout_zones], page.warnings)
        for f in figs:
            print(f.text)
        assert [z["kind"] for z in page.layout_zones].count("figure") == 1
        assert len(figs) == 1 and figs[0].debug["prompt"] == "describe-v3" and figs[0].debug["crop_dpi"] == 300
        texts[page.page] = figs[0].text
    assert "Acteur (propose des actions)" in texts[4] and "Perception (etat initial s0)" in texts[4]
    assert "Pred. fin c_t" in texts[7] and "cctt" not in texts[7]
    arrows7 = [l for l in texts[7].splitlines() if "→" in l]
    assert len(arrows7) == 7                                              # the 7 arrows drawn on p. 7
    # the arrow invented before (decision 007), whatever the quotes
    assert not any(l.split("→")[0].count("Etat latent") and "Decodeur" in l.split("→")[1] for l in arrows7)


@pytest.mark.live
async def test_live_scanned_handwritten_notes(tmp_path):
    if not NOTES.exists():
        pytest.skip(f"{NOTES} not found")
    analysis = analyze_pdf(NOTES, tmp_path / "previews", parallel=False)
    classification = classify_pdf(NOTES, analysis, tmp_path / "figures", use_clip=False)
    assert classification.pages[0].page_class == "SCANNED"
    res = await process_scanned_pages(NOTES, analysis, classification, [], tmp_path / "out", doc_id="notes",
                                      parallel=False, use_layout=False)
    print("\n" + "\n\n".join(b.text for b in res.blocks))
    for w in res.warnings:
        print(w)
    text = "\n".join(b.text for b in res.blocks)
    assert "Dreamer" in text and "JEPA" in text and "VERDI" not in text.upper()   # letterhead ignored
    assert not any("inventé" in w or "oublié" in w or "deux lectures" in w for w in res.warnings)
