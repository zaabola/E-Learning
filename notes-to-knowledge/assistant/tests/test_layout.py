"""P1-T28: local layout (Tesseract + CLIP).

Default suite: fake CLIP and fake Tesseract on generated images (fast, no Internet).
`local_models` tests use the real Tesseract and SigLIP 2 model (run with: python -m pytest -m local_models).
"""

import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from assistant.core.config import ConfigError, ROOT
from assistant.core.ingestion import layout
from assistant.core.models import Block
from assistant.core.providers.ocr import OcrLine

KINDS = list(layout.ZONE_KINDS)
SAMPLE_PDF = ROOT / "data" / "samples" / "cours_modeles_du_monde.pdf"

# Colour of a zone in the generated images → class the fake CLIP sees.
COLOURS = {"figure": (220, 30, 30), "tableau": (30, 200, 30), "encadre": (30, 30, 220),
           "manuscrit": (120, 120, 120)}


class FakeClip:
    """Vectors are one-hot over the classes: the dominant colour of an image picks its class (white /
    black → texte); a configured prompt maps to its class; other texts use keywords."""
    name = "fake-clip"
    _WORDS = {"schéma": "figure", "tableau": "tableau", "encadré": "encadre", "manuscrit": "manuscrit"}

    def __init__(self) -> None:
        self.image_calls = 0
        self.text_calls = 0

    def _onehot(self, kind: str) -> np.ndarray:
        v = np.zeros(len(KINDS), dtype=np.float32)
        v[KINDS.index(kind)] = 1.0
        return v

    def _kind_of_image(self, im: Image.Image) -> str:
        arr = np.asarray(im.convert("RGB")).reshape(-1, 3).astype(int)
        coloured = arr[(np.abs(arr - arr.mean(axis=1, keepdims=True)).sum(axis=1) > 60)
                       | ((arr.min(axis=1) > 90) & (arr.max(axis=1) < 150))]
        if len(coloured) < 0.05 * len(arr):
            return "texte"
        mean = coloured.mean(axis=0)
        return min(COLOURS, key=lambda k: np.abs(np.array(COLOURS[k]) - mean).sum())

    def encode_images(self, imgs):
        self.image_calls += 1
        return np.stack([self._onehot(self._kind_of_image(im)) for im in imgs])

    def encode_texts(self, texts):
        self.text_calls += 1
        prompts = {v: k for k, v in layout._cfg()["zone_labels"].items()}
        out = []
        for t in texts:
            kind = prompts.get(t) or next((k for w, k in self._WORDS.items() if w in t.lower()), "texte")
            out.append(self._onehot(kind))
        return np.stack(out)


@pytest.fixture
def fake_clip(monkeypatch):
    fake = FakeClip()
    monkeypatch.setattr(layout, "get_clip", lambda: fake)
    monkeypatch.setattr(layout, "clip_loaded", lambda: True)
    layout._label_vectors.clear()
    yield fake
    layout._label_vectors.clear()


def _data(blocks: list[tuple[tuple[int, int, int, int], list[tuple[str, int, tuple[int, int, int, int]]]]]):
    """Fake image_to_data output. blocks = [(block bbox, [(word, conf, word bbox), ...])]; one line per
    block (words of a block share block/par/line numbers)."""
    cols = {k: [] for k in ("level", "block_num", "par_num", "line_num", "left", "top", "width", "height",
                            "conf", "text")}

    def add(level, block, b, conf=-1, text=""):
        for k, v in zip(cols, (level, block, 1, 1, b[0], b[1], b[2] - b[0], b[3] - b[1], conf, text)):
            cols[k].append(v)

    for n, (bb, words) in enumerate(blocks, start=1):
        add(2, n, bb)
        for text, conf, wb in words:
            add(5, n, wb, conf, text)
    return cols


def _page() -> tuple[Image.Image, dict]:
    """A 1000 × 1400 white page: a title line, a red diagram (graphic block) with a label inside, a green
    table zone, and a French paragraph. Returns the image and the matching fake Tesseract data."""
    img = Image.new("RGB", (1000, 1400), "white")
    d = ImageDraw.Draw(img)
    d.text((100, 60), "Chapitre 1 : la photosynthèse", fill="black")
    d.rectangle((100, 200, 900, 600), outline=COLOURS["figure"], width=12, fill=(250, 210, 210))
    d.rectangle((100, 700, 900, 900), fill=COLOURS["tableau"])
    d.text((100, 1000), "L’énergie lumineuse « capturée » est stockée.", fill="black")
    data = _data([
        ((100, 50, 700, 90), [("Chapitre", 95, (100, 50, 300, 90)), ("1", 92, (310, 50, 330, 90))]),
        ((100, 200, 900, 600), []),                                       # graphic block (no words)
        ((300, 350, 600, 400), [("Chlorophylle", 90, (300, 350, 600, 400))]),   # label inside the diagram
        ((100, 700, 900, 900), [("Étape", 88, (120, 720, 300, 760))]),
        ((100, 990, 900, 1040), [("L’énergie", 91, (100, 990, 300, 1040)),
                                 ("lumineuse", 89, (310, 990, 500, 1040))]),
    ])
    return img, data


# --- default suite (fakes) ---------------------------------------------------------------------------

def test_zones_from_tesseract_absorbs_text_inside_graphics():
    _, data = _page()
    raws = layout.zones_from_tesseract(data, (1000, 1400))
    graphic = [r for r in raws if r.graphic]
    assert len(graphic) == 1 and graphic[0].bbox == (100, 200, 900, 600)
    assert [l.text for l in graphic[0].lines] == ["Chlorophylle"]          # absorbed label
    texts = [r for r in raws if not r.graphic]
    assert len(texts) == 3
    para = next(r for r in texts if r.bbox[1] == 990)
    assert para.lines[0].text == "L’énergie lumineuse"
    assert para.lines[0].confidence == pytest.approx(0.90)
    assert para.lines[0].bbox == (100, 990, 500, 1040)


def test_zones_merge_close_graphics_and_drop_frames_and_tiny(tmp_settings):
    cfg = tmp_settings.raw["layout"]
    cfg["graphic_merge_gap_ratio"] = 0.02                       # 28 px on a 1400 px high image
    data = _data([
        ((0, 0, 1000, 1400), []),                               # page frame → dropped
        ((100, 100, 900, 400), []),
        ((100, 420, 900, 600), []),                             # 20 px below → merged
        ((100, 800, 900, 1000), []),                            # far → separate
        ((10, 1390, 14, 1394), [("x", 50, (10, 1390, 14, 1394))]),   # tiny → dropped
    ])
    raws = layout.zones_from_tesseract(data, (1000, 1400))
    assert sorted(r.bbox for r in raws) == [(100, 100, 900, 600), (100, 800, 900, 1000)]


def test_analyze_layout_classifies_and_saves_crops(fake_clip, monkeypatch, tmp_path):
    img, data = _page()
    monkeypatch.setattr(layout, "tesseract_data", lambda im: data)
    monkeypatch.setattr(layout, "tesseract_osd", lambda im: pytest.fail("OSD must not run with osd=False"))
    res = layout.analyze_layout(img, out_dir=tmp_path / "crops")
    kinds = {z.bbox: z.kind for z in res.zones}
    assert kinds[(100, 200, 900, 600)] == "figure"
    assert kinds[(100, 700, 900, 900)] == "tableau"
    assert kinds[(100, 990, 900, 1040)] == "texte"
    assert [z.bbox[1] for z in res.zones] == sorted(z.bbox[1] for z in res.zones)   # top → bottom
    fig = next(z for z in res.zones if z.kind == "figure")
    assert fig.source == "tesseract_graphic" and fig.score == pytest.approx(1.0)
    assert set(fig.scores) == set(KINDS) and len(fig.vector or []) == len(KINDS)
    assert fig.crop_path and Path(fig.crop_path).exists()
    assert Image.open(fig.crop_path).size == (800 + 2 * 8, 400 + 2 * 8)          # padding of 8 px
    assert next(z for z in res.zones if z.kind == "texte").crop_path is None       # texte: no crop
    assert res.rotation == 0 and res.size == (1000, 1400)
    assert {"tesseract", "clip", "total"} <= set(res.timings_ms)
    assert fake_clip.image_calls == 1                                              # one batch per page


def test_low_score_falls_back_to_texte(fake_clip, monkeypatch, tmp_settings):
    tmp_settings.raw["layout"]["clip_logit_scale"] = 1.0         # flat softmax: best = e/(e+5) ≈ 0.35
    tmp_settings.raw["layout"]["clip_min_score"] = 0.5
    img, data = _page()
    monkeypatch.setattr(layout, "tesseract_data", lambda im: data)
    res = layout.analyze_layout(img)
    fig = next(z for z in res.zones if z.bbox == (100, 200, 900, 600))
    assert fig.kind == "texte" and fig.below_min_score
    assert fig.score == pytest.approx(max(fig.scores.values())) and fig.score < 0.5
    assert max(fig.scores, key=fig.scores.get) == "figure"                         # kept for the report


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_osd_rotates_back(fake_clip, monkeypatch, rotation):
    img, data = _page()
    turned = img.rotate(rotation, expand=True)                   # page as photographed
    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(layout, "tesseract_osd", lambda im: (rotation, 12.0))

    def fake_data(im):
        seen.append(im.size)
        return data

    monkeypatch.setattr(layout, "tesseract_data", fake_data)
    res = layout.analyze_layout(turned, osd=True)
    assert res.rotation == rotation
    assert seen == [(1000, 1400)] and res.size == (1000, 1400)  # analysed upright
    assert "osd" in res.timings_ms


def test_osd_low_confidence_or_error_keeps_orientation(fake_clip, monkeypatch):
    import pytesseract

    img, data = _page()
    monkeypatch.setattr(layout, "tesseract_data", lambda im: data)
    monkeypatch.setattr(layout, "tesseract_osd", lambda im: (90, 0.5))
    res = layout.analyze_layout(img, osd=True)
    assert res.rotation == 0 and "ignorée" in res.warnings[0]

    def boom(im):
        raise pytesseract.TesseractError(1, "Too few characters. Skipping this page")

    monkeypatch.setattr(layout, "tesseract_osd", boom)
    res = layout.analyze_layout(img, osd=True)
    assert res.rotation == 0 and "OSD impossible" in res.warnings[0]


def test_rotate_bbox_matches_pil():
    """A black square drawn in the turned image lands on rotate_bbox(...) once the image is rotated back."""
    w, h = 300, 200
    box = (40, 30, 90, 60)
    for rotation in (0, 90, 180, 270):
        upright = Image.new("L", (w, h), 255)
        ImageDraw.Draw(upright).rectangle(box, fill=0)
        turned = upright.rotate(rotation, expand=True)          # what the camera saw
        turned_box = Image.eval(turned, lambda v: 255 - v).getbbox()
        expected = Image.eval(turned.rotate(-rotation, expand=True), lambda v: 255 - v).getbbox()
        got = layout.rotate_bbox(turned_box, rotation, turned.size)
        assert got == pytest.approx(expected, abs=1), rotation


def test_handwriting_falls_back_to_ocr_v2_lines(fake_clip, monkeypatch, tmp_settings):
    img = Image.new("RGB", (1000, 800), "white")
    ImageDraw.Draw(img).rectangle((100, 100, 900, 500), fill=COLOURS["manuscrit"])
    data = _data([((100, 100, 900, 500), [("Iu", 20, (120, 120, 200, 160))])])   # one unreliable line
    monkeypatch.setattr(layout, "tesseract_data", lambda im: data)
    v2 = [OcrLine(text="Les mitochondries", confidence=0.9, bbox=(120, 120, 600, 170)),
          OcrLine(text="produisent l’ATP", confidence=0.8, bbox=(120, 200, 600, 250)),
          OcrLine(text="hors zone", confidence=0.9, bbox=(100, 700, 300, 750))]
    zone = layout.analyze_layout(img, fallback_lines=v2).zones[0]
    assert zone.kind == "manuscrit" and zone.lines_from == "ocr_v2"
    assert [l.text for l in zone.lines] == ["Les mitochondries", "produisent l’ATP"]

    tmp_settings.raw["layout"]["handwriting_min_lines"] = 1
    good = _data([((100, 100, 900, 500), [("Les", 90, (120, 120, 200, 160))])])
    monkeypatch.setattr(layout, "tesseract_data", lambda im: good)
    zone = layout.analyze_layout(img, fallback_lines=v2).zones[0]
    assert zone.kind == "manuscrit" and zone.lines_from == "tesseract"   # enough reliable Tesseract lines
    assert [l.text for l in zone.lines] == ["Les"]


def test_switch_off_runs_nothing(monkeypatch, tmp_settings):
    tmp_settings.raw["layout"]["enabled"] = False
    monkeypatch.setattr(layout, "tesseract_data", lambda im: pytest.fail("Tesseract called"))
    monkeypatch.setattr(layout, "tesseract_osd", lambda im: pytest.fail("OSD called"))
    monkeypatch.setattr(layout, "get_clip", lambda: pytest.fail("CLIP called"))
    assert layout.layout_enabled() is False
    assert layout.analyze_layout_if_enabled(Image.new("RGB", (100, 100), "white"), osd=True) is None


def test_switch_on_runs(fake_clip, monkeypatch, tmp_settings):
    tmp_settings.raw["layout"]["enabled"] = True
    img, data = _page()
    monkeypatch.setattr(layout, "tesseract_data", lambda im: data)
    assert layout.analyze_layout_if_enabled(img) is not None


def test_classify_regions_for_digital_pages(fake_clip, monkeypatch, tmp_path):
    """Digital PDF pages: boxes come from the pdfplumber drawings (P1-T13); no Tesseract."""
    monkeypatch.setattr(layout, "tesseract_data", lambda im: pytest.fail("no Tesseract on digital pages"))
    img = Image.new("RGB", (1000, 1000), "white")
    d = ImageDraw.Draw(img)
    d.rectangle((50, 50, 450, 450), fill=COLOURS["figure"])
    d.rectangle((550, 550, 950, 750), fill=COLOURS["encadre"])
    zones = layout.classify_regions(img, [(50, 50, 450, 450), (550, 550, 950, 750)], out_dir=tmp_path)
    assert [z.kind for z in zones] == ["figure", "encadre"]
    assert zones[0].source == "given" and zones[0].crop_path and zones[1].crop_path is None


def test_clip_helpers(fake_clip):
    red = Image.new("RGB", (64, 64), COLOURS["figure"])
    assert layout.classify_zone(red).kind == "figure"
    vecs = layout.clip_image_vectors([red, Image.new("RGB", (64, 64), "white")])
    assert len(vecs) == 2 and vecs[0] != vecs[1]
    assert layout.clip_image_vectors([]) == [] and layout.clip_text_vectors([]) == []
    sims = layout.image_text_similarity(red, ["Un schéma du cycle de l’eau", "Un tableau des résultats"])
    assert sims[0] > sims[1]
    assert len(layout.clip_text_vectors(["« À retenir » : la cellule"])) == 1


def test_label_vectors_computed_once_per_model(fake_clip):
    red = Image.new("RGB", (64, 64), COLOURS["figure"])
    layout.classify_zone(red)
    layout.classify_zone(red)
    assert fake_clip.text_calls == 1


def test_bad_zone_labels_rejected(fake_clip, tmp_settings):
    tmp_settings.raw["layout"]["zone_labels"] = {"texte": "text", "photo": "a photo"}
    with pytest.raises(ConfigError, match="zone_labels"):
        layout.classify_zone(Image.new("RGB", (64, 64), "white"))


def test_clip_loaded_once_per_process(monkeypatch):
    built: list[str] = []

    class Counting(FakeClip):
        def __init__(self, model, pretrained, **kwargs):
            super().__init__()
            built.append(model)

    monkeypatch.setattr(layout, "OpenClipBackend", Counting)
    layout._load_clip.cache_clear()
    try:
        first = layout.get_clip()
        assert layout.get_clip() is first and built == ["ViT-B-16-SigLIP2"]
        assert layout.clip_loaded()
    finally:
        layout._load_clip.cache_clear()


def test_block_image_path_default():
    old = '{"id": "d:b1", "type": "paragraph", "text": "Texte", "extractor": "pymupdf"}'
    assert Block.model_validate_json(old).image_path is None


# --- real Tesseract + SigLIP 2 (python -m pytest -m local_models) -----------------------------------

def _need_local_models():
    from assistant.core.config import get_settings

    cmd = get_settings().section("layout").get("tesseract_cmd")
    if not cmd or not (Path(cmd).exists() or shutil.which(str(cmd))):
        pytest.skip("Tesseract not installed (layout.tesseract_cmd)")
    pytest.importorskip("open_clip")
    pytest.importorskip("pytesseract")


@pytest.fixture(scope="module")
def real_clip():
    _need_local_models()
    clip = layout.get_clip()
    yield clip


@pytest.fixture(scope="module")
def sample_pdf():
    if not SAMPLE_PDF.exists():
        pytest.skip(f"{SAMPLE_PDF} not found")
    return SAMPLE_PDF


def _render(pdf: Path, page_no: int, dpi: int) -> Image.Image:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    try:
        return doc[page_no - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        doc.close()


def _drawing_groups(pdf: Path, page_no: int, gap: float = 16.0) -> tuple[list[tuple], list[dict]]:
    """Test helper standing in for P1-T13 'WHERE': drawings outside tables, grouped when closer than
    `gap` points. Returns (group bboxes in points, words)."""
    import pdfplumber

    with pdfplumber.open(str(pdf)) as doc:
        page = doc.pages[page_no - 1]
        tables = [t.bbox for t in page.find_tables()]
        boxes = []
        for o in page.lines + page.rects + page.curves:
            b = (float(o["x0"]), float(o["top"]), float(o["x1"]), float(o["bottom"]))
            if any(t[0] - 1 <= b[0] and t[1] - 1 <= b[1] and b[2] <= t[2] + 1 and b[3] <= t[3] + 1
                   for t in tables):
                continue
            boxes.append(b)
        words = page.extract_words()
    groups: list[tuple] = []
    for b in boxes:
        groups.append(b)
        merged = True
        while merged:
            merged = False
            last = groups[-1]
            for i, g in enumerate(groups[:-1]):
                if layout._gap(g, last) <= gap:
                    groups[-1] = layout._union(groups.pop(i), last)
                    merged = True
                    break
    return groups, words


def _group_with_word(groups, words, word: str) -> tuple:
    for w in words:
        if w["text"].lower().startswith(word.lower()):
            cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
            for g in groups:
                if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                    return g
    raise AssertionError(f"no drawing group around '{word}'")


def _to_px(b: tuple, dpi: int) -> tuple:
    s = dpi / 72
    return tuple(v * s for v in b)


@pytest.mark.local_models
@pytest.mark.parametrize("page_no, word, expected", [
    (4, "Perception", "figure"),          # LeCun architecture diagram (vector drawings)
    (7, "Encodeur", "figure"),            # DreamerV3 diagram
    (4, "retenir", "encadre"),            # "A retenir" box
])
def test_real_clip_classifies_pdf_regions(real_clip, sample_pdf, page_no, word, expected):
    from assistant.core.config import get_settings

    dpi = int(get_settings().section("pdf")["render_dpi_ocr"])
    groups, words = _drawing_groups(sample_pdf, page_no)
    box = _to_px(_group_with_word(groups, words, word), dpi)
    zone = layout.classify_regions(_render(sample_pdf, page_no, dpi), [box])[0]
    print(f"p{page_no} '{word}': {zone.kind} {zone.score:.2f} {({k: round(v, 2) for k, v in zone.scores.items()})}")
    assert zone.kind == expected


@pytest.mark.local_models
def test_real_clip_french_description(real_clip, sample_pdf):
    from assistant.core.config import get_settings

    dpi = int(get_settings().section("pdf")["render_dpi_ocr"])
    groups, words = _drawing_groups(sample_pdf, 4)
    crop = _render(sample_pdf, 4, dpi).crop(tuple(int(v) for v in _to_px(
        _group_with_word(groups, words, "Perception"), dpi)))
    good, wrong, off = layout.image_text_similarity(crop, [
        "Schéma de l’architecture de LeCun : acteur, modèle du monde, module de coût",
        "Tableau des pertes du modèle du monde",
        "Photo d’un chat sur un canapé",
    ])
    assert good > wrong > off


@pytest.mark.local_models
def test_real_tesseract_scanned_page(real_clip, sample_pdf, tmp_path):
    """Page 4 handled like a scanned page: the zone covering the diagram is a figure, with its crop."""
    from assistant.core.config import get_settings

    dpi = int(get_settings().section("pdf")["render_dpi_ocr"])
    img = _render(sample_pdf, 4, dpi)
    res = layout.analyze_layout(img, out_dir=tmp_path)
    groups, words = _drawing_groups(sample_pdf, 4)
    diagram = _to_px(_group_with_word(groups, words, "Perception"), dpi)
    best = max(res.zones, key=lambda z: layout._inter(z.bbox, diagram))
    assert best.kind == "figure" and best.crop_path and Path(best.crop_path).exists()
    assert any(z.kind != "figure" and z.lines for z in res.zones)
    assert any("Dans sa vision" in l.text for z in res.zones for l in z.lines)


@pytest.mark.local_models
def test_real_osd_on_turned_page(real_clip, sample_pdf):
    img = _render(sample_pdf, 4, 150).rotate(90, expand=True)
    res = layout.analyze_layout(img, osd=True)
    assert res.rotation == 90 and res.size[1] > res.size[0]      # analysed upright (portrait)


@pytest.mark.local_models
def test_speed(real_clip, sample_pdf, capsys):
    """CLIP time per zone and Tesseract time per page on this PC (numbers printed; loose upper bounds)."""
    from assistant.core.config import get_settings

    dpi = int(get_settings().section("pdf")["render_dpi_ocr"])
    pages = [_render(sample_pdf, n, dpi) for n in (2, 4, 7)]
    t0 = time.perf_counter()
    for p in pages:
        layout.tesseract_data(p)
    tess = (time.perf_counter() - t0) / len(pages)
    t0 = time.perf_counter()
    layout.tesseract_osd(pages[1])
    osd = time.perf_counter() - t0
    crops = [p.crop((150, 300 + 200 * i, 1500, 700 + 200 * i)) for p in pages for i in range(3)]
    layout.clip_image_vectors(crops[:1])                       # warm-up
    t0 = time.perf_counter()
    for c in crops:
        layout.clip_image_vectors([c])
    one = (time.perf_counter() - t0) / len(crops)
    t0 = time.perf_counter()
    layout.clip_image_vectors(crops)
    batch = (time.perf_counter() - t0) / len(crops)
    with capsys.disabled():
        print(f"\n[speed] Tesseract image_to_data: {tess:.2f} s/page ({dpi} dpi) · OSD {osd:.2f} s · "
              f"CLIP {one * 1000:.0f} ms/zone (alone), {batch * 1000:.0f} ms/zone (batch of {len(crops)})")
    assert tess < 20 and one < 3
