"""Local layout (P1-T28, decisions 003 and 005): typed zones with positions, on the PC, without any API.

Two engines, both local:
- **Tesseract** (`pytesseract`, `layout.tesseract_cmd`, languages `layout.tesseract_lang`) gives blocks and
  lines with their rectangles, and the orientation (OSD);
- **CLIP** (SigLIP 2 ViT-B/16 through `open_clip`, multilingual, CPU, loaded once per process) classifies
  each zone, gives image vectors (topic grouping, P1-T29) and compares an image with short texts, French
  included (figure-description checks).

Which page goes where:
- **Every PDF page in models mode** (pdf.extraction_mode, decision 007), **photos and scanned pages**:
  `analyze_layout` (Tesseract, then CLIP); the "figure" zones are the diagrams of the page.
- **Digital PDF pages in the legacy text_layer mode**: Tesseract is NOT run. The figure zones come from the
  pdfplumber drawings (P1-T13) and `classify_regions` lets CLIP say WHAT each crop is.
- **Orientation**: OSD only for photos (`osd=True`):
  a scanned PDF page has the orientation of its page.

`layout.enabled: false` → callers use `analyze_layout_if_enabled` / `layout_enabled()` and get nothing:
no Tesseract, no CLIP, original behaviour. All functions here are module-level and take their inputs as
arguments, so they can run in the CPU process pool (each process then loads CLIP once).
"""

from __future__ import annotations

import logging
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

import numpy as np
from PIL import Image
from pydantic import BaseModel

from assistant.core.config import ConfigError, get_settings
from assistant.core.providers.images import flatten
from assistant.core.providers.ocr import OcrLine
from assistant.core.runtime import metrics

log = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]          # (x0, y0, x1, y1) in pixels of the analysed image
ZoneKind = Literal["texte", "manuscrit", "figure", "formule", "tableau", "encadre"]
ZONE_KINDS: tuple[str, ...] = get_args(ZoneKind)
Rotation = Literal[0, 90, 180, 270]


class Zone(BaseModel):
    kind: ZoneKind
    bbox: BBox
    score: float                                  # CLIP score of the chosen class (0..1)
    scores: dict[str, float] = {}                 # CLIP score of every class
    below_min_score: bool = False                 # best class < clip_min_score → kind forced to "texte"
    source: Literal["tesseract_text", "tesseract_graphic", "given"]
    lines: list[OcrLine] = []                     # Tesseract lines (or OCR v2 lines, see lines_from)
    lines_from: Literal["tesseract", "ocr_v2"] | None = None
    crop_path: str | None = None                  # PNG crop for kinds in layout.crop_kinds
    vector: list[float] | None = None             # normalised CLIP image vector


class Layout(BaseModel):
    rotation: Rotation = 0                        # the input was turned this many degrees counter-clockwise;
                                                  # it was rotated back before analysis
    osd_confidence: float | None = None
    size: tuple[int, int]                         # (width, height) of the analysed image (after rotation)
    zones: list[Zone]
    timings_ms: dict[str, int]
    warnings: list[str] = []


def _cfg() -> dict:
    return get_settings().section("layout")


def layout_enabled() -> bool:
    return bool(_cfg().get("enabled", False))


# --- CLIP ---------------------------------------------------------------------------------------------

class ClipBackend(Protocol):
    name: str

    def encode_images(self, imgs: list[Image.Image]) -> np.ndarray: ...   # (n, d), L2-normalised

    def encode_texts(self, texts: list[str]) -> np.ndarray: ...           # (n, d), L2-normalised


class OpenClipBackend:
    """open_clip model on CPU. Imports torch lazily so the rest of the app never pays for it."""

    def __init__(self, model: str, pretrained: str, *, cache_dir: str | None, threads: int | None,
                 batch_size: int) -> None:
        import open_clip
        import torch

        if threads:
            torch.set_num_threads(threads)
        t0 = time.perf_counter()
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model, pretrained=pretrained, cache_dir=cache_dir, device="cpu")
        self._model.eval()
        self._tokenizer = open_clip.get_tokenizer(model, cache_dir=cache_dir)
        self._torch = torch
        self._batch = max(1, batch_size)
        self.name = f"{model}/{pretrained}"
        self.load_ms = int((time.perf_counter() - t0) * 1000)
        self._lock = threading.Lock()      # one encode at a time (several async tasks call it from threads)
        log.info("CLIP %s loaded in %d ms", self.name, self.load_ms)

    def _norm(self, t: Any) -> np.ndarray:
        t = t / t.norm(dim=-1, keepdim=True)
        return t.float().cpu().numpy()

    def encode_images(self, imgs: list[Image.Image]) -> np.ndarray:
        out = []
        with self._lock, self._torch.inference_mode():
            for i in range(0, len(imgs), self._batch):
                batch = self._torch.stack([self._preprocess(flatten(im).convert("RGB"))
                                           for im in imgs[i:i + self._batch]])
                out.append(self._norm(self._model.encode_image(batch)))
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        with self._lock, self._torch.inference_mode():
            return self._norm(self._model.encode_text(self._tokenizer(texts)))


_clip_lock = threading.Lock()
_label_vectors: dict[tuple[int, tuple[str, ...]], np.ndarray] = {}


@lru_cache(maxsize=1)
def _load_clip(model: str, pretrained: str, cache_dir: str | None, threads: int | None,
               batch_size: int) -> ClipBackend:
    return OpenClipBackend(model, pretrained, cache_dir=cache_dir, threads=threads, batch_size=batch_size)


def get_clip() -> ClipBackend:
    """The CLIP model of this process, loaded on first use (≈ 6 s once downloaded). The first run ever
    downloads it (≈ 1.5 GB) into the Hugging Face cache, or `layout.clip_cache_dir` when set."""
    cfg = _cfg()
    if not cfg.get("clip_model"):
        raise ConfigError("layout.clip_model is not set in config.yaml")
    with _clip_lock:
        return _load_clip(str(cfg["clip_model"]), str(cfg.get("clip_pretrained") or ""),
                          cfg.get("clip_cache_dir"), cfg.get("clip_threads"), int(cfg.get("clip_batch_size", 8)))


def clip_loaded() -> bool:
    return _load_clip.cache_info().currsize > 0


def clip_image_vectors(imgs: list[Image.Image]) -> list[list[float]]:
    """Normalised CLIP image vectors (cosine similarity = dot product)."""
    if not imgs:
        return []
    return get_clip().encode_images(imgs).tolist()


def clip_text_vectors(texts: list[str]) -> list[list[float]]:
    """Normalised CLIP text vectors. Keep texts short: SigLIP 2 reads 64 tokens at most (a caption, not
    a full description)."""
    if not texts:
        return []
    return get_clip().encode_texts(texts).tolist()


def image_text_similarity(img: Image.Image, texts: list[str]) -> list[float]:
    """Cosine similarity between one image and each text (French works: the model is multilingual).
    Raw scores, comparable between texts for the same image; the acceptance threshold is
    `layout.clip_verify_threshold` (calibrated in P2-T03)."""
    if not texts:
        return []
    clip = get_clip()
    iv = clip.encode_images([img])
    tv = clip.encode_texts(texts)
    return (iv @ tv.T)[0].astype(float).tolist()


def _labels() -> tuple[list[str], list[str]]:
    labels: dict = _cfg().get("zone_labels") or {}
    unknown = set(labels) - set(ZONE_KINDS)
    if unknown or "texte" not in labels:
        raise ConfigError(f"layout.zone_labels: keys must be among {ZONE_KINDS} and include 'texte' "
                          f"(unknown: {sorted(unknown)})")
    return list(labels), [str(v) for v in labels.values()]


def _label_matrix(clip: ClipBackend, prompts: list[str]) -> np.ndarray:
    key = (id(clip), tuple(prompts))
    if key not in _label_vectors:
        _label_vectors[key] = clip.encode_texts(prompts)
    return _label_vectors[key]


def class_scores(vectors: np.ndarray) -> list[dict[str, float]]:
    """Image vectors (n, d) → per-zone scores over layout.zone_labels (softmax of scale × cosine)."""
    if len(vectors) == 0:
        return []
    kinds, prompts = _labels()
    scale = float(_cfg().get("clip_logit_scale", 100.0))
    logits = scale * (vectors @ _label_matrix(get_clip(), prompts).T)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return [{k: float(p) for k, p in zip(kinds, row)} for row in probs]


def _decide(scores: dict[str, float]) -> tuple[str, float, bool]:
    best = max(scores, key=scores.__getitem__)
    if scores[best] < float(_cfg().get("clip_min_score", 0.0)):
        return "texte", scores[best], True
    return best, scores[best], False


class ZoneClass(BaseModel):
    kind: ZoneKind
    score: float
    scores: dict[str, float]
    below_min_score: bool


def classify_zone(img: Image.Image) -> ZoneClass:
    """CLIP class of one zone image, with the score of every class."""
    scores = class_scores(get_clip().encode_images([img]))[0]
    kind, score, low = _decide(scores)
    return ZoneClass(kind=kind, score=score, scores=scores, below_min_score=low)  # type: ignore[arg-type]


# --- geometry -----------------------------------------------------------------------------------------

def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a: BBox, b: BBox) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _gap(a: BBox, b: BBox) -> float:
    """Distance between two rectangles (0 when they touch or overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy)


def _crop(img: Image.Image, b: BBox, pad: int) -> Image.Image:
    w, h = img.size
    box = (max(0, int(b[0]) - pad), max(0, int(b[1]) - pad), min(w, int(round(b[2])) + pad),
           min(h, int(round(b[3])) + pad))
    return img.crop(box)


def rotate_bbox(b: BBox, rotation: int, size: tuple[int, int]) -> BBox:
    """A bbox of the original image → the same region in the image rotated back by `rotation`
    (`img.rotate(-rotation, expand=True)`, i.e. turned `rotation` degrees clockwise). `size` = original size."""
    w, h = size
    x0, y0, x1, y1 = b
    if rotation == 90:
        return (h - y1, x0, h - y0, x1)
    if rotation == 180:
        return (w - x1, h - y1, w - x0, h - y0)
    if rotation == 270:
        return (y0, w - x1, y1, w - x0)
    return b


# --- Tesseract ----------------------------------------------------------------------------------------

def _pytesseract():
    import pytesseract

    cmd = _cfg().get("tesseract_cmd")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = str(cmd)
    return pytesseract


def tesseract_osd(img: Image.Image) -> tuple[int, float]:
    """(rotation, confidence): the image was turned `rotation` degrees counter-clockwise (0/90/180/270).
    Raises pytesseract.TesseractError when there is too little text."""
    pt = _pytesseract()
    out = pt.image_to_osd(img, output_type=pt.Output.DICT,
                          timeout=int(_cfg().get("tesseract_timeout_s", 120)))
    return int(out["rotate"]) % 360, float(out["orientation_conf"])


def tesseract_data(img: Image.Image) -> dict[str, list]:
    """`image_to_data` as a dict of columns (level, block_num, par_num, line_num, left, top, width,
    height, conf, text)."""
    cfg = _cfg()
    pt = _pytesseract()
    return pt.image_to_data(img, lang=str(cfg.get("tesseract_lang", "fra+eng")),
                            config=f"--psm {int(cfg.get('tesseract_psm', 3))}",
                            output_type=pt.Output.DICT, timeout=int(cfg.get("tesseract_timeout_s", 120)))


class _Raw(BaseModel):
    bbox: BBox
    graphic: bool
    lines: list[OcrLine] = []


def zones_from_tesseract(data: dict[str, list], size: tuple[int, int]) -> list[_Raw]:
    """Tesseract blocks → raw zones (no class yet).
    - a block without words is a graphic region (picture, diagram, frame);
    - graphic regions closer than graphic_merge_gap_ratio × height are merged; regions covering more
      than max_graphic_page_ratio of the image (page frame) are dropped;
    - a text block lying (≥ contained_ratio of its area) inside a graphic region joins it, with its lines;
    - every other text block is its own zone; zones below min_zone_area_ratio are dropped."""
    cfg = _cfg()
    w, h = size
    page_area = max(1.0, float(w * h))
    blocks: dict[int, BBox] = {}
    words: dict[int, int] = {}
    line_words: dict[tuple[int, int, int], list[tuple[str, float, BBox]]] = {}
    for i, level in enumerate(data.get("level", [])):
        b = (float(data["left"][i]), float(data["top"][i]),
             float(data["left"][i] + data["width"][i]), float(data["top"][i] + data["height"][i]))
        block = int(data["block_num"][i])
        if level == 2:
            blocks[block] = b
        elif level == 5:
            text = str(data["text"][i] or "").strip()
            if not text:
                continue
            words[block] = words.get(block, 0) + 1
            key = (block, int(data["par_num"][i]), int(data["line_num"][i]))
            line_words.setdefault(key, []).append((text, float(data["conf"][i]), b))

    lines_by_block: dict[int, list[OcrLine]] = {}
    for (block, _, _), ws in sorted(line_words.items()):
        confs = [c for _, c, _ in ws if c >= 0]
        bbox = ws[0][2]
        for _, _, wb in ws[1:]:
            bbox = _union(bbox, wb)
        lines_by_block.setdefault(block, []).append(OcrLine(
            text=" ".join(t for t, _, _ in ws), confidence=(sum(confs) / len(confs) / 100) if confs else 0.0,
            bbox=bbox))

    graphics = [b for n, b in blocks.items()
                if not words.get(n) and _area(b) / page_area <= float(cfg.get("max_graphic_page_ratio", 0.9))]
    gap = float(cfg.get("graphic_merge_gap_ratio", 0.0)) * h
    merged = True
    while merged:                                    # merge until stable (few regions per page)
        merged = False
        for i in range(len(graphics)):
            for j in range(i + 1, len(graphics)):
                if _gap(graphics[i], graphics[j]) <= gap:
                    graphics[i] = _union(graphics[i], graphics.pop(j))
                    merged = True
                    break
            if merged:
                break

    zones = [_Raw(bbox=g, graphic=True) for g in graphics]
    contained = float(cfg.get("contained_ratio", 0.8))
    for n in sorted(blocks):
        if not words.get(n):
            continue
        b = blocks[n]
        host = max(zones[:len(graphics)], key=lambda z: _inter(b, z.bbox), default=None)
        if host is not None and _inter(b, host.bbox) >= contained * max(_area(b), 1.0):
            host.lines.extend(lines_by_block.get(n, []))
        else:
            zones.append(_Raw(bbox=b, graphic=False, lines=lines_by_block.get(n, [])))
    min_ratio = float(cfg.get("min_zone_area_ratio", 0.0))
    return [z for z in zones if _area(z.bbox) / page_area >= min_ratio]


# --- zones --------------------------------------------------------------------------------------------

def _finish_zones(img: Image.Image, raws: list[tuple[BBox, str, list[OcrLine]]], *,
                  out_dir: str | Path | None, fallback_lines: list[OcrLine] | None,
                  timings: dict[str, int]) -> list[Zone]:
    """Crop, classify with CLIP, apply the handwriting fallback and save the crops."""
    cfg = _cfg()
    pad = int(cfg.get("crop_padding_px", 0))
    crops = [_crop(img, b, pad) for b, _, _ in raws]
    loaded = clip_loaded()
    t0 = time.perf_counter()
    clip = get_clip()
    if not loaded:
        timings["clip_load"] = int((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    vectors = clip.encode_images(crops) if crops else np.zeros((0, 0))
    scores = class_scores(vectors)
    timings["clip"] = int((time.perf_counter() - t0) * 1000)
    metrics.record("layout.clip", model=clip.name, duration_ms=timings["clip"])

    min_conf = float(cfg.get("min_word_conf", 60)) / 100
    min_lines = int(cfg.get("handwriting_min_lines", 2))
    crop_kinds = set(cfg.get("crop_kinds") or [])
    folder = Path(out_dir) if out_dir is not None else None
    zones: list[Zone] = []
    for i, ((bbox, source, lines), crop, vec, sc) in enumerate(zip(raws, crops, vectors, scores)):
        kind, score, low = _decide(sc)
        lines_from: str | None = "tesseract" if lines else None
        if kind == "manuscrit" and fallback_lines and sum(l.confidence >= min_conf for l in lines) < min_lines:
            inside = [l for l in fallback_lines
                      if bbox[0] <= (l.bbox[0] + l.bbox[2]) / 2 <= bbox[2]
                      and bbox[1] <= (l.bbox[1] + l.bbox[3]) / 2 <= bbox[3]]
            if inside:
                lines, lines_from = inside, "ocr_v2"
        crop_path = None
        if folder is not None and kind in crop_kinds:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"zone_{i:02d}_{kind}.png"
            crop.save(path)
            crop_path = str(path)
        zones.append(Zone(kind=kind, bbox=bbox, score=score, scores=sc, below_min_score=low,  # type: ignore[arg-type]
                          source=source, lines=lines, lines_from=lines_from, crop_path=crop_path,  # type: ignore[arg-type]
                          vector=[float(v) for v in vec]))
    return zones


def classify_regions(img: Image.Image, boxes: list[BBox], *, out_dir: str | Path | None = None) -> list[Zone]:
    """Legacy text_layer mode: CLIP classifies regions found elsewhere (pdfplumber drawings, P1-T13), in
    pixels of `img` (the rendered page). No Tesseract. Same zones, crops and vectors as analyze_layout."""
    img = flatten(img)
    timings: dict[str, int] = {}
    return _finish_zones(img, [(tuple(map(float, b)), "given", []) for b in boxes],  # type: ignore[misc]
                         out_dir=out_dir, fallback_lines=None, timings=timings)


def analyze_layout(img: Image.Image, *, osd: bool = False, out_dir: str | Path | None = None,
                   fallback_lines: list[OcrLine] | None = None) -> Layout:
    """Layout of a **photo, scanned page, or any PDF page in models mode** (decision 007): Tesseract zones +
    lines, then CLIP class, score and vector.

    - In the legacy text_layer mode, digital PDF pages do not come here: their figure zones come from the
      pdfplumber drawings (P1-T13) and `classify_regions` classifies them.
    - `osd=True` for photos only: Tesseract OSD finds the orientation and the image is rotated back
      before the analysis (`Layout.rotation`). Scanned PDF pages keep their page orientation (`osd=False`).
    - `fallback_lines`: OCR v2 lines (P1-T08) of the same input image, used for "manuscrit" zones where
      Tesseract found fewer than handwriting_min_lines reliable lines. Their bboxes are rotated with the image.
    - `out_dir`: figure / formula / table zones are saved there as PNG (`Zone.crop_path`).
    - Does not look at `layout.enabled` (the dev UI forces it); pipelines call analyze_layout_if_enabled.
    Synchronous CPU work (seconds): run it in the CPU pool or a job task, never in an event loop.
    """
    t_start = time.perf_counter()
    timings: dict[str, int] = {}
    warnings: list[str] = []
    img = flatten(img)
    original_size = img.size
    rotation, osd_conf = 0, None
    if osd:
        import pytesseract

        t0 = time.perf_counter()
        try:
            rot, osd_conf = tesseract_osd(img)
            if rot and osd_conf >= float(_cfg().get("osd_min_confidence", 0.0)):
                rotation = rot
                img = img.rotate(-rotation, expand=True)
            elif rot:
                warnings.append(f"OSD: rotation {rot}° ignorée (confiance {osd_conf:.1f})")
        except pytesseract.TesseractError as e:
            warnings.append(f"OSD impossible ({str(e).strip()[:80]}) : pas de rotation")
        timings["osd"] = int((time.perf_counter() - t0) * 1000)
        metrics.record("layout.osd", model="tesseract", duration_ms=timings["osd"])

    t0 = time.perf_counter()
    raws = zones_from_tesseract(tesseract_data(img), img.size)
    timings["tesseract"] = int((time.perf_counter() - t0) * 1000)
    metrics.record("layout.tesseract", model="tesseract", duration_ms=timings["tesseract"])

    if fallback_lines and rotation:
        fallback_lines = [l.model_copy(update={"bbox": rotate_bbox(l.bbox, rotation, original_size)})
                          for l in fallback_lines]
    raws.sort(key=lambda r: (r.bbox[1], r.bbox[0]))           # top → bottom (crop file numbers follow)
    zones = _finish_zones(
        img, [(r.bbox, "tesseract_graphic" if r.graphic else "tesseract_text", r.lines) for r in raws],
        out_dir=out_dir, fallback_lines=fallback_lines, timings=timings)
    timings["total"] = int((time.perf_counter() - t_start) * 1000)
    return Layout(rotation=rotation, osd_confidence=osd_conf, size=img.size, zones=zones,  # type: ignore[arg-type]
                  timings_ms=timings, warnings=warnings)


def analyze_layout_if_enabled(img: Image.Image, **kwargs: Any) -> Layout | None:
    """Pipelines (P1-T15, P1-T16, P1-T27) call this: None when layout.enabled is false (no Tesseract, no CLIP)."""
    if not layout_enabled():
        return None
    return analyze_layout(img, **kwargs)
