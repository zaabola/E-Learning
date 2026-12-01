"""OCR providers (P1-T08): NVIDIA nemotron-ocr (API) and RapidOCR (local CPU).

`ocr_nvidia` is the main OCR: it gives positions and serves as the check of the vision transcription
(decision 001). It confuses O and 0 in formulas, so it is never the source of formula text.
`ocr_local` is the fallback and counts words for the missed-text detector (P1-T12).
"""

import asyncio
import logging
import statistics
import time
from functools import lru_cache
from typing import Any

from PIL import Image
from pydantic import BaseModel

from assistant.core.config import ConfigError, ModelCfg, get_settings
from assistant.core.providers.base import ProviderError, http_client, with_fallbacks, with_retries
from assistant.core.providers.images import flatten, image_hash, to_data_url
from assistant.core.runtime import limiter, metrics
from assistant.core.runtime.cache import cached_call

log = logging.getLogger(__name__)

VERSION = "v1"   # bump when the request or the parsing changes

BBox = tuple[float, float, float, float]


class OcrLine(BaseModel):
    text: str
    confidence: float
    bbox: BBox                               # (x0, y0, x1, y1) in pixels of the input image


class OcrResult(BaseModel):
    lines: list[OcrLine] = []
    model: str | None = None                 # model that answered ("rapidocr" for the local engine)
    cached: bool = False                     # served from the call cache (no request)

    @property
    def text(self) -> str:
        """Lines sorted top → bottom, then left → right within a row, joined with newlines."""
        return "\n".join(line.text for row in sort_rows(self.lines) for line in row)

    @property
    def mean_confidence(self) -> float:
        return statistics.fmean(l.confidence for l in self.lines) if self.lines else 0.0


def sort_rows(lines: list[OcrLine]) -> list[list[OcrLine]]:
    """Group lines into rows (vertical centres closer than `ocr.same_line_tolerance` × median height),
    rows top → bottom, lines left → right."""
    if not lines:
        return []
    tol = float(get_settings().section("ocr").get("same_line_tolerance", 0.5))
    height = statistics.median(max(l.bbox[3] - l.bbox[1], 1.0) for l in lines)
    rows: list[list[OcrLine]] = []
    centre: float | None = None
    for line in sorted(lines, key=lambda l: (l.bbox[1] + l.bbox[3]) / 2):
        c = (line.bbox[1] + line.bbox[3]) / 2
        if centre is not None and c - centre <= tol * height:
            rows[-1].append(line)
            centre = statistics.fmean((l.bbox[1] + l.bbox[3]) / 2 for l in rows[-1])
        else:
            rows.append([line])
            centre = c
    return [sorted(row, key=lambda l: l.bbox[0]) for row in rows]


# --- NVIDIA -------------------------------------------------------------------------------------------

def _endpoint(cfg: ModelCfg, model_id: str) -> str:
    endpoint = cfg.endpoint if model_id == cfg.id else cfg.fallback_endpoints.get(model_id)
    if not endpoint:
        raise ConfigError(f"No endpoint configured for OCR model '{model_id}' (models.ocr.fallback_endpoints)")
    return endpoint


def _parse_detections(data: Any) -> list[dict]:
    """NVIDIA response → [{"text", "confidence", "points": [[x, y] × 4] normalized 0..1}] (JSON for the cache)."""
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ProviderError(f"Unexpected OCR response: {str(data)[:300]}")
    out: list[dict] = []
    for item in data["data"][:1]:              # one input image → one item
        for det in item.get("text_detections") or []:
            try:
                pred = det["text_prediction"]
                points = [[float(p["x"]), float(p["y"])] for p in det["bounding_box"]["points"]]
                out.append({"text": str(pred["text"]), "confidence": float(pred["confidence"]), "points": points})
            except (KeyError, TypeError, ValueError) as e:
                raise ProviderError(f"Unexpected OCR detection: {str(det)[:300]}") from e
    return out


def _to_lines(detections: list[dict], size: tuple[int, int]) -> list[OcrLine]:
    w, h = size
    lines = []
    for d in detections:
        if not d["text"].strip() or not d["points"]:
            continue
        xs = [min(max(x, 0.0), 1.0) * w for x, _ in d["points"]]
        ys = [min(max(y, 0.0), 1.0) * h for _, y in d["points"]]
        lines.append(OcrLine(text=d["text"], confidence=d["confidence"], bbox=(min(xs), min(ys), max(xs), max(ys))))
    return lines


async def ocr_nvidia(img: Image.Image, *, job_id: str | None = None) -> OcrResult:
    """POST {ai_base_url}/{endpoint} with the image as a data URL (P1-T07). One detection may cover several
    visual lines; it is kept as is. Cached by image hash + model + encoding settings + VERSION."""
    s = get_settings()
    cfg = s.model("ocr")
    images_cfg = s.section("images")
    max_side, max_bytes = int(images_cfg["max_side_px"]), int(images_cfg["max_inline_bytes"])
    base_url = s.section("nvidia")["ai_base_url"].rstrip("/")
    payload = {"image": await asyncio.to_thread(image_hash, img),
               "max_side_px": max_side, "max_inline_bytes": max_bytes}
    ran = False

    async def request() -> dict:
        nonlocal ran
        ran = True
        data_url = await asyncio.to_thread(to_data_url, img, max_bytes=max_bytes, max_side=max_side)
        body = {"input": [{"type": "image_url", "url": data_url}]}

        async def call(model_id: str) -> list[dict]:
            url = f"{base_url}/{_endpoint(cfg, model_id)}"

            async def attempt() -> list[dict]:
                async with limiter.slot("ocr"):
                    t0 = time.perf_counter()
                    resp = await http_client().post(url, json=body)
                    resp.raise_for_status()
                metrics.record("ocr.request", model=model_id, job_id=job_id,
                               duration_ms=int((time.perf_counter() - t0) * 1000))
                return _parse_detections(resp.json())

            return await with_retries(attempt, stage="ocr.request", model=model_id)

        detections, model_id = await with_fallbacks("ocr", call)
        return {"model": model_id, "detections": detections}

    value = await cached_call("ocr", cfg.id, VERSION, payload, request, job_id=job_id)
    return OcrResult(lines=_to_lines(value["detections"], img.size), model=value["model"], cached=not ran)


# --- Local (RapidOCR) ---------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _rapid_engine():
    """One RapidOCR engine per process (loading the ONNX models takes ~1-3 s). Imported lazily."""
    from rapidocr import RapidOCR

    score = float(get_settings().section("ocr").get("local_text_score", 0.5))
    return RapidOCR(params={"Global.log_level": "warning", "Global.text_score": score})


def ocr_local(img: Image.Image) -> OcrResult:
    """RapidOCR on CPU (synchronous). Default models are tuned for Chinese + English: Latin text is
    detected well, French accents may be lost. Good for word counts and as a last-resort fallback."""
    t0 = time.perf_counter()
    out = _rapid_engine()(flatten(img))
    lines: list[OcrLine] = []
    if out.boxes is not None and out.txts:
        for box, text, score in zip(out.boxes, out.txts, out.scores or ()):
            if not str(text).strip():
                continue
            xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
            lines.append(OcrLine(text=str(text), confidence=float(score), bbox=(min(xs), min(ys), max(xs), max(ys))))
    metrics.record("ocr.local", model="rapidocr", duration_ms=int((time.perf_counter() - t0) * 1000))
    return OcrResult(lines=lines, model="rapidocr")
