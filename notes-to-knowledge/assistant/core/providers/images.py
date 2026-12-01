"""Image encoding for APIs (P1-T07).

Every image sent to an API goes through `to_data_url()`: several NVIDIA endpoints only accept inline
base64 images up to a size limit. Cache keys use `image_hash()` instead of the image bytes.
"""

import base64
import hashlib
import io
import logging
from dataclasses import dataclass
from typing import Literal

from PIL import Image

from assistant.core.config import get_settings

log = logging.getLogger(__name__)

_WHITE = (255, 255, 255)
_ALPHA_MODES = {"RGBA", "LA", "PA", "RGBa", "La"}


class ImageEncodingError(ValueError):
    """No encoding of the image fits within max_bytes above the minimum size."""


def flatten(img: Image.Image) -> Image.Image:
    """Return a new RGB or L image: transparency is composited onto white, other modes converted."""
    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")
    if img.mode in _ALPHA_MODES:
        rgba = img.convert("RGBA")
        out = Image.new("RGB", rgba.size, _WHITE)
        out.paste(rgba, mask=rgba.getchannel("A"))
        return out
    if img.mode in ("L", "RGB"):
        return img.copy()
    if img.mode in ("1", "I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        return img.convert("L") if img.mode == "1" else _to_l_8bit(img)
    return img.convert("RGB")  # P without transparency, CMYK, YCbCr, LAB, HSV


def _to_l_8bit(img: Image.Image) -> Image.Image:
    """16-bit / 32-bit grayscale → 8-bit L, stretched to the image's own range."""
    img = img.convert("I") if img.mode != "F" else img
    lo, hi = img.getextrema()
    if hi <= lo:
        return Image.new("L", img.size, 0 if hi <= 0 else 255)
    scale = 255.0 / (hi - lo)
    return img.point(lambda v: (v - lo) * scale).convert("L")  # type: ignore[arg-type, operator]


def _resize(img: Image.Image, side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= side:
        return img
    ratio = side / max(w, h)
    return img.resize((max(1, round(w * ratio)), max(1, round(h * ratio))), Image.Resampling.LANCZOS)


def _data_url(img: Image.Image, fmt: str, **params: object) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **params)
    mime = "png" if fmt == "PNG" else "jpeg"
    return f"data:image/{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


@dataclass(frozen=True)
class EncodedImage:
    url: str                     # data:image/png|jpeg;base64,...
    format: Literal["png", "jpeg"]
    quality: int | None          # JPEG quality, None for PNG
    size: tuple[int, int]        # encoded width, height
    original_size: tuple[int, int]


def to_data_url(img: Image.Image, *, max_bytes: int | None = None, max_side: int | None = None) -> str:
    """Resize so the longest side ≤ max_side; try PNG (text stays sharp); if too big, JPEG at each
    configured quality (90 → 50); if still too big, downscale by `downscale_factor` and retry.
    `max_bytes` bounds the whole data URL. None → value from config.yaml `images:`.
    The input image is never modified. Raises ImageEncodingError below `min_side_px`."""
    return encode_image(img, max_bytes=max_bytes, max_side=max_side).url


def encode_image(img: Image.Image, *, max_bytes: int | None = None, max_side: int | None = None) -> EncodedImage:
    """Same as to_data_url(), with the chosen format, JPEG quality and size (for the dev UI and logs)."""
    cfg = get_settings().section("images")
    max_bytes = max_bytes if max_bytes is not None else int(cfg["max_inline_bytes"])
    max_side = max_side if max_side is not None else int(cfg["max_side_px"])
    qualities = [int(q) for q in cfg["jpeg_qualities"]]
    factor = float(cfg["downscale_factor"])
    min_side = int(cfg["min_side_px"])
    if not 0 < factor < 1:
        raise ValueError(f"images.downscale_factor must be between 0 and 1, got {factor}")

    flat = flatten(img)
    side = min(max_side, max(flat.size))
    smallest = side
    while side >= min(min_side, max(flat.size)):
        current = _resize(flat, side)
        smallest = max(current.size)
        url = _data_url(current, "PNG", optimize=True)
        if len(url) <= max_bytes:
            return EncodedImage(url, "png", None, current.size, img.size)
        for quality in qualities:
            url = _data_url(current, "JPEG", quality=quality, optimize=True)
            if len(url) <= max_bytes:
                log.debug("image %sx%s → JPEG q%d %sx%s", *img.size, quality, *current.size)
                return EncodedImage(url, "jpeg", quality, current.size, img.size)
        side = int(side * factor)
    raise ImageEncodingError(
        f"Image {img.size[0]}x{img.size[1]} does not fit in {max_bytes} bytes as a data URL, even at "
        f"{smallest}px on its longest side with JPEG quality {min(qualities)} "
        f"(images.min_side_px = {min_side})."
    )


def image_hash(img: Image.Image) -> str:
    """sha256 of the image's PNG bytes, without metadata (ICC, text, dpi): same pixels and mode → same hash."""
    clean = img.copy()
    clean.info = {"transparency": img.info["transparency"]} if "transparency" in img.info else {}
    buf = io.BytesIO()
    clean.save(buf, format="PNG", compress_level=6)
    return hashlib.sha256(buf.getvalue()).hexdigest()
