"""P1-T07: image encoding helper (no API calls)."""

import base64
import io
import os

import pytest
from PIL import Image, ImageDraw, ImageOps

from assistant.core.config import get_settings
from assistant.core.providers.images import ImageEncodingError, encode_image, image_hash, to_data_url

MAX_BYTES = 180_000


def _text_image(size: tuple[int, int] = (1000, 400)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    for n, line in enumerate(["Chapitre 2 : la photosynthèse", "6CO2 + 6H2O → C6H12O6 + 6O2",
                              "L’énergie « lumineuse » est captée."]):
        draw.text((20, 30 + n * 60), line, fill="black")
    return img


def _noise_image(size: tuple[int, int]) -> Image.Image:
    return Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3))


def _decode(url: str) -> tuple[str, Image.Image]:
    header, b64 = url.split(",", 1)
    img = Image.open(io.BytesIO(base64.b64decode(b64, validate=True)))
    img.load()
    return header, img


def test_text_image_stays_png() -> None:
    url = to_data_url(_text_image(), max_bytes=MAX_BYTES, max_side=2048)
    assert url.startswith("data:image/png;base64,")
    assert len(url) <= MAX_BYTES
    header, out = _decode(url)
    assert out.format == "PNG" and out.size == (1000, 400)


def test_noisy_image_switches_to_jpeg() -> None:
    url = to_data_url(_noise_image((1200, 900)), max_bytes=MAX_BYTES, max_side=2048)
    assert url.startswith("data:image/jpeg;base64,")
    assert len(url) <= MAX_BYTES
    assert _decode(url)[1].format == "JPEG"


def test_large_image_is_downscaled_to_max_side() -> None:
    img = Image.new("RGB", (4000, 3000), "white")
    url = to_data_url(img, max_bytes=MAX_BYTES, max_side=2048)
    out = _decode(url)[1]
    assert max(out.size) <= 2048
    assert out.size == (2048, 1536)


def test_large_noisy_image_downscaled_until_it_fits() -> None:
    url = to_data_url(_noise_image((4000, 3000)), max_bytes=MAX_BYTES, max_side=2048)
    assert len(url) <= MAX_BYTES
    out = _decode(url)[1]
    assert max(out.size) < 2048
    assert abs(out.size[0] / out.size[1] - 4 / 3) < 0.01


@pytest.mark.parametrize("mode", ["RGBA", "P", "CMYK", "L", "LA", "1", "I;16"])
def test_modes(mode: str) -> None:
    img = _text_image((600, 300)).convert(mode)
    url = to_data_url(img, max_bytes=MAX_BYTES, max_side=2048)
    assert len(url) <= MAX_BYTES
    out = _decode(url)[1]
    assert out.mode in ("RGB", "L")
    assert out.size == (600, 300)


def test_noisy_rgba_to_jpeg() -> None:
    rgba = Image.frombytes("RGBA", (1000, 800), os.urandom(1000 * 800 * 4))
    url = to_data_url(rgba, max_bytes=MAX_BYTES, max_side=2048)
    assert url.startswith("data:image/jpeg;base64,")
    assert _decode(url)[1].mode == "RGB"


def test_transparency_becomes_white() -> None:
    img = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    img.putpixel((10, 10), (255, 0, 0, 255))
    out = _decode(to_data_url(img, max_bytes=MAX_BYTES, max_side=2048))[1]
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((10, 10)) == (255, 0, 0)


def test_palette_with_transparency_becomes_white() -> None:
    img = Image.new("P", (40, 40), 0)
    img.putpalette([0, 0, 0, 200, 0, 0] + [0] * 762)
    img.putpixel((5, 5), 1)
    img.info["transparency"] = 0
    out = _decode(to_data_url(img, max_bytes=MAX_BYTES, max_side=2048))[1]
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((5, 5)) == (200, 0, 0)


def test_defaults_come_from_config() -> None:
    cfg = get_settings().section("images")
    url = to_data_url(Image.new("RGB", (4000, 3000), "white"))
    assert max(_decode(url)[1].size) == cfg["max_side_px"]
    assert len(to_data_url(_noise_image((1500, 1000)))) <= cfg["max_inline_bytes"]


def test_encode_image_details() -> None:
    png = encode_image(_text_image(), max_bytes=MAX_BYTES, max_side=2048)
    assert (png.format, png.quality, png.size, png.original_size) == ("png", None, (1000, 400), (1000, 400))
    jpg = encode_image(_noise_image((1200, 900)), max_bytes=MAX_BYTES, max_side=800)
    assert jpg.format == "jpeg" and jpg.quality in get_settings().section("images")["jpeg_qualities"]
    assert max(jpg.size) <= 800 and jpg.original_size == (1200, 900)
    assert _decode(jpg.url)[1].size == jpg.size


def test_impossible_max_bytes_raises() -> None:
    with pytest.raises(ImageEncodingError, match="does not fit in 100 bytes"):
        to_data_url(_noise_image((800, 600)), max_bytes=100, max_side=2048)


def test_original_image_not_modified() -> None:
    img = _noise_image((3000, 2000)).convert("RGBA")
    img.info["comment"] = "x"
    before = (img.mode, img.size, img.tobytes(), dict(img.info))
    to_data_url(img, max_bytes=MAX_BYTES, max_side=1024)
    assert (img.mode, img.size, img.tobytes(), dict(img.info)) == before


def test_image_hash() -> None:
    a = _text_image()
    same = _text_image()
    assert image_hash(a) == image_hash(same)
    other = a.copy()
    other.putpixel((999, 399), (0, 0, 0))
    assert image_hash(a) != image_hash(other)
    assert len(image_hash(a)) == 64


def test_image_hash_ignores_metadata() -> None:
    a = _text_image()
    b = a.copy()
    b.info["icc_profile"] = ImageOps.grayscale(a).tobytes()[:128]
    b.info["dpi"] = (300, 300)
    assert image_hash(a) == image_hash(b)
