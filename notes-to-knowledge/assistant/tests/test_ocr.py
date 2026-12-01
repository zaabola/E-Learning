"""P1-T08: OCR providers. NVIDIA calls use a fake HTTP client (no network), except the live test."""

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

from assistant.core.config import get_settings
from assistant.core.providers import ocr
from assistant.core.providers.base import ProviderError
from assistant.core.providers.ocr import OcrLine, OcrResult, ocr_local, ocr_nvidia

V2_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v2"
V1_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v1"


def _det(text: str, conf: float, x0: float, y0: float, x1: float, y1: float) -> dict:
    return {"text_prediction": {"text": text, "confidence": conf},
            "bounding_box": {"points": [{"x": x0, "y": y0}, {"x": x1, "y": y0},
                                        {"x": x1, "y": y1}, {"x": x0, "y": y1}]}}


def _body(*dets: dict) -> dict:
    return {"data": [{"index": 0, "text_detections": list(dets)}]}


class FakeHttp:
    def __init__(self, script):
        self.script = list(script)   # items: (expected_url, status, json body)
        self.calls: list[dict] = []

    async def post(self, url, json):
        self.calls.append({"url": url, "json": json})
        expected, status, body = self.script.pop(0)
        assert url == expected
        resp = httpx.Response(status, json=body, request=httpx.Request("POST", url))
        return resp


@pytest.fixture
def fake_http(monkeypatch):
    def install(*script):
        client = FakeHttp(script)
        monkeypatch.setattr(ocr, "http_client", lambda: client)
        return client
    return install


def _img(size=(1000, 400)) -> Image.Image:
    return Image.new("RGB", size, "white")


async def test_points_to_pixels_and_sorting(fake_http):
    # Two detections on the same row given right-then-left, a second row above them in the list.
    http = fake_http((V2_URL, 200, _body(
        _det("droite", 0.9, 0.6, 0.11, 0.9, 0.2),
        _det("gauche", 0.8, 0.1, 0.1, 0.4, 0.2),
        _det("Ligne deux", 0.7, 0.1, 0.5, 0.5, 0.6),
    )))
    res = await ocr_nvidia(_img())
    assert res.model == "nvidia/nemotron-ocr-v2" and res.cached is False
    by_text = {l.text: l for l in res.lines}
    assert by_text["gauche"].bbox == pytest.approx((100, 40, 400, 80))
    assert by_text["Ligne deux"].bbox == pytest.approx((100, 200, 500, 240))
    assert res.text == "gauche\ndroite\nLigne deux"
    assert res.mean_confidence == pytest.approx(0.8)
    sent = http.calls[0]["json"]["input"][0]
    assert sent["type"] == "image_url" and sent["url"].startswith("data:image/png;base64,")


async def test_multiline_detection_kept_as_is(fake_http):
    fake_http((V2_URL, 200, _body(_det("Titre\nSous-titre", 0.95, 0.1, 0.1, 0.5, 0.4))))
    res = await ocr_nvidia(_img())
    assert [l.text for l in res.lines] == ["Titre\nSous-titre"]


async def test_empty_response(fake_http):
    fake_http((V2_URL, 200, {"data": [{"index": 0, "text_detections": []}]}))
    res = await ocr_nvidia(_img())
    assert res.lines == [] and res.text == "" and res.mean_confidence == 0.0


async def test_malformed_response_raises(fake_http):
    fake_http((V2_URL, 200, {"unexpected": True}))
    with pytest.raises(ProviderError):
        await ocr_nvidia(_img())


async def test_fallback_to_v1(fake_http):
    http = fake_http((V2_URL, 404, {"detail": "not found"}),
                     (V1_URL, 200, _body(_det("ZEBRA-42", 0.99, 0.1, 0.1, 0.3, 0.2))))
    res = await ocr_nvidia(_img())
    assert res.model == "nvidia/nemotron-ocr-v1"
    assert res.text == "ZEBRA-42"
    assert [c["url"] for c in http.calls] == [V2_URL, V1_URL]


async def test_second_call_is_cached(fake_http):
    http = fake_http((V2_URL, 200, _body(_det("Bonjour", 0.9, 0.1, 0.1, 0.3, 0.2))))
    first = await ocr_nvidia(_img())
    second = await ocr_nvidia(_img())
    assert len(http.calls) == 1
    assert second.cached is True and second.lines == first.lines and second.model == first.model


async def test_cache_key_changes_with_encoding_settings(fake_http, monkeypatch):
    body = _body(_det("Bonjour", 0.9, 0.1, 0.1, 0.3, 0.2))
    http = fake_http((V2_URL, 200, body), (V2_URL, 200, body))
    await ocr_nvidia(_img())
    monkeypatch.setitem(get_settings().raw["images"], "max_side_px", 1024)
    res = await ocr_nvidia(_img())
    assert len(http.calls) == 2 and res.cached is False


async def test_missing_fallback_endpoint_is_a_config_error(fake_http, monkeypatch):
    monkeypatch.setattr(get_settings().model("ocr"), "fallback_endpoints", {})
    fake_http((V2_URL, 503, {}), (V2_URL, 503, {}), (V2_URL, 503, {}), (V2_URL, 503, {}), (V2_URL, 503, {}))
    with pytest.raises(Exception, match="No endpoint configured"):
        await ocr_nvidia(_img())


def test_sort_rows_tolerates_small_offsets():
    lines = [OcrLine(text="b", confidence=1, bbox=(300, 104, 400, 124)),
             OcrLine(text="a", confidence=1, bbox=(10, 100, 100, 120)),
             OcrLine(text="c", confidence=1, bbox=(10, 140, 100, 160))]
    assert OcrResult(lines=lines).text == "a\nb\nc"


def _printed(text_lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (1200, 120 + 70 * len(text_lines)), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    for n, line in enumerate(text_lines):
        draw.text((40, 50 + 70 * n), line, fill="black", font=font)
    return img


def test_ocr_local_word_count():
    text = ["Le code secret est ZEBRA-42", "La photosynthese produit du glucose", "Chapitre deux : les etapes"]
    res = ocr_local(_printed(text))
    expected = sum(len(t.split()) for t in text)
    got = len(res.text.split())
    assert res.model == "rapidocr" and res.lines
    assert abs(got - expected) <= 3
    assert "ZEBRA-42" in res.text
    assert all(0 <= l.bbox[0] < l.bbox[2] <= 1200 for l in res.lines)


def test_ocr_local_blank_image():
    assert ocr_local(Image.new("RGB", (400, 200), "white")).lines == []


@pytest.mark.live
async def test_live_ocr_nvidia_reads_secret():
    res = await ocr_nvidia(_printed(["Chapitre 2 : La photosynthèse", "Le code secret est ZEBRA-42."]))
    assert "ZEBRA-42" in res.text.replace(" ", "")
    assert res.lines and all(0 < l.confidence <= 1 for l in res.lines)
