"""P1-T09: vision provider. A fake OpenAI client is used (no network), except for the live tests."""

from types import SimpleNamespace

import httpx
import openai
import pytest
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.ingestion.text import markdown_to_blocks
from assistant.core.providers import llm, vision
from assistant.core.providers.vision import TruncatedOutputError, describe_figure, transcribe_page, vlm, vlm_reply

MAIN = "nvidia/nemotron-3.5-super-vl-120b-a12b"
FALLBACK = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"


class Reply:
    def __init__(self, text: str, finish_reason: str = "stop", model: str | None = None):
        self.text, self.finish_reason, self.model = text, finish_reason, model


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)   # Reply or Exception
        self.calls: list[dict] = []

    async def create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.model:
            assert kw["model"] == item.model
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item.text), finish_reason=item.finish_reason)],
            usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=80),
        )


@pytest.fixture
def fake(monkeypatch):
    def install(*script):
        completions = FakeCompletions(script)
        monkeypatch.setattr(llm, "openai_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=completions)))
        return completions
    return install


def _img(color: str = "white", size=(300, 200)) -> Image.Image:
    return Image.new("RGB", size, color)


def _status(code: int):
    req = httpx.Request("POST", "https://x/v1/chat/completions")
    return openai.NotFoundError(f"HTTP {code}", response=httpx.Response(code, request=req), body=None)


async def test_content_parts_text_then_labelled_images(fake):
    calls = fake(Reply("ok"))
    await vlm_reply("Compare.", [_img("white"), _img("black")], labels=["photo_03.jpg", "cours.pdf p. 4"])
    content = calls.calls[0]["messages"][0]["content"]
    assert [p["type"] for p in content] == ["text", "text", "image_url", "text", "image_url"]
    assert content[0]["text"] == "Compare."
    assert content[1]["text"] == "Image 1 : photo_03.jpg" and content[3]["text"] == "Image 2 : cours.pdf p. 4"
    assert all(p["image_url"]["url"].startswith("data:image/") for p in content if p["type"] == "image_url")
    kw = calls.calls[0]
    assert kw["model"] == MAIN and kw["temperature"] == 0 and kw["max_tokens"] == 4096
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


async def test_single_image_has_no_label(fake):
    calls = fake(Reply("ok"))
    await vlm_reply("Lis.", [_img()])
    assert [p["type"] for p in calls.calls[0]["messages"][0]["content"]] == ["text", "image_url"]


async def test_reply_metadata_and_cache(fake):
    calls = fake(Reply("Bonjour"))
    first = await vlm_reply("Lis.", [_img()])
    second = await vlm_reply("Lis.", [_img()])
    assert len(calls.calls) == 1
    assert (first.text, first.model, first.tokens_in, first.tokens_out, first.cached) == ("Bonjour", MAIN, 1200, 80, False)
    assert second.cached is True and second.text == "Bonjour" and second.tokens_out == 80


@pytest.mark.parametrize("change", ["image", "order", "version", "max_side"])
async def test_cache_key_changes(fake, monkeypatch, change):
    calls = fake(Reply("a"), Reply("b"))
    a, b = _img("white"), _img("black")
    await vlm_reply("Lis.", [a, b], prompt_version="v1")
    if change == "image":
        c = a.copy()
        c.putpixel((0, 0), (1, 2, 3))
        res = await vlm_reply("Lis.", [c, b], prompt_version="v1")
    elif change == "order":
        res = await vlm_reply("Lis.", [b, a], prompt_version="v1")
    elif change == "version":
        res = await vlm_reply("Lis.", [a, b], prompt_version="v2")
    else:
        monkeypatch.setitem(get_settings().raw["images"], "max_side_px", 1024)
        res = await vlm_reply("Lis.", [a, b], prompt_version="v1")
    assert len(calls.calls) == 2 and res.cached is False and res.text == "b"


async def test_think_block_removed(fake):
    fake(Reply("<think>je réfléchis</think>\n# Titre"))
    assert await vlm("Lis.", [_img()]) == "# Titre"


async def test_fallback_when_main_model_gone(fake):
    calls = fake(_status(404), Reply("secours", model=FALLBACK))
    res = await vlm_reply("Lis.", [_img()])
    assert res.model == FALLBACK and res.text == "secours"
    assert [c["model"] for c in calls.calls] == [MAIN, FALLBACK]


class Labels(BaseModel):
    labels: list[str]


async def test_json_validated_and_repaired_with_images(fake):
    calls = fake(Reply("pas du json"), Reply('```json\n{"labels": ["Entrée", "Sortie"]}\n```'))
    res = await vlm("Liste les étiquettes.", [_img()], json_schema=Labels)
    assert res == Labels(labels=["Entrée", "Sortie"])
    repair = calls.calls[1]["messages"]
    assert repair[0]["content"][1]["type"] == "image_url"            # images sent again
    assert [m["role"] for m in repair] == ["user", "user", "assistant", "user"]
    assert "invalid" in repair[-1]["content"]


async def test_truncated_reply_raises_and_is_not_cached(fake):
    calls = fake(Reply("# Début de la page", finish_reason="length"), Reply("# Page complète"))
    with pytest.raises(TruncatedOutputError) as err:
        await vlm_reply("Lis.", [_img()])
    assert err.value.partial == "# Début de la page" and err.value.max_tokens == 4096
    assert "max_tokens=4096" in str(err.value)
    assert (await vlm_reply("Lis.", [_img()])).text == "# Page complète"   # retried, not served from cache
    assert len(calls.calls) == 2


async def test_too_many_images_rejected(fake, monkeypatch):
    fake()
    monkeypatch.setitem(get_settings().raw["vision"], "max_images_per_call", 2)
    with pytest.raises(ValueError, match="max_images_per_call"):
        await vlm_reply("Lis.", [_img(), _img(), _img()])


async def test_transcribe_and_describe_prompts(fake):
    calls = fake(Reply("# Chapitre 2\n\n> **Figure :** une flèche."), Reply("Deux boîtes."))
    page = await transcribe_page(_img(), lang_hint="fr")
    blocks = markdown_to_blocks(page.text, doc_id="d", extractor="vlm")
    assert [b.type for b in blocks] == ["heading", "figure_description"]
    prompt = calls.calls[0]["messages"][0]["content"][0]["text"]
    assert "French" in prompt and "[illisible]" in prompt and "> **Figure :**" in prompt
    await describe_figure(_img(), context="La photosynthèse {CO2}", lang="en")
    prompt = calls.calls[1]["messages"][0]["content"][0]["text"]
    assert "English" in prompt and "La photosynthèse {CO2}" in prompt


async def test_describe_figure_image_v3_reads_labels_itself(fake):
    """Decision 007 (models mode): describe-v3, no OCR labels, only drawn arrows, explanation adds no relation."""
    calls = fake(Reply("« Acteur » → « Modèle du monde »"))
    res = await vision.describe_figure_image(_img(), context="L’architecture de LeCun « JEPA »", lang="fr")
    prompt = calls.calls[0]["messages"][0]["content"][0]["text"]
    assert "French" in prompt and "L’architecture de LeCun « JEPA »" in prompt
    assert "Read every label yourself in the image" in prompt and "Keep the spelling you SEE" in prompt
    assert "NEVER add an arrow" in prompt and "only rephrases the arrows listed above" in prompt
    assert "Labels written in the figure" not in prompt
    assert calls.calls[0]["max_tokens"] == 4096                          # the role's value, not raised
    assert res.text.startswith("« Acteur »")
    from assistant.core.ingestion import prompts

    assert prompts.DESCRIBE_FIGURE_IMAGE_VERSION == "describe-v3"      # part of the cache key
    assert prompts.DESCRIBE_FIGURE_VERSION == "describe-v2"            # legacy mode / P1-T09 tool unchanged


def test_transcribe_prompt_v5_rules():
    """P1-T17 (decision 008): one general rule for what is printed on the paper (letterheads, running headers /
    footers, page numbers); no heading-level rule any more (it made the letterhead the document title)."""
    from assistant.core.ingestion import prompts

    assert prompts.TRANSCRIBE_PAGE_VERSION == "transcribe-v5"
    text = prompts.TRANSCRIBE_PAGE
    assert "Do not transcribe what is printed on the paper itself" in text
    assert "running headers and footers" in text and "page numbers" in text
    assert "Transcribe only the course content or what the student wrote." in text
    assert "only for the title of the whole document" not in text and "## for a chapter" not in text


def test_transcribe_prompt_v2_rules():
    from assistant.core.ingestion import prompts

    assert prompts.TRANSCRIBE_PAGE_VERSION != "transcribe-v1"
    text = prompts.TRANSCRIBE_PAGE
    assert "circled, boxed or underlined" in text and "is a heading" in text
    assert "letterheads, logos" in text and "printed header of a notebook" in text
    assert "{language}" in text and prompts.TRANSCRIBE_PAGE.format(language="French")


# --- live ----------------------------------------------------------------------------------------------

def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


@pytest.mark.live
async def test_live_transcribe_page():
    img = Image.new("RGB", (1100, 420), "white")
    draw = ImageDraw.Draw(img)
    for n, line in enumerate(["Chapitre 2 : La photosynthèse",
                              "L’énergie lumineuse est captée par la chlorophylle.",
                              "6CO2 + 6H2O → C6H12O6 + 6O2"]):
        draw.text((40, 50 + 110 * n), line, fill="black", font=_font(42))
    res = await transcribe_page(img, lang_hint="fr")
    flat = res.text.replace(" ", "").replace("_", "").replace("{", "").replace("}", "")
    assert "photosynthèse" in res.text and "chlorophylle" in res.text
    assert "C6H12O6" in flat or "C_6H_{12}O_6" in res.text


@pytest.mark.live
async def test_live_describe_figure():
    img = Image.new("RGB", (900, 360), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((60, 120, 300, 240), outline="black", width=4)
    draw.rectangle((600, 120, 840, 240), outline="black", width=4)
    draw.text((115, 160), "Entrée", fill="black", font=_font(40))
    draw.text((650, 160), "Sortie", fill="black", font=_font(40))
    draw.line((300, 180, 590, 180), fill="black", width=4)
    draw.polygon([(600, 180), (570, 165), (570, 195)], fill="black")
    res = await describe_figure(img, context="Schéma d'un système.", lang="fr")
    assert "Entrée" in res.text and "Sortie" in res.text
