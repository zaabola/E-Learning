"""Vision-language provider (P1-T09): one or several images + a prompt in one OpenAI-compatible call.

Reuses llm.complete (limiter, retries, fallbacks, <think> removal, metrics) and llm.validated_json (JSON
validation + one repair round). Images are encoded with to_data_url (P1-T07); the cache key uses their
image_hash plus the encoding settings, never the bytes.
"""

import asyncio
import logging
from typing import Literal

from PIL import Image
from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.ingestion.prompts import (DESCRIBE_FIGURE, DESCRIBE_FIGURE_IMAGE, DESCRIBE_FIGURE_IMAGE_VERSION,
                                              DESCRIBE_FIGURE_LABELS, DESCRIBE_FIGURE_VERSION, TRANSCRIBE_PAGE, TRANSCRIBE_PAGE_PART, TRANSCRIBE_PAGE_PART_NAMES,
                                              TRANSCRIBE_PAGE_VERSION, TRANSCRIBE_PAGE_ZONES, language_name)
from assistant.core.models import Lang
from assistant.core.providers import llm
from assistant.core.providers.base import ProviderError
from assistant.core.providers.images import image_hash, to_data_url
from assistant.core.runtime.cache import cached_call

log = logging.getLogger(__name__)


class TruncatedOutputError(ProviderError):
    """The model stopped at max_tokens (finish_reason == "length"): the reply is incomplete.
    Never cached. `partial` holds the text received so far."""

    def __init__(self, model: str, max_tokens: int | None, partial: str):
        super().__init__(f"{model} stopped at max_tokens={max_tokens} (finish_reason=length) after "
                         f"{len(partial)} characters: the reply is incomplete")
        self.model, self.max_tokens, self.partial = model, max_tokens, partial


class VisionReply(BaseModel):
    text: str
    model: str                       # model that answered
    tokens_in: int | None = None
    tokens_out: int | None = None
    cached: bool = False             # served from the call cache (no request)


def build_content(prompt: str, data_urls: list[str], labels: list[str] | None) -> list[dict]:
    """[prompt text, ("Image i : label" text, image_url) × N]. Labels are added when there are several
    images or when labels are given, so the model can say which image each sentence comes from."""
    parts: list[dict] = [{"type": "text", "text": prompt}]
    for i, url in enumerate(data_urls):
        if labels or len(data_urls) > 1:
            parts.append({"type": "text", "text": f"Image {i + 1} : {labels[i]}" if labels else f"Image {i + 1}"})
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


async def vlm_reply(prompt: str, images: list[Image.Image], *, labels: list[str] | None = None,
                    role: str = "vision", prompt_version: str = "v1", temperature: float | None = None,
                    max_tokens: int | None = None, extra_messages: list[dict] | None = None,
                    job_id: str | None = None, refresh: bool = False) -> VisionReply:
    """Text reply with metadata. Raises TruncatedOutputError when the reply was cut by max_tokens."""
    s = get_settings()
    cfg = s.model(role)
    max_images = int(s.section("vision")["max_images_per_call"])
    if not images:
        raise ValueError("vlm needs at least one image")
    if len(images) > max_images:
        raise ValueError(f"{len(images)} images in one call, more than vision.max_images_per_call = {max_images}")
    if labels is not None and len(labels) != len(images):
        raise ValueError(f"{len(labels)} labels for {len(images)} images")
    images_cfg = s.section("images")
    max_side, max_bytes = int(images_cfg["max_side_px"]), int(images_cfg["max_inline_bytes"])
    temperature = cfg.temperature if temperature is None else temperature
    temperature = 0.0 if temperature is None else temperature
    max_tokens = max_tokens or cfg.max_tokens
    extra = list(extra_messages or [])

    hashes = await asyncio.to_thread(lambda: [image_hash(i) for i in images])
    payload = {"prompt": prompt, "labels": labels, "images": hashes, "max_side_px": max_side,
               "max_inline_bytes": max_bytes, "temperature": temperature, "max_tokens": max_tokens,
               "extra": extra}
    ran = False

    async def request() -> dict:
        nonlocal ran
        ran = True
        urls = await asyncio.to_thread(
            lambda: [to_data_url(i, max_bytes=max_bytes, max_side=max_side) for i in images])
        messages = llm._with_system_prefix(role, [{"role": "user", "content": build_content(prompt, urls, labels)},
                                                  *extra])
        c = await llm.complete(role, messages, temperature=temperature, max_tokens=max_tokens,
                               job_id=job_id, stage="vision.request")
        if c.finish_reason == "length":
            raise TruncatedOutputError(c.model, max_tokens, c.text)
        return {"text": c.text, "model": c.model, "tokens_in": c.tokens_in, "tokens_out": c.tokens_out}

    value = await cached_call("vision", cfg.id, prompt_version, payload, request, job_id=job_id, refresh=refresh)
    return VisionReply(**value, cached=not ran)


async def vlm(prompt: str, images: list[Image.Image], *, role: str = "vision",
              json_schema: type[BaseModel] | None = None, prompt_version: str = "v1",
              labels: list[str] | None = None, job_id: str | None = None, max_tokens: int | None = None,
              refresh: bool = False) -> str | BaseModel:
    """Text reply, or a validated `json_schema` instance (same validation + repair as llm.chat_json;
    the images are sent again in the repair round)."""
    if json_schema is None:
        return (await vlm_reply(prompt, images, labels=labels, role=role, prompt_version=prompt_version,
                                job_id=job_id, max_tokens=max_tokens, refresh=refresh)).text

    async def ask(extra: list[dict]) -> str:
        return (await vlm_reply(prompt, images, labels=labels, role=role, prompt_version=prompt_version,
                                extra_messages=extra, job_id=job_id, max_tokens=max_tokens,
                                refresh=refresh and len(extra) <= 1)).text

    return await llm.validated_json(json_schema, ask)


async def transcribe_page(img: Image.Image, *, lang_hint: Lang, zones: str | None = None,
                          part: Literal["top", "bottom"] | None = None, max_tokens: int | None = None,
                          role: str = "vision", job_id: str | None = None) -> VisionReply:
    """Faithful Markdown transcription (headings, lists, tables, LaTeX, →, [illisible]); figures described
    in place as "> **Figure :** …" blocks, which markdown_to_blocks turns into figure_description blocks.
    `zones`: local layout summary (P1-T28), one zone per line. `part`: the image is the top / bottom half of
    a page (P1-T16, after a truncated reply). `max_tokens`: None = the role's value. `role`: "vision" (Super VL,
    the only reader of a page; Nano Omni is its fallback, decision 007)."""
    prompt = TRANSCRIBE_PAGE.format(language=language_name(lang_hint))
    if zones and zones.strip():
        prompt += TRANSCRIBE_PAGE_ZONES.format(zones=zones.strip())
    if part:
        prompt += TRANSCRIBE_PAGE_PART.format(part=TRANSCRIBE_PAGE_PART_NAMES[part])
    return await vlm_reply(prompt, [img], role=role, prompt_version=TRANSCRIBE_PAGE_VERSION,
                           max_tokens=max_tokens, job_id=job_id)


async def describe_figure(img: Image.Image, *, context: str, lang: Lang, labels: str | None = None,
                          job_id: str | None = None) -> VisionReply:
    """Exam-oriented description of a figure: every label, value, axis and arrow (from → to); nothing invented.
    `labels`: exact text of the figure (PDF text layer for vector figures, OCR lines for images), one element
    per line; the model must reuse it as written."""
    labels_section = DESCRIBE_FIGURE_LABELS.format(labels=labels.strip()) if labels and labels.strip() else ""
    prompt = DESCRIBE_FIGURE.format(language=language_name(lang), context=context.strip() or "(none)",
                                    labels_section=labels_section)
    return await vlm_reply(prompt, [img], prompt_version=DESCRIBE_FIGURE_VERSION, job_id=job_id)


async def describe_figure_image(img: Image.Image, *, context: str, lang: Lang,
                                job_id: str | None = None) -> VisionReply:
    """Models mode (decision 007, prompt describe-v3): the model reads the labels itself on the figure image (no
    OCR labels), lists only the drawn arrows, and its explanation only rephrases them. `context`: page text."""
    prompt = DESCRIBE_FIGURE_IMAGE.format(language=language_name(lang), context=context.strip() or "(none)")
    return await vlm_reply(prompt, [img], prompt_version=DESCRIBE_FIGURE_IMAGE_VERSION, job_id=job_id)
