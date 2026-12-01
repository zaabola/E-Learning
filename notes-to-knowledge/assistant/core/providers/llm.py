"""Chat models: plain text, validated JSON, and streaming. All calls go through roles defined in config.yaml."""

import asyncio
import json
import re
import time
from typing import AsyncIterator, Awaitable, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from assistant.core.config import get_settings
from assistant.core.providers.base import ProviderError, openai_client, with_fallbacks, with_retries
from assistant.core.runtime import limiter, metrics
from assistant.core.runtime.cache import cached_call

T = TypeVar("T", bound=BaseModel)

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "<think>" in text:  # unclosed reasoning block: drop it
        text = text.split("<think>", 1)[0]
    return text.strip()


def extract_json(text: str) -> str:
    """Pull the JSON value out of a model reply (handles ```json fences and leading prose)."""
    text = strip_think(text)
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if starts:
        text = text[min(starts):]
    end = max(text.rfind("}"), text.rfind("]"))
    return text[: end + 1] if end != -1 else text


def _with_system_prefix(role: str, messages: list[dict]) -> list[dict]:
    prefix = get_settings().model(role).system_prefix
    if not prefix:
        return messages
    if messages and messages[0]["role"] == "system":
        return [{"role": "system", "content": f"{prefix}\n{messages[0]['content']}"}, *messages[1:]]
    return [{"role": "system", "content": prefix}, *messages]


class Completion(BaseModel):
    text: str                          # reply with any <think> block removed
    model: str                         # model that answered
    finish_reason: str | None = None   # "length" = cut by max_tokens
    tokens_in: int | None = None
    tokens_out: int | None = None


async def complete_one(model_id: str, role: str, messages: list[dict], *, temperature: float,
                       max_tokens: int | None, job_id: str | None = None,
                       stage: str = "llm.request") -> Completion:
    """One chat completion on one model (no fallback): role limiter, retries, metrics (time + tokens).
    The role's timeout_s bounds each attempt (whole answer), max_attempts the number of attempts."""
    cfg = get_settings().model(role)
    extra_body = cfg.extra or None

    async def attempt() -> Completion:
        async with limiter.slot(role):
            t0 = time.perf_counter()
            async with asyncio.timeout(cfg.timeout_s):          # None = no limit beyond the client's
                resp = await openai_client().chat.completions.create(
                    model=model_id, messages=messages, temperature=temperature, max_tokens=max_tokens,
                    extra_body=extra_body,
                )
        usage = resp.usage
        tokens_in = usage.prompt_tokens if usage else None
        tokens_out = usage.completion_tokens if usage else None
        metrics.record(stage, model=model_id, job_id=job_id,
                       duration_ms=int((time.perf_counter() - t0) * 1000),
                       tokens_in=tokens_in, tokens_out=tokens_out)
        choice = resp.choices[0]
        msg = choice.message
        finish_reason = getattr(choice, "finish_reason", None)
        content = getattr(msg, "content", None)
        if content is None or (isinstance(content, str) and content.strip() == ""):
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            raise ProviderError(
                f"{model_id} returned an empty message "
                f"(finish_reason={finish_reason}, reasoning_chars={len(reasoning or '')})"
            )
        return Completion(text=strip_think(content), model=model_id, finish_reason=finish_reason,
                          tokens_in=tokens_in, tokens_out=tokens_out)

    return await with_retries(attempt, stage=stage, model=model_id, max_attempts=cfg.max_attempts)


async def complete(role: str, messages: list[dict], *, temperature: float, max_tokens: int | None,
                   job_id: str | None = None, stage: str = "llm.request") -> Completion:
    """complete_one on the role's model, then its fallbacks."""
    async def call(model_id: str) -> Completion:
        return await complete_one(model_id, role, messages, temperature=temperature, max_tokens=max_tokens,
                                  job_id=job_id, stage=stage)

    result, _ = await with_fallbacks(role, call)
    return result


async def _complete(role: str, messages: list[dict], temperature: float, max_tokens: int | None,
                    job_id: str | None) -> str:
    return (await complete(role, messages, temperature=temperature, max_tokens=max_tokens, job_id=job_id)).text


async def chat(
    messages: list[dict],
    *,
    role: str = "chat",
    temperature: float | None = None,
    max_tokens: int | None = None,
    prompt_version: str = "v1",
    cache: bool = True,
    job_id: str | None = None,
    refresh: bool = False,
) -> str:
    """refresh=True: call the model even if the answer is cached, and replace the cached answer."""
    cfg = get_settings().model(role)
    messages = _with_system_prefix(role, messages)
    temperature = cfg.temperature if temperature is None else temperature
    temperature = 0.2 if temperature is None else temperature
    max_tokens = max_tokens or cfg.max_tokens

    async def run() -> str:
        return await _complete(role, messages, temperature, max_tokens, job_id)

    if not cache:
        return await run()
    payload = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    return await cached_call("llm", cfg.id, prompt_version, payload, run, job_id=job_id, refresh=refresh)


async def chat_json(
    messages: list[dict],
    schema: type[T],
    *,
    role: str = "fast",
    prompt_version: str = "v1",
    job_id: str | None = None,
    max_tokens: int | None = None,
    refresh: bool = False,
) -> T:
    """Ask for JSON matching `schema`, validate it, and retry once with the validation error if it is invalid.
    refresh=True calls the model again for the first request (extra = the schema instruction only); the repair round is never refreshed."""
    async def ask(extra: list[dict]) -> str:
        return await chat([*messages, *extra], role=role, prompt_version=prompt_version, job_id=job_id,
                          max_tokens=max_tokens, refresh=refresh and len(extra) <= 1)

    return await validated_json(schema, ask)


async def validated_json(schema: type[T], ask: Callable[[list[dict]], Awaitable[str]]) -> T:
    """Shared by chat_json and vision.vlm. `ask(extra)` sends the original messages followed by `extra`
    (text-only messages) and returns the reply. One repair round with the validation error."""
    instruction = (
        "Return ONLY valid JSON (no prose, no code fences) matching this JSON schema:\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )
    first = [{"role": "user", "content": instruction}]
    reply = await ask(first)
    try:
        return schema.model_validate_json(extract_json(reply))
    except (ValidationError, ValueError) as e:
        repair = [
            *first,
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"Your JSON was invalid: {e}\nReturn only the corrected JSON."},
        ]
        reply = await ask(repair)
        try:
            return schema.model_validate_json(extract_json(reply))
        except (ValidationError, ValueError) as e2:
            raise ProviderError(f"Model returned invalid JSON twice: {e2}") from e2


async def stream(
    messages: list[dict],
    *,
    role: str = "chat",
    temperature: float | None = None,
    max_tokens: int | None = None,
    meta: dict | None = None,
) -> AsyncIterator[str]:
    """Yield text deltas. Not cached. Hides a leading <think>…</think> block. Fallbacks apply before the first token.
    `meta` (optional, P1-T22) receives "model" (the model that really answered, fallback included) and
    "first_token_ms"."""
    cfg = get_settings().model(role)
    messages = _with_system_prefix(role, messages)
    temperature = cfg.temperature if temperature is None else temperature
    max_tokens = max_tokens or cfg.max_tokens
    extra_body = cfg.extra or None

    async def open_stream(model_id: str):
        """Open the stream AND wait for its first text (or its end) within the role's timeout_s: a model that opens
        the answer but sends no token (seen on 2026-11-30: 0 token in 103 s) is retried, then the fallback is
        used. Returns (events already read, the rest of the stream)."""
        async def attempt():
            response = None
            try:
                async with asyncio.timeout(cfg.timeout_s):
                    response = await openai_client().chat.completions.create(
                        model=model_id, messages=messages, temperature=temperature, max_tokens=max_tokens,
                        stream=True, extra_body=extra_body,
                    )
                    rest = response.__aiter__()
                    head = []
                    async for event in rest:
                        head.append(event)
                        if event.choices and (event.choices[0].delta.content or ""):
                            break
                    return head, rest
            except BaseException:
                close = getattr(response, "close", None)
                if close is not None:
                    try:
                        await close()
                    except Exception:  # noqa: BLE001 - closing a dead stream must not hide the real error
                        pass
                raise
        return await with_retries(attempt, stage="llm.stream", model=model_id, max_attempts=cfg.max_attempts)

    async def events(head: list, rest):
        for event in head:
            yield event
        async for event in rest:
            yield event

    async with limiter.slot(role):
        t0 = time.perf_counter()
        (head, rest), model_id = await with_fallbacks(role, open_stream)
        response = events(head, rest)
        if meta is not None:
            meta["model"] = model_id
        first = True
        pending = ""          # text held back while we may be inside a <think> block
        thinking = None       # None = undecided, True = inside think block, False = normal output
        after_think = False   # drop whitespace right after </think>
        async for event in response:
            if not event.choices:
                continue
            delta = event.choices[0].delta.content or ""
            if not delta:
                continue
            if thinking is not False:
                pending += delta
                if thinking is None:
                    stripped = pending.lstrip()
                    if stripped.startswith("<think>"):
                        thinking = True
                    elif len(stripped) >= len("<think>") or not "<think>".startswith(stripped):
                        thinking = False
                        delta, pending = pending, ""
                    else:
                        continue
                if thinking:
                    if "</think>" not in pending:
                        continue
                    delta = pending.split("</think>", 1)[1]
                    pending, thinking, after_think = "", False, True
            if after_think:
                delta = delta.lstrip()
                if not delta:
                    continue
                after_think = False
            if first:
                first_ms = int((time.perf_counter() - t0) * 1000)
                metrics.record("llm.first_token", model=model_id, duration_ms=first_ms)
                if meta is not None:
                    meta["first_token_ms"] = first_ms
                first = False
            yield delta
        if pending and thinking is None:
            yield pending
        metrics.record("llm.stream", model=model_id, duration_ms=int((time.perf_counter() - t0) * 1000))