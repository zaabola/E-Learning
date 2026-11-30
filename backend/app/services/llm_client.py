from __future__ import annotations

import base64
import json
import logging
import mimetypes
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when a genuine Qwen LLM/VLM endpoint is not configured."""


class QwenClient:
    """
    Real OpenAI-compatible client for Qwen LLM and Qwen2.5-VL.
    Works seamlessly with NVIDIA NIM, OpenRouter, DashScope, or local Ollama.
    Never returns mocked/hardcoded AI responses.
    """

    def __init__(self) -> None:
        self._llm_client: Optional[AsyncOpenAI] = None
        self._vlm_client: Optional[AsyncOpenAI] = None
        self._audio_client: Optional[AsyncOpenAI] = None

    def is_llm_configured(self) -> bool:
        key = settings.llm_api_key.strip()
        if "localhost" in settings.llm_base_url or "127.0.0.1" in settings.llm_base_url:
            return True
        return bool(key)

    def is_vlm_configured(self) -> bool:
        key = settings.resolve_vlm_api_key().strip()
        url = settings.resolve_vlm_base_url()
        if "localhost" in url or "127.0.0.1" in url:
            return True
        return bool(key)

    def is_audio_llm_configured(self) -> bool:
        key = settings.resolve_audio_llm_api_key().strip()
        url = settings.resolve_audio_llm_base_url()
        if "localhost" in url or "127.0.0.1" in url:
            return True
        return bool(key)

    def _get_llm_client(self) -> AsyncOpenAI:
        if not self.is_llm_configured():
            raise LLMConfigurationError(
                "LLM_API_KEY is not configured in .env. Set LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL "
                "(e.g., NVIDIA NIM, OpenRouter, DashScope, or local Ollama at http://localhost:11434/v1)."
            )
        if self._llm_client is None:
            self._llm_client = AsyncOpenAI(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key or "ollama",
                timeout=300.0,
            )
        return self._llm_client

    def _get_vlm_client(self) -> AsyncOpenAI:
        if not self.is_vlm_configured():
            raise LLMConfigurationError(
                "VLM_API_KEY (or LLM_API_KEY) is not configured in .env for Qwen2.5-VL visual perception."
            )
        if self._vlm_client is None:
            self._vlm_client = AsyncOpenAI(
                base_url=settings.resolve_vlm_base_url(),
                api_key=settings.resolve_vlm_api_key() or "ollama",
                timeout=300.0,
            )
        return self._vlm_client

    def _get_audio_client(self) -> AsyncOpenAI:
        if not self.is_audio_llm_configured():
            raise LLMConfigurationError(
                "AUDIO_LLM_API_KEY (or LLM_API_KEY) is not configured in .env for native audio perception."
            )
        if self._audio_client is None:
            self._audio_client = AsyncOpenAI(
                base_url=settings.resolve_audio_llm_base_url(),
                api_key=settings.resolve_audio_llm_api_key() or "ollama",
                timeout=420.0,
            )
        return self._audio_client

    @staticmethod
    def _strip_thinking(text: str) -> str:
        cleaned = re.sub(r"<(?:thought|think)>[\s\S]*?</(?:thought|think)>", "", text, flags=re.IGNORECASE)
        return cleaned.strip()

    @staticmethod
    def _ollama_extra_body(
        base_url: str,
        num_ctx: int = 4096,
        keep_alive: str = "15m",
    ) -> Optional[Dict[str, Any]]:
        if "11434" in base_url:
            return {"keep_alive": keep_alive, "options": {"num_ctx": num_ctx}}
        return None

    async def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        client = self._get_llm_client()
        resp = await client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=self._ollama_extra_body(settings.llm_base_url, 4096),
        )
        content = resp.choices[0].message.content or ""
        return content.strip()

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 3072,
    ) -> Dict[str, Any]:
        client = self._get_llm_client()
        kwargs: Dict[str, Any] = {
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra_body": self._ollama_extra_body(settings.llm_base_url, 4096),
        }
        try:
            resp = await client.chat.completions.create(
                **kwargs,
                response_format={"type": "json_object"},
            )
        except Exception:
            # Some OpenAI-compatible providers don't support response_format=json_object
            resp = await client.chat.completions.create(**kwargs)

        raw = (resp.choices[0].message.content or "").strip()
        return self._extract_json(raw)

    async def describe_image(
        self,
        image_path: Path,
        ocr_hint: str = "",
    ) -> str:
        """
        Invoke Qwen2.5-VL on a diagram, slide keyframe, whiteboard photo, or equation.
        """
        client = self._get_vlm_client()
        mime, _ = mimetypes.guess_type(str(image_path))
        mime = mime or "image/png"
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

        prompt = (
            "You are a precise academic visual perception assistant. Analyze this educational image "
            "(slide, diagram, whiteboard, chart, or equation). Describe:\n"
            "1. Main topic/title visible.\n"
            "2. All mathematical formulas in LaTeX ($...$).\n"
            "3. Structural relationships in any diagram, plot, or architecture.\n"
            "4. Concrete examples or labeled values.\n"
            "Be strictly faithful to what is visible; do not invent unseen facts."
        )
        if ocr_hint.strip():
            prompt += f"\n\nOCR text already detected in the image for reference:\n{ocr_hint[:1200]}"

        resp = await client.chat.completions.create(
            model=settings.vlm_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        },
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=450,
            extra_body=self._ollama_extra_body(settings.resolve_vlm_base_url(), 2048, keep_alive="10s"),
        )
        return (resp.choices[0].message.content or "").strip()

    async def chat_audio(
        self,
        audio_wav_bytes: bytes,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 700,
        keep_alive: str = "2m",
        num_ctx: int = 4096,
        json_mode: bool = False,
    ) -> str:
        """
        Invokes a native Audio-Multimodal model (Google Gemma 4 E2B USM Conformer)
        directly on raw 16 kHz mono WAV bytes without any intermediate external STT step.
        Uses Ollama's native /api/chat route (which respects think=False reliably),
        and OpenAI input_audio schema for remote OpenAI-compatible endpoints.
        """
        if not self.is_audio_llm_configured():
            raise LLMConfigurationError(
                "AUDIO_LLM_API_KEY (or LLM_API_KEY) is not configured in .env for native audio perception."
            )

        b64 = base64.b64encode(audio_wav_bytes).decode("ascii")
        base_url = settings.resolve_audio_llm_base_url()

        if "11434" in base_url:
            ollama_root = base_url.rstrip("/")
            if ollama_root.endswith("/v1"):
                ollama_root = ollama_root[:-3]
            payload: Dict[str, Any] = {
                "model": settings.audio_llm_model,
                "think": False,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {
                    "num_ctx": num_ctx,
                    "num_predict": max_tokens,
                    "temperature": temperature,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt, "images": [b64]},
                ],
            }
            if json_mode:
                payload["format"] = "json"
            async with httpx.AsyncClient(timeout=420.0) as hc:
                resp = await hc.post(f"{ollama_root}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            raw = (data.get("message") or {}).get("content") or ""
            return self._strip_thinking(raw)

        client = self._get_audio_client()
        kwargs: Dict[str, Any] = {
            "model": settings.audio_llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            try:
                resp = await client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
            except Exception:
                resp = await client.chat.completions.create(**kwargs)
        else:
            resp = await client.chat.completions.create(**kwargs)

        raw = resp.choices[0].message.content or ""
        return self._strip_thinking(raw)

    async def chat_audio_json(
        self,
        audio_wav_bytes: bytes,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 700,
        keep_alive: str = "2m",
        num_ctx: int = 4096,
    ) -> Dict[str, Any]:
        raw = await self.chat_audio(
            audio_wav_bytes=audio_wav_bytes,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            keep_alive=keep_alive,
            num_ctx=num_ctx,
            json_mode=True,
        )
        return self._extract_json(raw)

    @staticmethod
    def _extract_json(raw: str) -> Dict[str, Any]:
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        match = re.search(r"(\{[\s\S]*\})", cleaned)
        if match:
            blob = re.sub(r",\s*([}\]])", r"\1", match.group(1))
            try:
                return json.loads(blob)
            except json.JSONDecodeError:
                repaired = re.sub(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', r'\\\\', blob)
                return json.loads(repaired)
        raise ValueError(f"Model did not return valid JSON: {raw[:400]}")


qwen_client = QwenClient()
