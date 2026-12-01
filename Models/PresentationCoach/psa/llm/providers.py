"""Local, in-process LLMs (llama.cpp via llama-cpp-python, quantised GGUF files).

Project rule: no external APIs, no containers, no remote notebooks. Models are
GGUF files under ``models/llm/`` fetched once by ``python -m scripts.download_models``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("PSA_MODEL_DIR", ROOT / "models" / "llm"))

# name -> (HF repo, GGUF file, licence). Benchmarked by eval/bench_llm.py.
LOCAL_MODELS: dict[str, tuple[str, str, str]] = {
    "qwen3-4b-instruct-2507": ("bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF",
                               "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "apache-2.0"),
    "llama-3.2-3b-instruct": ("bartowski/Llama-3.2-3B-Instruct-GGUF",
                              "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "llama3.2 community licence"),
    "phi-4-mini-instruct": ("bartowski/microsoft_Phi-4-mini-instruct-GGUF",
                            "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf", "MIT"),
}
# Selected by eval/bench_llm.py (docs/model_selection.md). Override with PSA_LLM_MODEL.
DEFAULT_MODEL = os.environ.get("PSA_LLM_MODEL", "qwen3-4b-instruct-2507")


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    seconds: float
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    finish_reason: str | None = None

    @property
    def tokens_per_s(self) -> float | None:
        """Generation-inclusive throughput (prompt eval time is included in ``seconds``)."""
        if not self.completion_tokens or not self.seconds:
            return None
        return round(self.completion_tokens / self.seconds, 2)


def model_path(name: str) -> Path:
    if name not in LOCAL_MODELS:
        raise LLMUnavailable(f"Unknown local model '{name}'. Known: {sorted(LOCAL_MODELS)}")
    return MODEL_DIR / LOCAL_MODELS[name][1]


def available_models() -> list[str]:
    return [n for n in LOCAL_MODELS if model_path(n).exists()]


def default_threads() -> int:
    return max(1, (os.cpu_count() or 4) // 2)  # physical cores are usually fastest for llama.cpp


@lru_cache(maxsize=1)  # one model in RAM at a time (laptop constraint)
def _load(name: str, n_ctx: int, n_threads: int):
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise LLMUnavailable("llama-cpp-python is not installed.") from exc
    path = model_path(name)
    if not path.exists():
        raise LLMUnavailable(f"Model file missing: {path}. Run: python -m scripts.download_models")
    return Llama(model_path=str(path), n_ctx=n_ctx, n_threads=n_threads, n_gpu_layers=0,
                 verbose=False, seed=0)


class LocalLLM:
    _lock = threading.Lock()  # llama.cpp contexts are not thread-safe (Streamlit reruns)

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.2,
                 max_tokens: int = 1400, n_ctx: int = 4096, n_threads: int | None = None):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.n_ctx = n_ctx
        self.n_threads = n_threads or default_threads()
        self.model_id = f"llama.cpp/{LOCAL_MODELS.get(model, ('', model, ''))[1]}"

    def is_ready(self) -> bool:
        return model_path(self.model).exists()

    def chat(self, system: str, user: str, json_schema: dict | None = None,
             max_tokens: int | None = None) -> LLMResponse:
        llm = _load(self.model, self.n_ctx, self.n_threads)
        kwargs = {}
        if json_schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": json_schema}
        t0 = time.time()
        with self._lock:
            out = llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=self.temperature, max_tokens=max_tokens or self.max_tokens, **kwargs)
        usage = out.get("usage", {}) or {}
        return LLMResponse(text=out["choices"][0]["message"]["content"] or "",
                           seconds=round(time.time() - t0, 2),
                           completion_tokens=usage.get("completion_tokens"),
                           prompt_tokens=usage.get("prompt_tokens"),
                           finish_reason=out["choices"][0].get("finish_reason"))

    def chat_json(self, system: str, user: str, json_schema: dict | None = None,
                  max_tokens: int | None = None) -> tuple[dict, LLMResponse]:
        resp = self.chat(system, user, json_schema=json_schema or {"type": "object"},
                         max_tokens=max_tokens)
        return parse_json(resp.text), resp


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def get_provider(model: str | None = None, **kwargs) -> LocalLLM:
    return LocalLLM(model=model or DEFAULT_MODEL, **kwargs)
