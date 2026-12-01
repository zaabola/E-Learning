"""Local audio-language model (LALM): hears the recording directly, in-process.

This is the second modality path of Stage 5. The text path compares the Whisper transcript
with the script (embeddings + NLI). This path gives the audio waveform plus the script ideas
(text) to one model that was trained on speech. It never sees the Whisper transcript, so its
judgement is independent of ASR errors (deleted fillers, silently fixed grammar, misheard
words). ``psa.stages.crossmodal`` fuses the two paths.

Runtime: llama.cpp multimodal (``mtmd``) through llama-cpp-python's ctypes bindings. The GGUF
holds the language model and a separate ``mmproj`` GGUF holds the audio encoder. Both live in
``models/llm`` (``python -m scripts.download_models``). No API, no server process.

Measurement vs explanation: the audio model only labels the relationship of each script idea
with what it heard (equivalent / partial / contradiction / not_detected), the same task as the
text ``LLMJudge``. It never scores proficiency and never writes the report. Its labels are raw
model outputs, never shown as confidence.
"""

from __future__ import annotations

import ctypes
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from psa.llm.providers import MODEL_DIR, LLMUnavailable, default_threads, parse_json

# name -> (HF repo, model GGUF, audio-encoder mmproj GGUF, licence)
AUDIO_MODELS: dict[str, tuple[str, str, str, str]] = {
    "voxtral-mini-3b-2507": ("ggml-org/Voxtral-Mini-3B-2507-GGUF",
                             "Voxtral-Mini-3B-2507-Q4_K_M.gguf",
                             "mmproj-Voxtral-Mini-3B-2507-Q8_0.gguf", "apache-2.0"),
    "gemma-4-e2b-it": ("ggml-org/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_0.gguf",
                       "mmproj-gemma-4-E2B-it-Q8_0.gguf", "apache-2.0"),
}

# Raw prompt formats (BOS is added by mtmd). Used instead of the GGUF chat template when given:
# the ggml-org Voxtral GGUF template injects a long default "You are Devstral ..." agent system
# prompt (a conversion artefact, found 2026-11-22) that cost ~45 s of prompt time per call.
# Voxtral (mistral-common): "[INST][BEGIN_AUDIO]<audio>text[/INST]"; mtmd adds [BEGIN_AUDIO].
PROMPT_FORMATS: dict[str, str] = {
    "voxtral-mini-3b-2507": "[INST]{media}{user}[/INST]",
}


class AudioBudgetExceeded(LLMUnavailable):
    """Prompt + planned answer do not fit in the model context. Raised BEFORE any
    generation (pre-flight), so a too-large request costs milliseconds, not minutes: the
    first real upload (161 ideas) lost 24 min to a silently truncated answer (2026-11-22)."""

    def __init__(self, needed: int, n_ctx: int, what: str = "request"):
        super().__init__(f"The {what} needs {needed} tokens; the audio model context has {n_ctx}.")
        self.needed, self.n_ctx = needed, n_ctx


def audio_model_paths(name: str) -> tuple[Path, Path]:
    if name not in AUDIO_MODELS:
        raise LLMUnavailable(f"Unknown audio model '{name}'. Known: {sorted(AUDIO_MODELS)}")
    _, model, mmproj, _ = AUDIO_MODELS[name]
    return MODEL_DIR / model, MODEL_DIR / mmproj


@dataclass
class AudioLMResponse:
    text: str
    seconds: float
    audio_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int | None = None
    timings: dict[str, float] = field(default_factory=dict)


class _Loaded:
    """One language model + its audio encoder, kept in RAM."""

    def __init__(self, name: str, n_ctx: int, n_threads: int):
        try:
            import llama_cpp
            from llama_cpp import Llama
            from llama_cpp import mtmd_cpp
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise LLMUnavailable("llama-cpp-python with mtmd support is not installed.") from exc
        model, mmproj = audio_model_paths(name)
        for p in (model, mmproj):
            if not p.exists():
                raise LLMUnavailable(f"Audio model file missing: {p}. "
                                     "Run: python -m scripts.download_models --only audio")
        self.llama_cpp, self.mtmd = llama_cpp, mtmd_cpp
        self.llm = Llama(model_path=str(model), n_ctx=n_ctx, n_threads=n_threads,
                         n_gpu_layers=0, n_batch=512, verbose=False, seed=0)
        params = mtmd_cpp.mtmd_context_params_default()
        params.use_gpu = False
        params.print_timings = False
        params.n_threads = n_threads
        params.warmup = False
        self.ctx = mtmd_cpp.mtmd_init_from_file(str(mmproj).encode("utf-8"), self.llm.model, params)
        if not self.ctx:
            raise LLMUnavailable(f"Could not load the audio encoder {mmproj.name}.")
        if not mtmd_cpp.mtmd_support_audio(self.ctx):
            raise LLMUnavailable(f"{mmproj.name} has no audio encoder.")
        self.sample_rate = int(mtmd_cpp.mtmd_get_audio_sample_rate(self.ctx))
        self.marker = mtmd_cpp.mtmd_default_marker().decode("utf-8")
        self.raw_format = PROMPT_FORMATS.get(name)
        self.formatter = None
        self.bos = self.llm._model.token_get_text(self.llm.token_bos())
        if self.raw_format is None:
            tmpl = self.llm.metadata.get("tokenizer.chat_template")
            if not tmpl:
                raise LLMUnavailable(f"{model.name} has no chat template.")
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter

            eos = self.llm._model.token_get_text(self.llm.token_eos())
            self.formatter = Jinja2ChatFormatter(template=tmpl, eos_token=eos, bos_token=self.bos,
                                                 add_generation_prompt=True)

    def render(self, user: str, system: str | None) -> str:
        if self.raw_format is not None:
            text = f"{system}\n\n{user}" if system else user
            return self.raw_format.format(media=self.marker, user=text)
        messages = ([{"role": "system", "content": system}] if system else []) + \
            [{"role": "user", "content": f"{self.marker}\n{user}"}]
        prompt = self.formatter(messages=messages).prompt
        if self.bos and prompt.startswith(self.bos):
            prompt = prompt[len(self.bos):]      # mtmd adds BOS itself (add_special=True)
        return prompt


@lru_cache(maxsize=1)  # one audio model in RAM at a time (laptop constraint)
def _load(name: str, n_ctx: int, n_threads: int) -> _Loaded:
    return _Loaded(name, n_ctx, n_threads)


def unload() -> None:
    """Free the audio model (benchmarks switch models; the laptop has 24 GB)."""
    _load.cache_clear()
    import gc

    gc.collect()


class LocalAudioLM:
    _lock = threading.Lock()  # llama.cpp contexts are not thread-safe (Streamlit reruns)

    def __init__(self, model: str = "voxtral-mini-3b-2507", temperature: float = 0.0,
                 n_ctx: int = 8192, n_threads: int | None = None):
        self.model = model
        self.temperature = temperature
        self.n_ctx = n_ctx
        self.n_threads = n_threads or default_threads()
        self.model_id = f"llama.cpp-mtmd/{AUDIO_MODELS.get(model, ('', model, '', ''))[1]}"

    def is_ready(self) -> bool:
        try:
            return all(p.exists() for p in audio_model_paths(self.model))
        except LLMUnavailable:
            return False

    def tokens_per_second_of_audio(self) -> float | None:
        """Measured once per model by ``chat`` (audio tokens / audio seconds)."""
        return getattr(self, "_tok_per_s", None)

    def _prefill(self, L: _Loaded, x: np.ndarray, prompt: str) -> tuple[list[int], int, dict]:
        """Reset the context and evaluate ``prompt`` with the audio at the media marker.
        Returns the token ids now in the context (audio positions included)."""
        llama_cpp, mtmd, llm = L.llama_cpp, L.mtmd, L.llm
        timings: dict[str, float] = {}
        n_audio = 0
        bitmap = mtmd.mtmd_bitmap_init_from_audio(
            len(x), x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if not bitmap:
            raise LLMUnavailable("Could not pass the audio to the model.")
        chunks = mtmd.mtmd_input_chunks_init()
        try:
            txt = mtmd.mtmd_input_text()
            raw = prompt.encode("utf-8")
            txt.text, txt.text_len = raw, len(raw)
            txt.add_special, txt.parse_special = True, True
            arr = (mtmd.mtmd_bitmap_p_ctypes * 1)(bitmap)
            rc = mtmd.mtmd_tokenize(L.ctx, chunks, ctypes.byref(txt), arr, 1)
            if rc != 0:
                raise LLMUnavailable(f"Audio prompt tokenisation failed (code {rc}).")
            llm.reset()
            llm._ctx.kv_cache_clear()
            for i in range(mtmd.mtmd_input_chunks_size(chunks)):
                ch = mtmd.mtmd_input_chunks_get(chunks, i)
                if mtmd.mtmd_input_chunk_get_type(ch) == mtmd.MTMD_INPUT_CHUNK_TYPE_TEXT:
                    n = ctypes.c_size_t()
                    ptr = mtmd.mtmd_input_chunk_get_tokens_text(ch, ctypes.byref(n))
                    toks = [ptr[j] for j in range(n.value)]
                    if llm.n_tokens + len(toks) > llm.n_ctx():
                        raise AudioBudgetExceeded(llm.n_tokens + len(toks), llm.n_ctx(), "prompt")
                    llm.eval(toks)
                    continue
                n_tok = mtmd.mtmd_input_chunk_get_n_tokens(ch)
                n_audio += n_tok
                if llm.n_tokens + n_tok > llm.n_ctx():
                    raise AudioBudgetExceeded(llm.n_tokens + n_tok, llm.n_ctx(), "audio window")
                new_past = llama_cpp.llama_pos(0)
                ta = time.time()
                rc = mtmd.mtmd_helper_eval_chunk_single(
                    L.ctx, llm._ctx.ctx, ch, llama_cpp.llama_pos(llm.n_tokens),
                    llama_cpp.llama_seq_id(0), llm.n_batch, False, ctypes.byref(new_past))
                timings["audio_encode_s"] = timings.get("audio_encode_s", 0) + time.time() - ta
                if rc != 0:
                    raise LLMUnavailable(f"Audio evaluation failed (code {rc}).")
                llm.n_tokens = new_past.value
            return llm.input_ids[: llm.n_tokens].tolist(), n_audio, timings
        finally:
            mtmd.mtmd_input_chunks_free(chunks)
            mtmd.mtmd_bitmap_free(bitmap)

    def _generate(self, L: _Loaded, tokens: list[int], json_schema: dict | None,
                  max_tokens: int) -> dict:
        # pre-flight: llama-cpp-python would silently cap max_tokens at the free context and
        # return truncated JSON after the full generation time
        if len(tokens) + max_tokens > L.llm.n_ctx():
            raise AudioBudgetExceeded(len(tokens) + max_tokens, L.llm.n_ctx())
        kwargs = {}
        if json_schema is not None:
            kwargs["grammar"] = _checked_grammar(L, json_schema)
        # llama.cpp keeps the KV cache of the longest common prefix, so the audio is not
        # re-encoded when several questions follow the same audio prefix.
        return L.llm.create_completion(prompt=tokens, max_tokens=max_tokens,
                                       temperature=self.temperature, top_p=0.95, **kwargs)

    def _audio(self, L: _Loaded, samples, sample_rate) -> np.ndarray:
        x = _resample(np.asarray(samples, dtype=np.float32), sample_rate, L.sample_rate)
        return np.ascontiguousarray(np.clip(x, -1.0, 1.0), dtype=np.float32)

    def chat(self, samples: np.ndarray, sample_rate: int, user: str,
             json_schema: dict | None = None, max_tokens: int = 600,
             system: str | None = None) -> AudioLMResponse:
        return self.chat_many(samples, sample_rate, user, [""], json_schema, max_tokens,
                              system)[0]

    @contextmanager
    def session(self, samples: np.ndarray, sample_rate: int, common: str,
                system: str | None = None):
        """Encode the audio and ``common`` ONCE, then ask several questions in turn (later
        questions may depend on earlier answers). Each question re-uses the KV prefix.

            with lm.session(x, 16000, head) as ses:
                obj, r = ses.ask_json("Write down the speech.", schema, 400)
        """
        L = _load(self.model, self.n_ctx, self.n_threads)
        x = self._audio(L, samples, sample_rate)
        split = "\u241e"  # placeholder where each question goes
        prompt = L.render(f"{common}{split}", system)
        pre, post = prompt.split(split)
        with self._lock:
            t0 = time.time()
            prefix, n_audio, timings = self._prefill(L, x, pre)
            timings["prompt_s"] = time.time() - t0
            dur = len(x) / L.sample_rate
            if dur > 0 and n_audio:
                self._tok_per_s = n_audio / dur
            yield AudioSession(self, L, prefix, post, n_audio, timings)

    def chat_many(self, samples: np.ndarray, sample_rate: int, common: str,
                  questions: list[str], json_schema: dict | None = None,
                  max_tokens: int = 600, system: str | None = None) -> list[AudioLMResponse]:
        """One audio encoding, then one answer per question (``common`` + question)."""
        with self.session(samples, sample_rate, common, system) as ses:
            return [ses.ask(q, json_schema, max_tokens) for q in questions]

    def chat_json(self, samples, sample_rate, user, json_schema, max_tokens=600,
                  system=None) -> tuple[dict, AudioLMResponse]:
        resp = self.chat(samples, sample_rate, user, json_schema=json_schema,
                         max_tokens=max_tokens, system=system)
        return parse_json(resp.text), resp


class AudioSession:
    """Questions over one encoded audio prefix (see ``LocalAudioLM.session``)."""

    def __init__(self, lm: LocalAudioLM, L: _Loaded, prefix: list[int], post: str,
                 n_audio: int, timings: dict):
        self.lm, self.L, self.prefix, self.post = lm, L, prefix, post
        self.n_audio, self.timings, self.n_asked = n_audio, dict(timings), 0

    @property
    def n_ctx(self) -> int:
        return self.L.llm.n_ctx()

    def n_tokens(self, question: str) -> int:
        """Prompt tokens this question would use (audio prefix included)."""
        return len(self.prefix) + len(self._toks(question))

    def _toks(self, question: str) -> list[int]:
        return self.L.llm.tokenize((question + self.post).encode("utf-8"), add_bos=False,
                                   special=True)

    def ask(self, question: str, json_schema: dict | None = None,
            max_tokens: int = 600) -> AudioLMResponse:
        tq = time.time()
        toks = self._toks(question)
        res = self.lm._generate(self.L, self.prefix + toks, json_schema, max_tokens)
        usage = res.get("usage", {}) or {}
        first = self.n_asked == 0
        tm = dict(self.timings) if first else {}
        tm["generate_s"] = time.time() - tq
        self.n_asked += 1
        return AudioLMResponse(
            text=res["choices"][0]["text"] or "",
            seconds=round(time.time() - tq + (self.timings.get("prompt_s", 0) if first else 0), 2),
            audio_tokens=self.n_audio if first else 0, prompt_tokens=len(self.prefix) + len(toks),
            completion_tokens=usage.get("completion_tokens"),
            timings={k: round(v, 2) for k, v in tm.items()})

    def ask_json(self, question: str, json_schema: dict,
                 max_tokens: int = 600) -> tuple[dict, AudioLMResponse]:
        r = self.ask(question, json_schema, max_tokens)
        return parse_json(r.text), r


def _checked_grammar(L: _Loaded, json_schema: dict):
    """JSON schema -> llama.cpp grammar, verified BEFORE sampling. llama.cpp returns a NULL
    sampler for a grammar it rejects (e.g. a string repetition over ~1000 characters), and
    sampling with it is an access violation that kills nothing but the call, with no message."""
    from llama_cpp.llama_grammar import LlamaGrammar, json_schema_to_gbnf

    gbnf = json_schema_to_gbnf(json.dumps(json_schema))
    vocab = L.llama_cpp.llama_model_get_vocab(L.llm.model)
    probe = L.llama_cpp.llama_sampler_init_grammar(vocab, gbnf.encode("utf-8"), b"root")
    if not probe:
        raise LLMUnavailable("The answer grammar was rejected by llama.cpp (too complex).")
    L.llama_cpp.llama_sampler_free(probe)
    return LlamaGrammar.from_string(gbnf, verbose=False)


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target or target <= 0:
        return x
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)
