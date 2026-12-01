"""Presentation Coach Service Bridge (`Models/PresentationCoach/presentation_coach_service.py`).

Integrates the 9-stage Prepared Speech Comparison & English Oral Proficiency Coach
(`psa/`, Module SO-PSA-01) into KnowledgeQuest RPG so it pairs seamlessly with Model #8
(`OralCoach`) inside `[1] PRESENTATION TRAINING`:
  - Speech recognition: faster-whisper `small.en` (int8, CPU) + Silero VAD
  - Meaning comparison: `all-MiniLM-L6-v2` + `nli-deberta-v3-small` (+ Pitch Mode & structure)
  - Optional multimodal audio-LM: Voxtral-Mini-3B GGUF via llama.cpp (toggleable)
  - English proficiency evidence: Fluency, Grammar (LanguageTool if Java 17+), Vocabulary (MTLD),
    Coherence connectors, Teacher-review pronunciation flags (never raw % confidence)
  - Stage 9 grounded report: Reuses already-loaded Stage-4 GPU `Meta-Llama-3.1-8B-Instruct`
    via `Stage4ReportLLMAdapter` (0 extra VRAM), strictly validated by `validate_report()`
    with automatic fallback to deterministic `template_report()`.
"""

from __future__ import annotations

import base64
from collections import Counter
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import uuid
import wave

PSA_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.dirname(PSA_ROOT)
REPO_ROOT = os.path.dirname(MODELS_DIR)
UPLOADS_DIR = os.path.join(PSA_ROOT, "uploads")
DEFAULT_MODEL_DIR = os.environ.get("PSA_MODEL_DIR", os.path.join(PSA_ROOT, "models", "llm"))

MAX_AUDIO_BYTES = 35 * 1024 * 1024
MAX_SCRIPT_BYTES = 8 * 1024 * 1024
RETENTION_SECONDS = 24 * 3600

_EN_STOPWORDS = set("""
a about after all also an and any are as at be because been but by can could do does
for from had has have he her his how i if in into is it its just more most my no not of
on one or our out so some than that the their them then there these they this to up us
very was we were what when which who will with would you your
""".split())

_FILLER_WORDS = {"um", "umm", "uh", "uhh", "erm", "er", "ah", "eh", "hmm", "hm", "mm", "mhm", "uhm"}

_CONNECTORS = {
    "addition": ["also", "moreover", "in addition", "furthermore", "as well", "besides", "another"],
    "contrast": ["but", "however", "on the other hand", "although", "though", "whereas", "instead", "yet"],
    "cause_effect": ["because", "so", "therefore", "as a result", "thus", "since", "due to"],
    "sequence": ["first", "firstly", "second", "secondly", "then", "next", "finally", "lastly"],
    "example": ["for example", "for instance", "such as"],
    "conclusion": ["in conclusion", "to sum up", "to conclude", "overall", "in summary", "all in all"],
}

_NEGATION_WORDS = {"no", "not", "never", "neither", "nor", "without", "cannot", "can't", "don't", "doesn't", "didn't", "isn't", "aren't", "won't"}


def _ensure_psa_path() -> None:
    if PSA_ROOT not in sys.path:
        sys.path.insert(0, PSA_ROOT)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _decode_b64_bytes(raw_b64: str | None) -> bytes:
    if not raw_b64:
        return b""
    s = str(raw_b64).strip()
    if "," in s and s[:64].lstrip().startswith("data:"):
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def _norm_toks(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", str(text or "").lower()) if len(w) > 1]


def _content_toks(text: str) -> set[str]:
    return {w for w in _norm_toks(text) if w not in _EN_STOPWORDS and len(w) > 2}


def _to_repo_url(path_str: str | None) -> str | None:
    if not path_str:
        return None
    try:
        abs_p = os.path.abspath(path_str)
        rel = os.path.relpath(abs_p, REPO_ROOT)
        if not rel.startswith("..") and os.path.isfile(abs_p):
            return "/" + rel.replace("\\", "/")
    except Exception:
        pass
    return None


def _read_wav_duration(path: Path) -> float | None:
    try:
        if _has_module("soundfile"):
            import soundfile as sf

            info = sf.info(str(path))
            return round(float(info.duration), 3)
    except Exception:
        pass
    try:
        if path.suffix.lower() == ".wav":
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 16000
                return round(frames / float(rate), 3)
    except Exception:
        pass
    return None


class Stage4ReportLLMAdapter:
    """Adapts KnowledgeQuest's loaded GPU Stage-4 Llama-3.1-8B-Instruct for `psa` Stage 9."""

    def __init__(self, llm_orchestrator):
        self.llm_orchestrator = llm_orchestrator
        stylizer = getattr(llm_orchestrator, "stylizer", None) if llm_orchestrator else None
        short = getattr(stylizer, "short_name", "Stage4-Llama3.1-8B") if stylizer else "Stage4-LLM"
        self.model_id = f"stage4/{short}"

    def is_ready(self) -> bool:
        orch = self.llm_orchestrator
        stylizer = getattr(orch, "stylizer", None) if orch else None
        return bool(stylizer is not None and stylizer.is_live())

    @staticmethod
    def _extract_schema_constraints(json_schema: dict | None) -> str:
        if not isinstance(json_schema, dict):
            return ""
        props = json_schema.get("properties") or {}
        impr_props = ((props.get("improvements") or {}).get("items") or {}).get("properties") or {}
        allowed_ids = ((impr_props.get("evidence_ids") or {}).get("items") or {}).get("enum") or []
        allowed_examples = (impr_props.get("example") or {}).get("enum") or []
        hints: list[str] = [
            "Output ONLY one valid JSON object matching keys: "
            "headline, script_comparison {text, evidence_ids}, strengths [{text, evidence_ids}], "
            "improvements [{issue, example, why_it_matters, hint, evidence_ids}], "
            "mini_challenge, encouragement. No markdown fences or extra text."
        ]
        if allowed_ids:
            hints.append(f"Allowed evidence_ids ONLY: {json.dumps(allowed_ids)}")
        if allowed_examples:
            clean_ex = [x for x in allowed_examples if x]
            hints.append(
                "Allowed verbatim example strings (or empty string \"\"): "
                + json.dumps(clean_ex[:24], ensure_ascii=False)
            )
        return "\n".join(hints)

    def chat(
        self,
        system: str,
        user: str,
        json_schema: dict | None = None,
        max_tokens: int | None = None,
    ):
        _ensure_psa_path()
        from psa.llm.providers import LLMResponse, LLMUnavailable

        orch = self.llm_orchestrator
        if orch is None:
            raise LLMUnavailable("Stage-4 LLM orchestrator is not attached.")
        if hasattr(orch, "wait_for_reload"):
            orch.wait_for_reload(timeout=20.0)
        stylizer = getattr(orch, "stylizer", None)
        if stylizer is None or not stylizer.is_live():
            raise LLMUnavailable("Stage-4 Llama-3.1-8B weights are not loaded.")

        constraints = self._extract_schema_constraints(json_schema)
        sys_msg = f"{system}\n\n{constraints}" if constraints else system
        gpu_lock = getattr(orch, "_gpu_lock", None)
        lock_cm = gpu_lock if gpu_lock is not None else contextlib.nullcontext()

        t0 = time.time()
        try:
            import torch

            with lock_cm:
                tok = stylizer.tokenizer
                mod = stylizer.model
                if tok is None or mod is None:
                    raise LLMUnavailable("Stage-4 tokenizer/model unavailable.")
                messages = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user},
                ]
                prompt_str = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                first_dev = next(mod.parameters()).device
                inputs = tok(prompt_str, return_tensors="pt").to(first_dev)
                prompt_tokens = int(inputs["input_ids"].shape[1])
                with stylizer._base_model_ctx(), torch.inference_mode():
                    out_ids = mod.generate(
                        **inputs,
                        max_new_tokens=int(max_tokens or 900),
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                gen_ids = out_ids[0][prompt_tokens:]
                raw_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
                raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.IGNORECASE)
                raw_text = re.sub(r"\s*```$", "", raw_text).strip()
                return LLMResponse(
                    text=raw_text,
                    seconds=round(time.time() - t0, 2),
                    completion_tokens=int(gen_ids.shape[0]),
                    prompt_tokens=prompt_tokens,
                    finish_reason="stop",
                )
        except LLMUnavailable:
            raise
        except Exception as exc:
            raise LLMUnavailable(f"Stage-4 generation failed: {exc}") from exc


class PresentationCoachService:
    """Backend orchestrator for Prepared Speech Comparison & Oral Proficiency (`psa/`)."""

    def __init__(self, llm_orchestrator=None, engine=None):
        self.llm_orchestrator = llm_orchestrator
        self.engine = engine
        self._lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.sessions: dict[str, dict] = {}
        os.makedirs(UPLOADS_DIR, exist_ok=True)
        self._purge_expired_uploads()

    def _purge_expired_uploads(self) -> int:
        removed = 0
        now = time.time()
        try:
            for name in os.listdir(UPLOADS_DIR):
                p = os.path.join(UPLOADS_DIR, name)
                if not os.path.isdir(p):
                    continue
                try:
                    mtime = os.path.getmtime(p)
                except OSError:
                    continue
                if now - mtime > RETENTION_SECONDS:
                    shutil.rmtree(p, ignore_errors=True)
                    removed += 1
        except OSError:
            pass
        return removed

    def _is_voxtral_ready(self) -> bool:
        if not _has_module("llama_cpp"):
            return False
        m = os.path.join(DEFAULT_MODEL_DIR, "Voxtral-Mini-3B-2507-Q4_K_M.gguf")
        mm = os.path.join(DEFAULT_MODEL_DIR, "mmproj-Voxtral-Mini-3B-2507-Q8_0.gguf")
        return os.path.isfile(m) and os.path.isfile(mm)

    def _is_local_gguf_ready(self) -> bool:
        if not _has_module("llama_cpp"):
            return False
        return os.path.isfile(os.path.join(DEFAULT_MODEL_DIR, "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf"))

    def get_status(self) -> dict:
        mods = {
            "pydantic": _has_module("pydantic"),
            "faster_whisper": _has_module("faster_whisper"),
            "silero_vad": _has_module("silero_vad"),
            "sentence_transformers": _has_module("sentence_transformers"),
            "soundfile": _has_module("soundfile"),
            "pypdf": _has_module("pypdf") or _has_module("fitz"),
            "docx": _has_module("docx"),
            "language_tool": _has_module("language_tool_python"),
            "llama_cpp": _has_module("llama_cpp"),
        }
        ffmpeg_ok = bool(shutil.which("ffmpeg"))
        java_ok = bool(shutil.which("java"))
        psa_ready = all(mods[k] for k in ("pydantic", "faster_whisper", "sentence_transformers", "soundfile"))
        voxtral_ready = self._is_voxtral_ready()
        grammar_ready = bool(mods["language_tool"] and java_ok)

        orch = self.llm_orchestrator
        stylizer = getattr(orch, "stylizer", None) if orch else None
        stage4_live = bool(stylizer is not None and stylizer.is_live())
        gguf_ready = self._is_local_gguf_ready()

        if stage4_live:
            report_llm_label = f"Stage-4 GPU ({stylizer.short_name})"
        elif gguf_ready:
            report_llm_label = "Local GGUF (Qwen3-4B)"
        else:
            report_llm_label = "Deterministic Template (Grounded)"

        missing_pkgs = []
        if not mods["pydantic"]:
            missing_pkgs.append("pydantic")
        if not mods["faster_whisper"]:
            missing_pkgs.append("faster-whisper")
        if not mods["sentence_transformers"]:
            missing_pkgs.append("sentence-transformers")
        if not mods["soundfile"]:
            missing_pkgs.append("soundfile")

        mode_label = (
            f"Full PSA ({report_llm_label})"
            if psa_ready
            else "Fallback PSA (Install requirements_kaggle.txt for NLI + Whisper)"
        )
        return {
            "online": True,
            "psa_ready": psa_ready,
            "voxtral_ready": voxtral_ready,
            "grammar_ready": grammar_ready,
            "ffmpeg_available": ffmpeg_ok,
            "java_available": java_ok,
            "stage4_llm_live": stage4_live,
            "report_llm_label": report_llm_label,
            "mode_label": mode_label,
            "modules": mods,
            "missing_packages": missing_pkgs,
            "install_cmd": "pip install -r Models/PresentationCoach/requirements_kaggle.txt",
        }

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return dict(job) if job is not None else None

    def _update_job(self, job_id: str, **kwargs) -> None:
        with self._lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(kwargs)

    def delete_session(self, session_id: str) -> dict:
        if not session_id:
            return {"deleted": False, "error": "Missing session_id"}
        with self._lock:
            sess = self.sessions.pop(session_id, None)
        target = os.path.join(UPLOADS_DIR, os.path.basename(session_id))
        if sess and sess.get("work_dir"):
            target = str(sess["work_dir"])
        if os.path.isdir(target):
            shutil.rmtree(target, ignore_errors=True)
            return {"deleted": True, "session_id": session_id}
        return {"deleted": True, "session_id": session_id}

    def start_analyze_job(
        self,
        *,
        script_text: str = "",
        script_file_b64: str | None = None,
        script_filename: str | None = None,
        title: str = "",
        audio_b64: str | None = None,
        audio_filename: str = "recording.wav",
        capture_mode: str = "upload",
        focus: str = "auto",
        tone: str = "neutral",
        use_audio_lm: bool = False,
        transcript_hint: str = "",
        live_delivery_summary: dict | None = None,
    ) -> dict:
        self._purge_expired_uploads()
        job_id = f"psajob_{uuid.uuid4().hex[:12]}"
        session_id = f"psa_{uuid.uuid4().hex[:10]}"

        initial = {
            "job_id": job_id,
            "session_id": session_id,
            "job_status": "running",
            "progress": 5,
            "step": "Preparing script & audio files...",
        }
        with self._lock:
            self.jobs[job_id] = initial

        def _worker():
            work_dir = os.path.join(UPLOADS_DIR, session_id)
            os.makedirs(work_dir, exist_ok=True)
            try:
                audio_bytes = _decode_b64_bytes(audio_b64)
                if not audio_bytes:
                    raise ValueError("No audio provided. Record in the studio or upload an audio file.")
                if len(audio_bytes) > MAX_AUDIO_BYTES:
                    raise ValueError("Audio file exceeds 35 MB limit.")

                ext = os.path.splitext(str(audio_filename or "recording.wav"))[1].lower() or ".wav"
                if len(ext) > 8 or not ext.startswith("."):
                    ext = ".wav"
                audio_path = os.path.join(work_dir, f"input{ext}")
                with open(audio_path, "wb") as fh:
                    fh.write(audio_bytes)

                script_bytes = _decode_b64_bytes(script_file_b64) if script_file_b64 else None
                if script_bytes is not None and len(script_bytes) > MAX_SCRIPT_BYTES:
                    raise ValueError("Script file exceeds 8 MB limit.")

                st = self.get_status()
                if st["psa_ready"]:
                    result = self._run_full_psa_analyze(
                        job_id=job_id,
                        session_id=session_id,
                        work_dir=work_dir,
                        audio_path=audio_path,
                        script_text=script_text,
                        script_bytes=script_bytes,
                        script_filename=script_filename,
                        title=title,
                        capture_mode=capture_mode,
                        focus=focus,
                        tone=tone,
                        use_audio_lm=bool(use_audio_lm and st["voxtral_ready"]),
                        live_delivery_summary=live_delivery_summary,
                    )
                else:
                    result = self._run_fallback_analyze(
                        job_id=job_id,
                        session_id=session_id,
                        work_dir=work_dir,
                        audio_path=audio_path,
                        script_text=script_text,
                        script_bytes=script_bytes,
                        script_filename=script_filename,
                        title=title,
                        capture_mode=capture_mode,
                        focus=focus,
                        tone=tone,
                        transcript_hint=transcript_hint,
                        missing_pkgs=st["missing_packages"],
                        live_delivery_summary=live_delivery_summary,
                    )

                self._update_job(
                    job_id,
                    job_status="done",
                    progress=100,
                    step="Presentation analysis complete!",
                    result=result,
                )
            except Exception as exc:
                self._update_job(
                    job_id,
                    job_status="error",
                    progress=0,
                    step=f"Analysis failed: {exc}",
                    error=str(exc),
                )

        threading.Thread(target=_worker, daemon=True).start()
        return dict(initial)

    def start_rerun_job(
        self,
        *,
        session_id: str,
        corrected_transcript: str | None = None,
        script_text: str | None = None,
        title: str | None = None,
        focus: str = "auto",
        tone: str = "neutral",
        use_audio_lm: bool = False,
    ) -> dict | None:
        with self._lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                return None
            sess_copy = dict(sess)

        job_id = f"psajob_{uuid.uuid4().hex[:12]}"
        initial = {
            "job_id": job_id,
            "session_id": session_id,
            "job_status": "running",
            "progress": 10,
            "step": "Re-running comparison with updated transcript / settings...",
        }
        with self._lock:
            self.jobs[job_id] = initial

        def _worker():
            try:
                st = self.get_status()
                if st["psa_ready"] and sess_copy.get("engine_mode") == "psa_full":
                    result = self._run_full_psa_rerun(
                        job_id=job_id,
                        session_id=session_id,
                        sess=sess_copy,
                        corrected_transcript=corrected_transcript,
                        script_text=script_text,
                        title=title,
                        focus=focus,
                        tone=tone,
                        use_audio_lm=bool(use_audio_lm and st["voxtral_ready"]),
                    )
                else:
                    result = self._run_fallback_analyze(
                        job_id=job_id,
                        session_id=session_id,
                        work_dir=sess_copy["work_dir"],
                        audio_path=sess_copy["audio_path"],
                        script_text=script_text if script_text is not None else sess_copy.get("script_text", ""),
                        script_bytes=None,
                        script_filename=None,
                        title=title if title is not None else sess_copy.get("title", ""),
                        capture_mode=sess_copy.get("capture_mode", "upload"),
                        focus=focus,
                        tone=tone,
                        transcript_hint=corrected_transcript if corrected_transcript is not None else sess_copy.get("transcript_text", ""),
                        missing_pkgs=st["missing_packages"],
                        live_delivery_summary=sess_copy.get("live_delivery_summary"),
                    )
                self._update_job(
                    job_id,
                    job_status="done",
                    progress=100,
                    step="Re-analysis complete!",
                    result=result,
                )
            except Exception as exc:
                self._update_job(
                    job_id,
                    job_status="error",
                    progress=0,
                    step=f"Re-analysis failed: {exc}",
                    error=str(exc),
                )

        threading.Thread(target=_worker, daemon=True).start()
        return dict(initial)

    def _build_pipeline(self, use_audio_lm: bool, focus: str):
        _ensure_psa_path()
        from psa.config import Settings
        from psa.pipeline import Pipeline

        cfg = Settings()
        cfg.storage.uploads_dir = UPLOADS_DIR
        cfg.crossmodal.enabled = bool(use_audio_lm and self._is_voxtral_ready())
        cfg.focus.mode = focus if focus in ("auto", "full", "pitch") else "auto"

        adapter = Stage4ReportLLMAdapter(self.llm_orchestrator)
        if adapter.is_ready():
            return Pipeline(
                settings=cfg,
                use_llm=True,
                llm=adapter,
                use_audio_lm=cfg.crossmodal.enabled,
            )
        if self._is_local_gguf_ready():
            return Pipeline(
                settings=cfg,
                use_llm=True,
                use_audio_lm=cfg.crossmodal.enabled,
            )
        return Pipeline(
            settings=cfg,
            use_llm=False,
            use_audio_lm=cfg.crossmodal.enabled,
        )

    def _run_full_psa_analyze(
        self,
        *,
        job_id: str,
        session_id: str,
        work_dir: str,
        audio_path: str,
        script_text: str,
        script_bytes: bytes | None,
        script_filename: str | None,
        title: str,
        capture_mode: str,
        focus: str,
        tone: str,
        use_audio_lm: bool,
        live_delivery_summary: dict | None,
    ) -> dict:
        _ensure_psa_path()
        from psa.schemas import CaptureMode, Tone
        from psa.stages.script import load_script

        if script_bytes:
            script_doc = load_script(filename=script_filename or "script.txt", data=script_bytes)
        else:
            script_doc = load_script(text=script_text or "")

        def _prog(msg: str, frac: float):
            self._update_job(job_id, progress=max(6, min(96, int(round(frac * 95)))), step=msg)

        pipe = self._build_pipeline(use_audio_lm=use_audio_lm, focus=focus)
        cap = CaptureMode.MICROPHONE if capture_mode == "microphone" else CaptureMode.UPLOAD
        tn = Tone.PLAYFUL if tone == "playful" else Tone.NEUTRAL
        res = pipe.run(
            script=script_doc,
            audio_path=audio_path,
            capture_mode=cap,
            title=title.strip() or None,
            tone=tn,
            focus=focus if focus in ("auto", "full", "pitch") else "auto",
            work_dir=work_dir,
            progress=_prog,
        )

        playable_path = res.audio.path if (res.audio and os.path.isfile(res.audio.path)) else audio_path
        with self._lock:
            self.sessions[session_id] = {
                "engine_mode": "psa_full",
                "work_dir": work_dir,
                "audio_path": playable_path,
                "script_doc": script_doc,
                "script_text": script_doc.text,
                "title": title.strip() or None,
                "focus": focus,
                "tone": tone,
                "use_audio_lm": use_audio_lm,
                "capture_mode": capture_mode,
                "original_transcript": res.transcript,
                "live_delivery_summary": live_delivery_summary,
            }
        return self._serialize_pipeline_result(
            session_id=session_id,
            res=res,
            audio_url=_to_repo_url(playable_path),
            live_delivery_summary=live_delivery_summary,
        )

    def _run_full_psa_rerun(
        self,
        *,
        job_id: str,
        session_id: str,
        sess: dict,
        corrected_transcript: str | None,
        script_text: str | None,
        title: str | None,
        focus: str,
        tone: str,
        use_audio_lm: bool,
    ) -> dict:
        _ensure_psa_path()
        from psa.schemas import CaptureMode, Tone
        from psa.stages.asr import retime_transcript
        from psa.stages.script import load_script

        script_doc = (
            load_script(text=script_text)
            if (script_text is not None and script_text.strip() != sess.get("script_text", "").strip())
            else sess["script_doc"]
        )
        orig_tr = sess.get("original_transcript")
        use_tr = orig_tr
        if (
            orig_tr is not None
            and corrected_transcript is not None
            and corrected_transcript.strip()
            and corrected_transcript.strip() != (orig_tr.text or "").strip()
        ):
            use_tr = retime_transcript(orig_tr, corrected_transcript.strip())

        def _prog(msg: str, frac: float):
            self._update_job(job_id, progress=max(10, min(96, int(round(frac * 95)))), step=msg)

        pipe = self._build_pipeline(use_audio_lm=use_audio_lm, focus=focus)
        cap = CaptureMode.MICROPHONE if sess.get("capture_mode") == "microphone" else CaptureMode.UPLOAD
        tn = Tone.PLAYFUL if tone == "playful" else Tone.NEUTRAL
        eff_title = title.strip() if (title is not None and title.strip()) else sess.get("title")
        res = pipe.run(
            script=script_doc,
            audio_path=sess["audio_path"],
            capture_mode=cap,
            title=eff_title,
            tone=tn,
            focus=focus if focus in ("auto", "full", "pitch") else "auto",
            work_dir=sess["work_dir"],
            transcript=use_tr,
            progress=_prog,
        )

        with self._lock:
            if session_id in self.sessions:
                self.sessions[session_id].update({
                    "script_doc": script_doc,
                    "script_text": script_doc.text,
                    "title": eff_title,
                    "focus": focus,
                    "tone": tone,
                    "use_audio_lm": use_audio_lm,
                    "original_transcript": res.transcript or use_tr,
                })
        return self._serialize_pipeline_result(
            session_id=session_id,
            res=res,
            audio_url=_to_repo_url(sess["audio_path"]),
            live_delivery_summary=sess.get("live_delivery_summary"),
        )

    def _serialize_pipeline_result(
        self,
        *,
        session_id: str,
        res,
        audio_url: str | None,
        live_delivery_summary: dict | None,
    ) -> dict:
        data = res.model_dump(mode="json")
        data["session_id"] = session_id
        data["engine_mode"] = "psa_full"
        data["audio_url"] = audio_url
        data["live_delivery_summary"] = live_delivery_summary
        return data

    # ------------------------------------------------------------------ Lightweight fallback when pip deps are absent
    @staticmethod
    def _extract_fallback_script_text(
        script_text: str,
        script_bytes: bytes | None,
        script_filename: str | None,
    ) -> str:
        if script_bytes:
            ext = os.path.splitext(str(script_filename or ""))[1].lower()
            if ext == ".pdf":
                for mod_name in ("pypdf", "pymupdf", "fitz"):
                    if _has_module(mod_name):
                        try:
                            if mod_name == "pypdf":
                                import io
                                from pypdf import PdfReader

                                reader = PdfReader(io.BytesIO(script_bytes))
                                return "\n\n".join((p.extract_text() or "") for p in reader.pages)
                            else:
                                doc_mod = __import__(mod_name)
                                doc = doc_mod.open(stream=script_bytes, filetype="pdf")
                                txt = "\n\n".join((doc[i].get_text("text") or "") for i in range(doc.page_count))
                                doc.close()
                                return txt
                        except Exception:
                            pass
            elif ext == ".docx" and _has_module("docx"):
                try:
                    import io
                    import docx

                    doc = docx.Document(io.BytesIO(script_bytes))
                    return "\n\n".join(p.text for p in doc.paragraphs)
                except Exception:
                    pass
            return script_bytes.decode("utf-8", errors="replace")
        return str(script_text or "")

    def _run_fallback_analyze(
        self,
        *,
        job_id: str,
        session_id: str,
        work_dir: str,
        audio_path: str,
        script_text: str,
        script_bytes: bytes | None,
        script_filename: str | None,
        title: str,
        capture_mode: str,
        focus: str,
        tone: str,
        transcript_hint: str,
        missing_pkgs: list[str],
        live_delivery_summary: dict | None,
    ) -> dict:
        self._update_job(job_id, progress=35, step="Running lightweight lexical script check...")
        raw_script = self._extract_fallback_script_text(script_text, script_bytes, script_filename)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", raw_script.replace("\r\n", "\n")) if p.strip()]
        dur_s = _read_wav_duration(Path(audio_path)) or 0.0
        audio_url = _to_repo_url(audio_path)

        install_msg = (
            "Full PSA neural models (" + ", ".join(missing_pkgs) + ") are not installed on this machine. "
            "Run: pip install -r Models/PresentationCoach/requirements_kaggle.txt"
        )
        script_sents: list[tuple[int, str, str, float]] = []
        sections: list[str] = []
        sec_idx = -1
        for p in paragraphs:
            lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
            for ln in lines:
                clean_ln = re.sub(r"^#+\s*", "", re.sub(r"^[-*•]\s+", "", ln)).strip()
                if not clean_ln:
                    continue
                is_head = bool(re.match(r"^\d+(?:\.\d+)*\.?\s+", clean_ln) or (len(clean_ln.split()) <= 7 and not re.search(r"[.!?:]$", clean_ln)))
                clean_body = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", clean_ln).strip()
                if is_head:
                    sec_idx += 1
                    sections.append(clean_body)
                    script_sents.append((max(0, sec_idx), clean_body, "heading", 0.0))
                else:
                    if sec_idx < 0:
                        sec_idx = 0
                        sections.append(" ".join(clean_body.split()[:5]))
                    for s in re.split(r"(?<=[.!?])\s+", clean_body):
                        s = s.strip()
                        if len(s.split()) >= 3:
                            script_sents.append((sec_idx, s, "other", 1.0))

        ideas = [
            {
                "id": f"S{i + 1}",
                "source": "script",
                "text": txt,
                "idea_type": kind,
                "position": i,
                "sentence_index": i,
                "sentence_text": txt,
                "weight": wt,
                "start": None,
                "end": None,
                "min_raw_probability": None,
                "section": sidx,
            }
            for i, (sidx, txt, kind, wt) in enumerate(script_sents)
        ]
        weighted_ideas = [u for u in ideas if u["weight"] > 0]

        tr_clean = str(transcript_hint or "").strip()
        tr_words = tr_clean.split()
        content_words = [w for w in tr_words if re.sub(r"[^\w']", "", w.lower()) not in _FILLER_WORDS]

        with self._lock:
            self.sessions[session_id] = {
                "engine_mode": "lightweight_fallback",
                "work_dir": work_dir,
                "audio_path": audio_path,
                "script_text": raw_script,
                "title": title.strip() or None,
                "focus": focus,
                "tone": tone,
                "capture_mode": capture_mode,
                "transcript_text": tr_clean,
                "live_delivery_summary": live_delivery_summary,
            }

        if len(weighted_ideas) < 3:
            return {
                "session_id": session_id,
                "engine_mode": "lightweight_fallback",
                "status": "insufficient",
                "warnings": [
                    f"The script contains only {len(weighted_ideas)} idea(s); at least 3 are needed.",
                    install_msg,
                ],
                "notes": [],
                "audio_url": audio_url,
                "audio": {"duration_s": dur_s, "capture_mode": capture_mode, "validation_status": "warning"},
                "script_ideas": ideas,
                "spoken_ideas": [],
                "matches": [],
                "evidence": [],
                "dimensions": [],
                "report": None,
                "timings_s": {"total": 0.1},
                "models": {"engine": "lightweight-fallback"},
                "live_delivery_summary": live_delivery_summary,
            }

        if len(content_words) < 30:
            return {
                "session_id": session_id,
                "engine_mode": "lightweight_fallback",
                "status": "insufficient",
                "warnings": [
                    f"Only {len(content_words)} recognised words are available in fallback mode (at least 30 needed).",
                    install_msg,
                ],
                "notes": ["Tip: Paste or edit your transcript in the Transcript tab on Kaggle after installing full PSA, or record in Chrome/Edge with speech recognition enabled."],
                "audio_url": audio_url,
                "audio": {"duration_s": dur_s, "capture_mode": capture_mode, "validation_status": "warning"},
                "transcript": {"language": "en", "text": tr_clean, "words": [], "model_id": "browser-speech-fallback", "corrected_by_user": False},
                "script_ideas": ideas,
                "spoken_ideas": [],
                "matches": [],
                "evidence": [],
                "dimensions": [],
                "report": None,
                "timings_s": {"total": 0.1},
                "models": {"engine": "lightweight-fallback"},
                "live_delivery_summary": live_delivery_summary,
            }

        # Tokenized words with evenly spread approximate timestamps for fallback playback jumps
        span_dur = dur_s if dur_s >= 10.0 else max(15.0, len(tr_words) * 0.45)
        step = span_dur / max(1, len(tr_words))
        word_objs = [
            {
                "text": tok,
                "start": round(i * step, 2),
                "end": round((i + 1) * step, 2),
                "raw_probability": 0.85,
                "is_filler": re.sub(r"[^\w']", "", tok.lower()) in _FILLER_WORDS,
            }
            for i, tok in enumerate(tr_words)
        ]

        sp_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", tr_clean) if len(s.strip().split()) >= 3]
        if not sp_sents:
            # Chunk into ~14-word clauses when browser SpeechRecognition omitted punctuation
            sp_sents = [" ".join(tr_words[i : i + 14]) for i in range(0, len(tr_words), 14)]

        spoken_ideas = []
        w_cursor = 0
        for j, stxt in enumerate(sp_sents):
            n_w = len(stxt.split())
            s_t = round(w_cursor * step, 2)
            e_t = round(min(span_dur, (w_cursor + n_w) * step), 2)
            w_cursor += n_w
            spoken_ideas.append({
                "id": f"O{j + 1}",
                "source": "speech",
                "text": stxt,
                "idea_type": "other",
                "position": j,
                "sentence_index": j,
                "sentence_text": stxt,
                "weight": 1.0,
                "start": s_t,
                "end": e_t,
                "min_raw_probability": 0.85,
            })

        used_spoken: set[int] = set()
        matches: list[dict] = []
        counts = Counter()
        for su in weighted_ideas:
            sc = _content_toks(su["text"])
            best_j, best_ov = None, 0.0
            for j, ou in enumerate(spoken_ideas):
                oc = _content_toks(ou["text"])
                if not sc or not oc:
                    continue
                ov = len(sc & oc) / max(1, min(len(sc), len(oc)))
                if ov > best_ov:
                    best_ov = ov
                    best_j = j
            s_neg = bool(_NEGATION_WORDS & set(_norm_toks(su["text"])))
            if best_j is not None and best_ov >= 0.45:
                o_neg = bool(_NEGATION_WORDS & set(_norm_toks(spoken_ideas[best_j]["text"])))
                if s_neg != o_neg and best_ov >= 0.55:
                    lbl = "contradiction"
                    rat = "Fallback keyword match found opposite polarity."
                elif best_ov >= 0.68:
                    lbl = "equivalent"
                    rat = "Strong lexical overlap in lightweight fallback."
                else:
                    lbl = "partial"
                    rat = "Partial lexical overlap in lightweight fallback."
                used_spoken.add(best_j)
                sp_ids = [spoken_ideas[best_j]["id"]]
            elif best_j is not None and best_ov >= 0.25:
                lbl = "uncertain"
                sp_ids = [spoken_ideas[best_j]["id"]]
                rat = "Similar keywords; NLI verification requires sentence-transformers."
            else:
                lbl = "not_detected"
                sp_ids = []
                rat = "No reliable overlap found in fallback transcript."
            counts[lbl] += 1
            matches.append({
                "script_id": su["id"],
                "spoken_ids": sp_ids,
                "label": lbl,
                "similarity": round(best_ov, 3),
                "verifier_id": "lexical-fallback",
                "rationale": rat,
                "text_label": lbl,
                "audio_label": None,
            })

        for j, ou in enumerate(spoken_ideas):
            if j not in used_spoken:
                counts["additional"] += 1
                matches.append({
                    "script_id": None,
                    "spoken_ids": [ou["id"]],
                    "label": "additional",
                    "similarity": 0.0,
                    "verifier_id": "lexical-fallback",
                    "rationale": "Spoken passage not matched to a script idea.",
                })

        total_w = max(1, len(weighted_ideas))
        covered_rate = round(counts["equivalent"] / total_w, 3)
        partial_rate = round(counts["partial"] / total_w, 3)
        adherence_lbl = (
            "Follows the script with paraphrasing"
            if covered_rate >= 0.7 and counts["contradiction"] == 0
            else ("Partially follows the script" if covered_rate + partial_rate >= 0.4 else "Substantial content variation")
        )
        adherence = {
            "n_script_ideas": len(weighted_ideas),
            "n_spoken_ideas": len(spoken_ideas),
            "label_counts": {k: counts.get(k, 0) for k in ("equivalent", "partial", "contradiction", "not_detected", "additional", "uncertain")},
            "covered_rate": covered_rate,
            "partial_rate": partial_rate,
            "not_detected_rate": round(counts["not_detected"] / total_w, 3),
            "contradiction_rate": round(counts["contradiction"] / total_w, 3),
            "uncertain_rate": round(counts["uncertain"] / total_w, 3),
            "additional_count": counts["additional"],
            "order_discordant_ratio": None,
            "organisation": "not assessable",
            "mean_lexical_overlap": None,
            "adherence_label": adherence_lbl,
            "reliability": "limited",
            "framing_note": "These indicators describe how the recording relates to the submitted script. They do not measure effort, honesty, memorisation or how much the student prepared.",
        }

        script_words_cnt = sum(len(u["text"].split()) for u in weighted_ideas)
        ratio = round((script_words_cnt / 130.0) / max(0.1, span_dur / 60.0), 1)
        eff_focus = focus if focus in ("full", "pitch") else ("pitch" if ratio >= 3.5 else "full")
        focus_dec = {
            "mode": eff_focus,
            "chosen_by": "user" if focus in ("full", "pitch") else "auto",
            "script_minutes": round(script_words_cnt / 130.0, 1),
            "recording_minutes": round(span_dur / 60.0, 1),
            "ratio": ratio,
        }
        pitch_cov = None
        if eff_focus == "pitch" and sections:
            by_id = {m["script_id"]: m for m in matches if m["script_id"]}
            sec_cards = []
            sec_counts = Counter()
            for s_i, stitle in enumerate(sections):
                sec_units = [u for u in weighted_ideas if u["section"] == s_i]
                lbls = [by_id[u["id"]]["label"] for u in sec_units if u["id"] in by_id]
                if "equivalent" in lbls:
                    sst = "covered"
                elif "contradiction" in lbls:
                    sst = "contradicted"
                elif "partial" in lbls:
                    sst = "partly"
                elif "uncertain" in lbls:
                    sst = "uncertain"
                else:
                    sst = "not_covered"
                sec_counts[sst] += 1
                sec_cards.append({
                    "section": s_i,
                    "title": stitle,
                    "status": sst,
                    "n_ideas": len(sec_units),
                    "matched_ids": [u["id"] for u in sec_units if by_id.get(u["id"], {}).get("label") in ("equivalent", "partial", "contradiction")],
                })
            cov_r = round(sec_counts["covered"] / max(1, len(sec_cards)), 3)
            pitch_cov = {
                "n_sections": len(sec_cards),
                "covered": sec_counts["covered"],
                "partly": sec_counts["partly"],
                "contradicted": sec_counts["contradicted"],
                "uncertain": sec_counts["uncertain"],
                "not_covered": sec_counts["not_covered"],
                "covered_rate": cov_r,
                "label": "Covers most sections of the presentation" if cov_r >= 0.7 else ("Covers several sections of the presentation" if cov_r >= 0.4 else "Covers few sections of the presentation"),
                "sections": sec_cards,
                "framing_note": "Compared as a pitch: each section counts as covered when at least one idea in that section is communicated.",
            }

        wpm = round(60.0 * len(content_words) / max(1.0, span_dur), 1)
        fillers_cnt = sum(1 for w in word_objs if w["is_filler"])
        low_tr = " " + " ".join(re.sub(r"[^\w']", "", w.lower()) for w in content_words) + " "
        conn_hits = []
        conn_cats = set()
        for cat, items in _CONNECTORS.items():
            for c in items:
                if f" {c} " in low_tr:
                    conn_cats.add(cat)
                    conn_hits.append(c)

        evidence = [
            {
                "id": "E1",
                "dimension": "fluency",
                "kind": "speech_rate",
                "description": "Estimated speech rate over the talk (lightweight fallback)",
                "value": wpm,
                "unit": "words per minute",
                "excerpt": None,
                "start": 0.0,
                "end": round(span_dur, 1),
                "source": "transcript+timestamps",
                "model_id": "fallback-wpm",
                "uncertain": True,
                "human_review": False,
                "observed": True,
            },
            {
                "id": "E2",
                "dimension": "coherence_organisation",
                "kind": "connectors",
                "description": (
                    f"Linking words detected ({len(conn_hits)} across {len(conn_cats)} categories): {', '.join(sorted(set(conn_hits))[:6])}"
                    if conn_hits
                    else "No common linking words (however, because, for example...) detected in transcript."
                ),
                "value": float(len(conn_hits)),
                "unit": "connectors",
                "excerpt": spoken_ideas[0]["text"] if spoken_ideas else None,
                "start": 0.0,
                "end": min(span_dur, 6.0),
                "source": "transcript",
                "model_id": "connector-list-v1",
                "uncertain": False,
                "human_review": False,
                "observed": True,
            },
        ]

        fl_band = 4 if 125 <= wpm <= 190 else (3 if 100 <= wpm <= 210 else (2 if 80 <= wpm else 1))
        co_band = min(4, 1 + len(conn_cats))
        dimensions = [
            {"dimension": "fluency", "band": fl_band, "band_label": {1: "emerging", 2: "developing", 3: "secure", 4: "strong"}[fl_band], "reliability": "limited", "calibrated": False, "evidence_ids": ["E1"], "notes": ["Estimated without Silero VAD / Whisper word timestamps."]},
            {"dimension": "grammar_accuracy", "band": None, "band_label": None, "reliability": "insufficient", "calibrated": False, "evidence_ids": [], "notes": ["Install requirements_kaggle.txt + Java 17+ for LanguageTool checks."]},
            {"dimension": "vocabulary_range", "band": None, "band_label": None, "reliability": "insufficient", "calibrated": False, "evidence_ids": [], "notes": ["Install full PSA dependencies for MTLD vocabulary analysis."]},
            {"dimension": "coherence_organisation", "band": co_band, "band_label": {1: "emerging", 2: "developing", 3: "secure", 4: "strong"}[co_band], "reliability": "limited", "calibrated": False, "evidence_ids": ["E2"], "notes": ["Connector heuristic only."]},
            {"dimension": "pronunciation_intelligibility", "band": None, "band_label": None, "reliability": "limited", "calibrated": False, "evidence_ids": [], "notes": ["Pronunciation is not scored automatically; flagged words need teacher review."]},
        ]

        missing_ids = [m["script_id"] for m in matches if m["script_id"] and m["label"] == "not_detected"]
        improvements = []
        if missing_ids:
            ex_txt = spoken_ideas[0]["text"] if spoken_ideas else None
            improvements.append({
                "issue": f"{len(missing_ids)} script idea(s) were not matched in the lightweight fallback check.",
                "example": ex_txt,
                "why_it_matters": "Key points omitted or reworded too broadly may not reach your audience.",
                "hint": "Keep bullet cues visible for your main transitions and state each core claim aloud.",
                "evidence_ids": missing_ids[:3],
            })
        if fillers_cnt >= 3:
            improvements.append({
                "issue": f"Possible frequent filled pauses ({fillers_cnt} detected in transcript).",
                "example": spoken_ideas[0]["text"] if spoken_ideas else None,
                "why_it_matters": "Replacing 'um'/'uh' with brief silent pauses keeps delivery clearer.",
                "hint": "Take a short silent breath before starting a new section.",
                "evidence_ids": ["E1"],
            })

        report = {
            "headline": "Lightweight Script & Speech Check (Install Full PSA on Kaggle for NLI + Whisper).",
            "script_comparison": {
                "text": f"{counts['equivalent']} of {len(weighted_ideas)} ideas matched lexically ({counts['partial']} partial, {counts['not_detected']} not detected).",
                "evidence_ids": [u["id"] for u in weighted_ideas[:3]],
            },
            "strengths": [
                {"text": f"Estimated speaking pace around {wpm:.0f} WPM across ~{len(content_words)} words.", "evidence_ids": ["E1"]},
            ],
            "improvements": improvements[:3],
            "mini_challenge": "State your opening thesis and two supporting points in 30 seconds without checking notes.",
            "encouragement": "Keep practising: each rehearsal makes your message clearer and easier to follow.",
            "joke": None,
            "limitations": [
                install_msg,
                "Bands are a project rubric, not an official proficiency level.",
            ],
            "generator_id": "lightweight-fallback/v1",
        }

        return {
            "session_id": session_id,
            "engine_mode": "lightweight_fallback",
            "status": "warning",
            "warnings": [install_msg],
            "notes": ["Using lightweight lexical fallback because neural PSA packages are absent locally."],
            "audio_url": audio_url,
            "audio": {
                "path": audio_path,
                "original_path": audio_path,
                "duration_s": round(span_dur, 2),
                "sample_rate": 16000,
                "channels": 1,
                "capture_mode": capture_mode,
                "validation_status": "warning",
                "warnings": [install_msg],
                "speech_segments": [],
                "speech_ratio": None,
                "rms_dbfs": None,
                "clipping_ratio": None,
                "snr_db": None,
            },
            "script": {"text": raw_script, "paragraphs": paragraphs, "source_format": "txt", "english_likelihood": 1.0, "warnings": []},
            "transcript": {"language": "en", "text": tr_clean, "words": word_objs, "model_id": "browser-speech-fallback", "corrected_by_user": False},
            "script_ideas": ideas,
            "spoken_ideas": spoken_ideas,
            "matches": matches,
            "audio_judgements": [],
            "crossmodal": None,
            "adherence": adherence,
            "evidence": evidence,
            "dimensions": dimensions,
            "report": report,
            "report_markdown": None,
            "report_info": {"fallback": "lightweight fallback mode"},
            "script_structure": {"structured": len(sections) >= 2, "sections": sections, "counts": {}},
            "focus": focus_dec,
            "pitch": pitch_cov,
            "pending": [],
            "timings_s": {"total": 0.1},
            "models": {
                "asr": "browser-speech-fallback",
                "comparison": "lexical-fallback",
                "report": "lightweight-fallback/v1",
            },
            "live_delivery_summary": live_delivery_summary,
        }
