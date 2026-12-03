"""Gemma 4 E4B Oral Explanation Verifier Service (`Models/OralVerifier/gemma4_verifier_service.py`).

Ports teammate EyaJALLOULI's single-pass multimodal `Gemma 4 E4B.ipynb` pipeline
(`google/gemma-4-E4B-it`) into an async-job backend service for Ada's Research Lab
and the Bedroom PC's 2-mode Oral Coach terminal:
  - Accepts PDF slides + student spoken audio (.wav/.mp3/PCM)
  - Segments audio into <= 30s normalized 16 kHz mono chunks (Gemma 4 hardware limit)
  - Renders selected PDF pages to Gemma 4's native visual token grid + extracted text
  - Runs single-pass multimodal reasoning (4-bit NF4 on shared Kaggle 2x T4 VRAM,
    bfloat16 when headroom >= 18 GiB, auto-retry at 140 visual tokens/page on OOM)
  - Parses claims, page citations, verdicts (CORRECT / INCORRECT / NON VERIFIABLE),
    inverted-definition diagnostics, corrections, and course quotes
  - Gracefully degrades on local PCs lacking `Gemma4ForConditionalGeneration` / CUDA
"""

from __future__ import annotations

import base64
from collections import Counter
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

import numpy as np

VERIFIER_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.dirname(VERIFIER_ROOT)
REPO_ROOT = os.path.dirname(MODELS_DIR)
RUNS_DIR = os.path.join(VERIFIER_ROOT, "runs")

DEFAULT_GEMMA4_MODEL_ID = "google/gemma-4-E4B-it"
AUDIO_SAMPLE_RATE = 16000
MAX_AUDIO_SEGMENT_S = 30.0
PATCH_SIZE_PX = 16
POOL_KERNEL = 3
TOKEN_UNIT_PX = PATCH_SIZE_PX * POOL_KERNEL  # 48 x 48 px per visual token
VISUAL_BUDGETS = (70, 140, 280, 560, 1120)
MAX_RUNS_TO_KEEP = 30
GEMMA4_BNB_SKIP_MODULES = [
    "vision_tower",
    "model.vision_tower",
    "audio_tower",
    "model.audio_tower",
    "embed_vision",
    "model.embed_vision",
    "embed_audio",
    "model.embed_audio",
    "embed_tokens_per_layer",
    "model.language_model.embed_tokens_per_layer",
    "per_layer_model_projection",
    "model.language_model.per_layer_model_projection",
    "per_layer_projection_norm",
    "model.language_model.per_layer_projection_norm",
    "lm_head",
]

VERDICTS_VALIDES = ("CORRECT", "INCORRECT", "NON VÉRIFIABLE")

_RE_STEP2 = re.compile(
    r"^[ \t]*(?:#{1,4}|\*\*)[^\n]*(?:[ÉEé]tape[ \t]*2|Step[ \t]*2|v[ée]rification|verification)",
    re.I | re.M,
)
_RE_CLAIM = re.compile(
    r"^[ \t]*(?:[-*•][ \t]*)?\**[ \t]*A[ \t]?(\d+)[ \t]*\**[ \t]*[:：.)\-–—][ \t]*\**[ \t]*(.+?)[ \t]*$",
    re.M,
)
_RE_BLOCK = re.compile(
    r"^[ \t]*#{2,5}[ \t]*\**[ \t]*A[ \t]?(\d+)\b[ \t]*\**[ \t]*[:：.\-–—]?[ \t]*(.*?)[ \t]*$",
    re.M,
)
_RE_FIELD = re.compile(
    r"^\s*(?:[-*•]\s*)?\**\s*([^:：*\n]{2,45}?)\s*\**\s*[:：]\s*\**\s*(.*?)\s*$"
)


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c)
    )


def _clean_val(val: str | None) -> str:
    v = (val or "").strip().strip("*").strip()
    v = v.strip("«»\"“”").strip()
    if v.lower() in ("", "-", "—", "–", "…", "...", "n/a", "aucun", "aucune", "néant", "none"):
        return ""
    return v


def _clean_raw_response(text: str) -> str:
    text = re.sub(r"^```(?:markdown|md)?\s*\n", "", (text or "").strip())
    return re.sub(r"\n```\s*$", "", text).replace("\r\n", "\n").strip()


def _field_kind(label: str) -> str | None:
    e = _strip_accents(label).lower().strip()
    if e.startswith("page"):
        return "page"
    if "verdict" in e:
        return "verdict"
    if e.startswith("correction"):
        return "correction"
    if e.startswith(("pourquoi", "explication", "raison", "justification", "why", "reason")):
        return "pourquoi"
    if "cours" in e or "course" in e or "slide" in e:
        return "cours"
    if e.startswith(("affirmation", "ce que", "etudiant", "l'etudiant", "claim", "student")):
        return "affirmation"
    return None


def _classify_verdict(verdict: str | None) -> str:
    t = _strip_accents(verdict or "").upper()
    if re.search(r"\bCORRECTE?\W+(?:OU\W+)?INCORRECTE?\b", t):
        return "INCONNU"
    if re.search(r"\b(?:NOT|PAS)\s+(?:INCORRECTE?|FAUSSE?|FAUX|WRONG|FALSE)\b", t):
        return "CORRECT"
    patterns = [
        (
            "INCORRECT",
            r"\bINCORRECTE?\b|\bFAUSSE?\b|\bFAUX\b|\bERRONEE?\b|\bINEXACTE?\b|PARTIELLEMENT"
            r"|\b(?:NON|PAS)[ \-](?:CONFORME|CORRECTE?|EXACTE?|JUSTE)\b|\bWRONG\b|\bFALSE\b",
        ),
        (
            "NON VÉRIFIABLE",
            r"NON[ \-]VERIFIABLE|\bUNVERIFIABLE\b|\bINVERIFIABLE\b|\bINAUDIBLE\b"
            r"|PAS DANS LE COURS|HORS (?:DU )?COURS|NOT IN (?:THE )?COURSE",
        ),
        ("CORRECT", r"\bCORRECTE?\b|\bEXACTE?\b|\bCONFORME\b|\bJUSTE\b|\bACCURATE\b|\bTRUE\b"),
    ]
    hits = []
    for label, pat in patterns:
        m = re.search(pat, t)
        if m:
            hits.append((m.start(), label))
    return min(hits)[1] if hits else "INCONNU"


def _copied_instructions(claim: dict) -> bool:
    txt = _strip_accents(
        " ".join(str(claim.get(k) or "") for k in ("page", "cours", "pourquoi", "correction"))
    ).lower()
    return any(
        m in txt
        for m in (
            "recopie la phrase",
            "numero de la page",
            "un seul des trois",
            "correct, incorrect ou",
            "correct, incorrect or",
        )
    )


def parse_gemma4_response(raw_text: str, language: str = "fr") -> dict:
    """Parses Gemma 4 E4B two-step verification Markdown into structured claim verdicts."""
    cleaned = _clean_raw_response(raw_text)
    m2 = _RE_STEP2.search(cleaned)
    part1 = cleaned[: m2.start()] if m2 else cleaned
    part2 = cleaned[m2.end() :] if m2 else cleaned

    claims_heard: dict[int, str] = {}
    for m in _RE_CLAIM.finditer(part1):
        claims_heard.setdefault(int(m.group(1)), _clean_val(m.group(2)))
    if not claims_heard:
        for m in re.finditer(r"^[ \t]*(\d+)[ \t]*[.)][ \t]+(.+?)[ \t]*$", part1, re.M):
            claims_heard.setdefault(int(m.group(1)), _clean_val(m.group(2)))

    blocks: dict[int, dict] = {}
    headers = list(_RE_BLOCK.finditer(part2))
    for k, m in enumerate(headers):
        end = headers[k + 1].start() if k + 1 < len(headers) else len(part2)
        fields: dict[str, str] = {"titre": m.group(2)}
        last_key = None
        for line in part2[m.end() : end].splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            mc = _RE_FIELD.match(line)
            key = _field_kind(mc.group(1)) if mc else None
            if key:
                fields[key], last_key = mc.group(2), key
            elif last_key:
                fields[last_key] += " " + line.strip().lstrip("-*• ").strip()
        blocks.setdefault(int(m.group(1)), fields)

    claims = []
    for n in sorted(set(claims_heard) | set(blocks)):
        b = blocks.get(n, {})
        verdict = _classify_verdict(b.get("verdict")) if n in blocks else "NON TRAITÉE"
        item = {
            "id": f"A{n}",
            "affirmation": claims_heard.get(n)
            or _clean_val(b.get("affirmation"))
            or _clean_val(b.get("titre")),
            "page": re.sub(r"(?i)^pages?\s*", "", _clean_val(b.get("page"))),
            "cours": _clean_val(b.get("cours")),
            "verdict": verdict,
            "pourquoi": _clean_val(b.get("pourquoi")),
            "correction": _clean_val(b.get("correction")),
            "probleme": "",
        }
        if not item["affirmation"]:
            item["verdict"] = "INCONNU"
            item["probleme"] = "affirmation vide"
        elif _copied_instructions(item):
            item["verdict"] = "INCONNU"
            item["probleme"] = "recopie de consigne"
        elif item["verdict"] == "NON TRAITÉE":
            item["probleme"] = "entendue mais non vérifiée (réponse tronquée ?)"
        elif item["verdict"] == "INCONNU":
            item["probleme"] = "verdict absent ou ambigu"
        claims.append(item)

    errors = [c for c in claims if c["verdict"] == "INCORRECT"]
    counts = dict(Counter(c["verdict"] for c in claims))
    no_verdict = [c for c in claims if c["verdict"] not in VERDICTS_VALIDES]
    complete = bool(claims) and not no_verdict

    alerts = []
    if not claims:
        alerts.append("Aucune affirmation structurée extraite de la réponse.")
    if no_verdict:
        alerts.append(
            f"{len(no_verdict)} affirmation(s) sans verdict exploitable: "
            + ", ".join(c["id"] for c in no_verdict)
        )
    if claims and all(c["verdict"] == "NON VÉRIFIABLE" for c in claims):
        alerts.append("Aucune affirmation rattachée aux pages sélectionnées.")
    if any("inaudible" in (c["affirmation"] or "").lower() for c in claims):
        alerts.append("Passage(s) inaudible(s) détecté(s) : parlez plus près du micro.")

    md_lines = ["## Erreurs et corrections", ""]
    if not claims:
        md_lines += ["Analyse impossible — réponse brute :", "", cleaned or "(vide)"]
    elif not errors and complete:
        md_lines += [f"Aucune erreur détectée ({len(claims)} affirmation(s) vérifiée(s)).", ""]
    else:
        for idx, err in enumerate(errors, start=1):
            md_lines += [
                f"### Erreur {idx}" + (f" — page {err['page']}" if err["page"] else ""),
                f"- **Ce que tu as dit :** « {err['affirmation'] or '?'} »",
                f"- **Pourquoi :** {err['pourquoi'] or '—'}",
                f"- **Correction :** {err['correction'] or err['cours'] or '—'}",
                "",
            ]

    return {
        "claims": claims,
        "errors": errors,
        "counts": {
            "total": len(claims),
            "correct": counts.get("CORRECT", 0),
            "incorrect": counts.get("INCORRECT", 0),
            "unverifiable": counts.get("NON VÉRIFIABLE", 0),
            "unknown": len(no_verdict),
        },
        "complete": complete,
        "alerts": alerts,
        "markdown_report": "\n".join(md_lines),
        "raw_response": cleaned,
    }


def parse_page_selection(selection: str | None, n_total: int, max_pages: int = 12) -> list[int]:
    """Parses PDF page selections like `'14-20'` or `'1-3, 7'`, capping cleanly for VRAM."""
    if n_total <= 0:
        return []
    if selection is None or not str(selection).strip():
        return list(range(1, min(n_total, 7, max_pages) + 1))

    nums = set()
    for part in str(selection).replace(" ", "").split(","):
        if not part:
            continue
        start_s, _, end_s = part.partition("-")
        try:
            a = int(start_s)
            b = int(end_s or start_s)
        except ValueError as exc:
            raise ValueError(f"Sélection de pages invalide : '{selection}'") from exc
        lo, hi = min(a, b), max(a, b)
        nums.update(range(lo, hi + 1))

    out_of_range = sorted(n for n in nums if not 1 <= n <= n_total)
    if out_of_range or not nums:
        raise ValueError(
            f"Pages hors limites ({out_of_range}) pour un PDF de {n_total} page(s)."
        )
    ordered = sorted(nums)
    return ordered[:max_pages]


def _fit_gemma_image_size(orig_w: int, orig_h: int, token_budget: int) -> tuple[int, int]:
    """Aligns dimensions to 48px Gemma 4 patch-pool grid within `token_budget` visual tokens."""
    if orig_w <= 0 or orig_h <= 0:
        return TOKEN_UNIT_PX, TOKEN_UNIT_PX
    try:
        from transformers.models.gemma4.image_processing_gemma4 import (
            get_aspect_ratio_preserving_size,
        )

        h, w = get_aspect_ratio_preserving_size(
            height=orig_h,
            width=orig_w,
            patch_size=PATCH_SIZE_PX,
            max_patches=token_budget * (POOL_KERNEL ** 2),
            pooling_kernel_size=POOL_KERNEL,
        )
        return int(w), int(h)
    except Exception:
        pass

    scale = math.sqrt((token_budget * TOKEN_UNIT_PX * TOKEN_UNIT_PX) / float(orig_w * orig_h))
    w = max(TOKEN_UNIT_PX, int(round((orig_w * scale) / TOKEN_UNIT_PX)) * TOKEN_UNIT_PX)
    h = max(TOKEN_UNIT_PX, int(round((orig_h * scale) / TOKEN_UNIT_PX)) * TOKEN_UNIT_PX)
    while (w // TOKEN_UNIT_PX) * (h // TOKEN_UNIT_PX) > token_budget:
        if w >= h and w > TOKEN_UNIT_PX:
            w -= TOKEN_UNIT_PX
        elif h > TOKEN_UNIT_PX:
            h -= TOKEN_UNIT_PX
        else:
            break
    return w, h


def _extract_clean_page_text(page, max_chars: int = 3000) -> str:
    try:
        raw = page.get_text("text", sort=True)
    except Exception:
        return ""
    raw = unicodedata.normalize("NFC", raw)
    lines = []
    for ln in raw.splitlines():
        ln = "".join(c if unicodedata.category(c)[0] != "C" else " " for c in ln)
        ln = re.sub(r"\s+", " ", ln).strip()
        if ln:
            lines.append(ln)
    return "\n".join(lines)[:max_chars]


_RETRIEVAL_STOPWORDS = frozenset({
    "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "en", "dans",
    "sur", "sous", "pour", "par", "avec", "sans", "pas", "ne", "est", "sont",
    "cest", "ce", "cet", "cette", "ces", "qui", "que", "quoi", "il", "elle",
    "ils", "elles", "on", "nous", "vous", "se", "sa", "son", "ses", "au", "aux",
    "plus", "tres", "tout", "tous", "etre", "avoir", "fait", "faire", "comme",
    "donc", "mais", "car", "si", "the", "and", "for", "are", "but", "not", "you",
    "all", "can", "was", "one", "our", "out", "has", "his", "how", "its", "may",
    "new", "now", "see", "who", "did", "with", "this", "that", "from", "have",
    "they", "what", "when", "your", "which", "there", "about", "into", "than",
    "then", "also", "been", "were", "will", "page", "slide", "cours", "course",
})


def _tokenize_for_retrieval(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]{2,}", _strip_accents(text or "").lower())
    return [t for t in toks if t not in _RETRIEVAL_STOPWORDS]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:])) if len(tokens) >= 2 else set()


def extract_all_pdf_texts(
    pdf_path: str, max_chars_per_page: int = 1600
) -> tuple[list[tuple[int, str]], int]:
    """Extracts clean text from every page of `pdf_path` for whole-course retrieval."""
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    doc = pymupdf.open(pdf_path)
    try:
        if doc.needs_pass and not doc.authenticate(""):
            raise ValueError("Ce PDF est protégé par mot de passe.")
        n_total = doc.page_count
        if n_total <= 0:
            raise ValueError("Le PDF ne contient aucune page.")
        texts = [
            (i + 1, _extract_clean_page_text(doc[i], max_chars=max_chars_per_page))
            for i in range(n_total)
        ]
        return texts, n_total
    finally:
        doc.close()


def retrieve_relevant_pages(
    page_texts: list[tuple[int, str]],
    transcript: str,
    max_pages: int = 4,
) -> list[int]:
    """Selects the most relevant PDF pages across the entire course using BM25 + bigrams."""
    if not page_texts:
        return []
    n_docs = len(page_texts)
    if all(len((txt or "").strip()) < 20 for _, txt in page_texts):
        return [pno for pno, _ in page_texts[: min(n_docs, max(max_pages, 5))]]

    doc_toks = [_tokenize_for_retrieval(txt) for _, txt in page_texts]
    doc_tf = [Counter(t) for t in doc_toks]
    doc_bi = [_bigrams(t) for t in doc_toks]
    doc_len = [len(t) for t in doc_toks]
    avgdl = sum(doc_len) / float(max(1, n_docs))

    df: Counter[str] = Counter()
    for tf in doc_tf:
        for term in tf:
            df[term] += 1

    def _score_query(q_str: str) -> list[float]:
        q_toks = _tokenize_for_retrieval(q_str)
        if not q_toks:
            return [0.0] * n_docs
        q_bi = _bigrams(q_toks)
        k1, b = 1.2, 0.75
        scores = [0.0] * n_docs
        q_unique = set(q_toks)
        for term in q_unique:
            n_q = df.get(term, 0)
            if n_q <= 0:
                continue
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            for idx in range(n_docs):
                f = doc_tf[idx].get(term, 0)
                if f <= 0:
                    continue
                dl_norm = 1.0 - b + b * (doc_len[idx] / max(1.0, avgdl))
                scores[idx] += idf * ((f * (k1 + 1.0)) / (f + k1 * dl_norm))
        if q_bi:
            for idx in range(n_docs):
                if scores[idx] > 0.0:
                    bi_hits = len(q_bi & doc_bi[idx])
                    if bi_hits > 0:
                        scores[idx] += 1.5 * bi_hits
        return scores

    total_scores = _score_query(transcript or "")
    clauses = [c.strip() for c in re.split(r"[.!?\n;]+", transcript or "") if c.strip()]
    selected_indices: list[int] = []
    if len(clauses) > 1:
        clause_peaks: list[tuple[float, int]] = []
        for cl in clauses:
            c_scores = _score_query(cl)
            best_i = max(range(n_docs), key=lambda k: c_scores[k])
            if c_scores[best_i] > 0.0:
                clause_peaks.append((c_scores[best_i], best_i))
                total_scores[best_i] += 0.6 * c_scores[best_i]
        clause_peaks.sort(key=lambda pair: pair[0], reverse=True)
        for _, best_i in clause_peaks:
            if best_i not in selected_indices:
                selected_indices.append(best_i)
                if len(selected_indices) >= max_pages:
                    break

    ranked = sorted(range(n_docs), key=lambda k: total_scores[k], reverse=True)
    for idx in ranked:
        if len(selected_indices) >= max_pages:
            break
        if total_scores[idx] > 0.0 and idx not in selected_indices:
            selected_indices.append(idx)

    if not selected_indices:
        return [pno for pno, _ in page_texts[: min(n_docs, 3)]]

    return sorted(page_texts[idx][0] for idx in selected_indices[:max_pages])


def render_pdf_pages(
    pdf_path: str,
    page_selection: str | None = None,
    token_budget: int = 140,
    max_pages: int = 12,
    max_text_chars: int = 1600,
    page_numbers_override: list[int] | None = None,
    total_pages_override: int | None = None,
    explicit_page_nums: list[int] | None = None,
) -> tuple[list[dict], int]:
    """Renders selected PDF pages as RGB PIL images aligned to Gemma 4 visual tokens."""
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    from PIL import Image

    doc = pymupdf.open(pdf_path)
    try:
        if doc.needs_pass and not doc.authenticate(""):
            raise ValueError("Ce PDF est protégé par mot de passe.")
        n_total = doc.page_count
        if n_total <= 0:
            raise ValueError("Le PDF ne contient aucune page.")
        if explicit_page_nums:
            page_nums = sorted({int(n) for n in explicit_page_nums if 1 <= int(n) <= n_total})[:max_pages]
            if not page_nums:
                page_nums = parse_page_selection(page_selection, n_total, max_pages=max_pages)
        else:
            page_nums = parse_page_selection(page_selection, n_total, max_pages=max_pages)
        use_override = bool(page_numbers_override and len(page_numbers_override) == len(page_nums))
        reported_total = (
            int(total_pages_override)
            if (total_pages_override and int(total_pages_override) >= n_total)
            else n_total
        )
        pages = []
        for idx, num in enumerate(page_nums):
            page = doc[num - 1]
            page_txt = _extract_clean_page_text(page, max_chars=max_text_chars)
            # Default 140 tokens is crisp alongside PDF text; upgrade scanned/textless slides to 280
            page_budget = 280 if (token_budget == 140 and len(page_txt) < 30) else token_budget
            w, h = _fit_gemma_image_size(round(page.rect.width), round(page.rect.height), page_budget)
            zoom = min(max(w / max(1.0, page.rect.width), h / max(1.0, page.rect.height)), 300.0 / 72.0)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            if im.size != (w, h):
                im = im.resize((w, h), Image.BILINEAR)
            pages.append({
                "numero": int(page_numbers_override[idx]) if use_override else num,
                "image": im,
                "largeur": im.width,
                "hauteur": im.height,
                "tokens": (im.width // TOKEN_UNIT_PX) * (im.height // TOKEN_UNIT_PX),
                "texte": page_txt,
            })
        return pages, reported_total
    finally:
        doc.close()


def _build_trimmed_pdf_b64(
    resolved_pdf_path: str | None,
    pdf_b64: str | None,
    page_selection: str | None,
    max_pages: int = 12,
) -> tuple[str, str | None, list[int] | None, int | None]:
    """Extracts only selected pages into a tiny sub-PDF before uploading to NB2."""
    raw_bytes = None
    if pdf_b64:
        raw_bytes = _decode_b64(pdf_b64)
    elif resolved_pdf_path and os.path.isfile(resolved_pdf_path):
        with open(resolved_pdf_path, "rb") as pf:
            raw_bytes = pf.read()
    else:
        raise RuntimeError(
            "No PDF attached — upload a course PDF before verifying on Notebook 2."
        )

    fallback_b64 = pdf_b64 or base64.b64encode(raw_bytes).decode("ascii")
    try:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf

        src = pymupdf.open(stream=raw_bytes, filetype="pdf")
        try:
            if src.needs_pass and not src.authenticate(""):
                return fallback_b64, page_selection, None, None
            n_total = src.page_count
            page_nums = parse_page_selection(page_selection, n_total, max_pages=max_pages)
            if 0 < len(page_nums) < n_total:
                dst = pymupdf.open()
                try:
                    for pno in page_nums:
                        dst.insert_pdf(src, from_page=pno - 1, to_page=pno - 1)
                    trimmed = dst.tobytes(garbage=3, deflate=True)
                finally:
                    dst.close()
                return base64.b64encode(trimmed).decode("ascii"), None, page_nums, n_total
        finally:
            src.close()
    except Exception:
        pass
    return fallback_b64, page_selection, None, None


def _decode_b64(raw_b64: str) -> bytes:
    if not raw_b64:
        return b""
    if "," in raw_b64 and raw_b64.lstrip().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    return base64.b64decode(raw_b64)


def _resample_linear(mono: np.ndarray, in_sr: int, out_sr: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    if in_sr == out_sr or in_sr <= 0 or mono.size <= 1:
        return mono.astype(np.float32, copy=False)
    try:
        import librosa

        return librosa.resample(mono, orig_sr=in_sr, target_sr=out_sr).astype(np.float32)
    except Exception:
        out_len = max(1, int(round(mono.size * (out_sr / float(in_sr)))))
        xp = np.linspace(0.0, mono.size - 1.0, mono.size, dtype=np.float32)
        x_new = np.linspace(0.0, mono.size - 1.0, out_len, dtype=np.float32)
        return np.interp(x_new, xp, mono).astype(np.float32)


def _read_wav_stdlib(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw * 8} bits")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr.astype(np.float32), int(sr)


def _split_audio_on_silences(
    mono_16k: np.ndarray, sr: int = AUDIO_SAMPLE_RATE, max_segment_s: float = MAX_AUDIO_SEGMENT_S
) -> list[np.ndarray]:
    """Splits mono audio on the quietest 50 ms pause within `[0.66*max, max-0.1s]`."""
    n_max = max(1, int(max_segment_s * sr) - int(0.1 * sr))
    n_min = max(1, min(n_max - 1, int(0.66 * max_segment_s * sr)))
    win = max(1, int(0.05 * sr))
    segments: list[np.ndarray] = []
    start = 0
    n_total = mono_16k.size
    while n_total - start > n_max:
        zone = mono_16k[start + n_min : start + n_max]
        n_win = zone.size // win
        if n_win >= 1:
            energies = (zone[: n_win * win].reshape(n_win, win) ** 2).mean(axis=1)
            cut = start + n_min + int(np.argmin(energies)) * win + win // 2
        else:
            cut = start + n_max
        segments.append(np.ascontiguousarray(mono_16k[start:cut], dtype=np.float32))
        start = cut
    segments.append(np.ascontiguousarray(mono_16k[start:], dtype=np.float32))
    if len(segments) > 1 and segments[-1].size < int(0.5 * sr):
        segments = segments[:-1]
    return segments


def load_and_segment_audio(
    audio_bytes: bytes | None = None,
    audio_path: str | None = None,
    audio_filename: str = "recording.wav",
    pcm16_b64: str | None = None,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    normalize: bool = True,
    max_segment_s: float = MAX_AUDIO_SEGMENT_S,
) -> dict:
    """Decodes student audio into mono 16 kHz float32 chunks of `<= 30s`."""
    mono = None
    in_sr = int(sample_rate or AUDIO_SAMPLE_RATE)
    decoder = "pcm16"

    if pcm16_b64:
        raw = _decode_b64(pcm16_b64)
        mono = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_path or audio_bytes:
        raw_bytes = audio_bytes
        if raw_bytes is None and audio_path:
            with open(audio_path, "rb") as f:
                raw_bytes = f.read()
        ext = os.path.splitext(audio_filename or audio_path or ".wav")[1].lower() or ".wav"
        try:
            import soundfile as sf

            sig, in_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            mono = sig.mean(axis=1).astype(np.float32)
            decoder = "soundfile"
        except Exception:
            if ext == ".wav":
                try:
                    mono, in_sr = _read_wav_stdlib(raw_bytes)
                    decoder = "wave-stdlib"
                except Exception:
                    mono = None
            if mono is None:
                # Fallback via librosa/audioread on temp file
                fd, tmp_p = tempfile.mkstemp(suffix=ext)
                os.close(fd)
                try:
                    with open(tmp_p, "wb") as tf:
                        tf.write(raw_bytes)
                    import librosa

                    y, in_sr = librosa.load(tmp_p, sr=None, mono=True)
                    mono = np.asarray(y, dtype=np.float32)
                    decoder = "librosa"
                finally:
                    if os.path.exists(tmp_p):
                        os.remove(tmp_p)
    else:
        raise ValueError("Aucun enregistrement audio fourni.")

    if mono is None or mono.size == 0:
        raise ValueError("L'audio fourni est vide.")

    mono_16k = np.ascontiguousarray(
        np.nan_to_num(_resample_linear(mono, in_sr, AUDIO_SAMPLE_RATE)),
        dtype=np.float32,
    )
    if mono_16k.size:
        mono_16k = np.ascontiguousarray(mono_16k - np.float32(np.mean(mono_16k)), dtype=np.float32)
    duration_s = float(mono_16k.size) / float(AUDIO_SAMPLE_RATE)
    peak_before = float(np.max(np.abs(mono_16k))) if mono_16k.size else 0.0
    if duration_s < 1.5:
        raise ValueError(f"Enregistrement trop court ({duration_s:.1f} s) : parlez au moins 2 secondes.")
    if peak_before < 0.005:
        raise ValueError(
            f"Aucun son détecté (crête {peak_before:.4f}) : vérifiez votre micro ou parlez plus près."
        )

    rms_db = float(20.0 * np.log10(float(np.sqrt(np.mean(mono_16k ** 2))) + 1e-12))
    frame_sz = 400
    n_frames = mono_16k.size // frame_sz
    if n_frames > 0:
        frames = mono_16k[: n_frames * frame_sz].reshape(n_frames, frame_sz)
        frame_db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
        silence_ratio = float(np.mean(frame_db < -45.0))
    else:
        silence_ratio = 0.0

    p995 = float(np.percentile(np.abs(mono_16k), 99.5)) if mono_16k.size else 0.0
    quality_warnings: list[str] = []
    if max(peak_before, p995) < 0.05:
        quality_warnings.append("Niveau sonore faible : parlez plus près du micro pour éviter les erreurs d'écoute.")
    if silence_ratio > 0.75:
        quality_warnings.append("L'enregistrement contient majoritairement du silence.")

    if normalize:
        ref = p995 if p995 >= 0.005 else peak_before
        if 0.0 < ref < 0.75:
            gain = min(15.0, 0.75 / ref)
            mono_16k = np.ascontiguousarray(
                np.clip(mono_16k * np.float32(gain), -0.98, 0.98),
                dtype=np.float32,
            )

    print(
        f"[Gemma4 Audio] dur={duration_s:.2f}s | peak={peak_before:.4f} | p995={p995:.4f} | "
        f"rms={rms_db:.1f}dB | silence={silence_ratio:.2f} | decoder={decoder}",
        flush=True,
    )
    segments = _split_audio_on_silences(mono_16k, AUDIO_SAMPLE_RATE, max_segment_s)
    return {
        "segments": segments,
        "duration_s": round(duration_s, 2),
        "peak_before": round(peak_before, 4),
        "rms_db": round(rms_db, 1),
        "silence_ratio": round(silence_ratio, 3),
        "quality_warnings": quality_warnings,
        "decoder": decoder,
    }


def build_gemma4_listen_prompt(language: str = "fr") -> str:
    """Blind audio-only ASR prompt (zero course context so Gemma 4 never copies slides)."""
    if str(language).lower().startswith("en"):
        return (
            "Transcribe verbatim in English what the student says in this audio. "
            "Do not add words that were not spoken, do not fix factual errors or negations, and do not invent anything. "
            'Output only the raw transcript (or "[inaudible]" if no speech is intelligible).'
        )
    return (
        "Transcris mot à mot en français ce que dit l'étudiant dans cet audio. "
        "N'ajoute aucun mot absent de l'audio, ne corrige aucune erreur factuelle ou négation, et n'invente rien. "
        "Écris uniquement la transcription brute (ou « [inaudible] » si aucune parole n'est compréhensible)."
    )


def _clean_heard_transcript(text: str) -> str:
    t = _clean_raw_response(text)
    t = re.sub(r"^(?:transcription|transcript|audio|student)\s*[:：]\s*", "", t, flags=re.I).strip()
    return t.strip("«»\"“”").strip()


def build_gemma4_verify_prompt(
    n_pages: int,
    heard_transcript: str,
    total_pages: int = 0,
    include_pdf_text: bool = True,
    language: str = "fr",
) -> tuple[str, str, str]:
    """Verification prompt locking Pass 1's verbatim audio transcript against matched course slides."""
    transcript_clean = str(heard_transcript or "").strip()
    tot_hint = f" (sur {total_pages} pages au total)" if (total_pages and not str(language).lower().startswith("en")) else (
        f" (out of {total_pages} total)" if total_pages else ""
    )
    if str(language).lower().startswith("en"):
        sys_prompt = "You are a rigorous expert teacher. Always respond in English."
        text_aid = " Extracted PDF text is below each slide image for exact quotes." if include_pdf_text else ""
        inst = f"""Verify the student's spoken transcript below against the {n_pages} matched course slide(s) above{tot_hint}.{text_aid}

LOCKED STUDENT SPOKEN TRANSCRIPT (NEVER alter, soften, or rewrite to match the slides):
\"\"\"{transcript_clean}\"\"\"

Follow these two steps strictly, then stop after the last claim:
STEP 1 — CLAIMS: Split the locked transcript above into atomic claims (A1, A2...) using the student's exact words. Keep mistakes, negations, and wrong terms intact.
STEP 2 — VERIFY: For every claim from Step 1:
1. Find the relevant course page above (or "—" if absent from slides) and quote <= 15 exact words from the course.
2. Compare strictly word-for-word against the course:
   - Watch closely for negation flips ("is" vs "is NOT", "always" vs "never"), swapped concepts/definitions (EACH swapped claim is INCORRECT), wrong examples, or wrong numbers.
   - If the claim contradicts the slides -> INCORRECT.
   - If the claim is completely off-topic or unsupported by any slide -> UNVERIFIABLE.
   - Only mark CORRECT when meaning and polarity strictly match the course. Never penalize omitted points.
3. Give one verdict: CORRECT, INCORRECT, or UNVERIFIABLE.
4. Keep Why and Correction to max 1 concise sentence (or "—" if not INCORRECT).

FORMAT:
## Step 1 — Student Claims
A1: "..."

## Step 2 — Verification

### A1
- **Page:** ...
- **Course says:** "..."
- **Verdict:** CORRECT, INCORRECT or UNVERIFIABLE
- **Why:** ...
- **Correction:** ..."""
        prefix = '## Step 1 — Student Claims\nA1: "'
        return sys_prompt, inst, prefix

    sys_prompt = "Tu es un enseignant expert et rigoureux. Tu réponds toujours en français."
    aide_texte = " Le texte extrait du PDF sous chaque image sert à citer exactement." if include_pdf_text else ""
    inst = f"""Vérifie la transcription orale de l'étudiant ci-dessous à partir des {n_pages} page(s) du cours ci-dessus{tot_hint}.{aide_texte}

PROPOS EXACTS DE L'ÉTUDIANT (NE JAMAIS modifier, corriger ni réécrire d'après le cours) :
« {transcript_clean} »

Travaille en deux étapes puis arrête-toi aussitôt après la dernière affirmation :
ÉTAPE 1 — AFFIRMATIONS : Découpe les propos exacts ci-dessus en affirmations (A1, A2…) en gardant strictement les mots, négations et erreurs de l'étudiant.
ÉTAPE 2 — VÉRIFICATION : Pour chaque affirmation de l'étape 1 :
1. Trouve la page correspondante (ou « — » si absente du cours) et cite un court extrait exact (<= 15 mots).
2. Compare strictement mot à mot avec le cours :
   - Surveille particulièrement les négations inversées (« est » vs « n'est PAS », « toujours » vs « jamais »), les concepts/définitions inversés (chaque affirmation inversée est INCORRECT), les mauvais exemples ou chiffres faux.
   - Si l'affirmation contredit le cours -> INCORRECT.
   - Si l'affirmation est hors cours ou sans rapport avec les slides -> NON VÉRIFIABLE.
   - Ne marque CORRECT que si le sens ET la polarité (affirmatif/négatif) correspondent strictement. Ne signale aucun oubli.
3. Donne un seul verdict : CORRECT, INCORRECT ou NON VÉRIFIABLE.
4. Limite Pourquoi et Correction à 1 phrase concise max (« — » si ce n'est pas INCORRECT).

FORMAT :
## Étape 1 — Affirmations de l'étudiant
A1 : « … »

## Étape 2 — Vérification

### A1
- **Page :** …
- **Le cours dit :** « … »
- **Verdict :** CORRECT, INCORRECT ou NON VÉRIFIABLE
- **Pourquoi :** …
- **Correction :** …"""
    prefix = "## Étape 1 — Affirmations de l'étudiant\nA1 : «"
    return sys_prompt, inst, prefix


def build_gemma4_prompt(
    n_pages: int,
    n_audio_parts: int = 1,
    include_pdf_text: bool = True,
    language: str = "fr",
) -> tuple[str, str, str]:
    """Returns `(system_prompt, user_instruction, response_prefix)`."""
    if str(language).lower().startswith("en"):
        sys_prompt = "You are a rigorous expert teacher. Always respond in English."
        parts_txt = "" if n_audio_parts == 1 else f" ({n_audio_parts} parts)"
        text_aid = " Extracted PDF text is below each slide image for exact quotes." if include_pdf_text else ""
        inst = f"""Verify the student's spoken explanation against the {n_pages} course slide(s) above.{text_aid}
The audio below{parts_txt} is the student's explanation.

Follow these two steps strictly, then stop immediately after the last claim:
STEP 1 — LISTEN: Transcribe each spoken claim in order (A1, A2...) faithfully, without inventing anything. Use "[inaudible]" if unclear.
STEP 2 — VERIFY: For every claim from Step 1:
1. Find the slide page and give a short exact quote (<= 15 words).
2. Compare word-for-word against the course (definitions, numbers, examples, and inverted/swapped concepts between two terms — each swapped claim is INCORRECT). Never penalize omissions.
3. Give one verdict: CORRECT, INCORRECT, or UNVERIFIABLE.
4. Keep Why and Correction to max 1 concise sentence (or "—" if not INCORRECT).

FORMAT:
## Step 1 — Student Claims
A1: "..."

## Step 2 — Verification

### A1
- **Page:** ...
- **Course says:** "..."
- **Verdict:** CORRECT, INCORRECT or UNVERIFIABLE
- **Why:** ...
- **Correction:** ..."""
        prefix = '## Step 1 — Student Claims\nA1: "'
        return sys_prompt, inst, prefix

    sys_prompt = "Tu es un enseignant expert et rigoureux. Tu réponds toujours en français."
    parties = "" if n_audio_parts == 1 else f" ({n_audio_parts} parties)"
    aide_texte = " Le texte extrait du PDF sous chaque image sert à citer exactement." if include_pdf_text else ""
    inst = f"""Vérifie l'explication orale de l'étudiant à partir des {n_pages} slide(s) ci-dessus.{aide_texte}
L'audio ci-dessous{parties} est l'explication de l'étudiant.

Travaille en deux étapes puis arrête-toi aussitôt après la dernière affirmation :
ÉTAPE 1 — ÉCOUTE : Liste fidèlement chaque affirmation orale (A1, A2…) sans rien inventer (« [inaudible] » si flou).
ÉTAPE 2 — VÉRIFICATION : Pour chaque affirmation de l'étape 1 :
1. Trouve la page et cite un court extrait exact du cours (<= 15 mots).
2. Compare mot à mot (définitions, chiffres, exemples, et surtout notions inversées entre deux concepts — chaque affirmation inversée est INCORRECT). Ne signale aucun oubli.
3. Donne un seul verdict : CORRECT, INCORRECT ou NON VÉRIFIABLE.
4. Limite Pourquoi et Correction à 1 phrase concise max (« — » si ce n'est pas INCORRECT).

FORMAT :
## Étape 1 — Affirmations de l'étudiant
A1 : « … »

## Étape 2 — Vérification

### A1
- **Page :** …
- **Le cours dit :** « … »
- **Verdict :** CORRECT, INCORRECT ou NON VÉRIFIABLE
- **Pourquoi :** …
- **Correction :** …"""
    prefix = "## Étape 1 — Affirmations de l'étudiant\nA1 : «"
    return sys_prompt, inst, prefix


def has_gemma4_support() -> tuple[bool, str]:
    try:
        import transformers

        ver = getattr(transformers, "__version__", "unknown")
        ok = hasattr(transformers, "Gemma4ForConditionalGeneration")
        if not ok:
            try:
                from transformers import Gemma4ForConditionalGeneration  # noqa: F401

                ok = True
            except Exception:
                ok = False
        return ok, ver
    except Exception:
        return False, "not-installed"


def _free_cuda_gib_per_gpu() -> list[tuple[int, float]]:
    out = []
    try:
        import torch

        if not torch.cuda.is_available():
            return out
        for i in range(torch.cuda.device_count()):
            try:
                free_b, _ = torch.cuda.mem_get_info(i)
                out.append((i, free_b / (1024.0 ** 3)))
            except Exception:
                out.append((i, 0.0))
    except Exception:
        pass
    return out


def _release_cuda_memory() -> None:
    """Runs garbage collection and releases unused CUDA cache/IPC handles."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _is_pre_ampere_gpu() -> bool:
    """Returns True when any active CUDA device is pre-Ampere (e.g. Tesla T4, sm_75)."""
    try:
        import torch

        return torch.cuda.is_available() and any(
            torch.cuda.get_device_properties(i).major < 8
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False


def _bnb_compute_dtype(torch_mod):
    """Uses BF16 compute for Gemma 4 4-bit (avoids FP16 outlier overflow in audio/residual layers)."""
    try:
        if torch_mod.cuda.is_available():
            probe = torch_mod.zeros((2, 2), device="cuda:0", dtype=torch_mod.bfloat16)
            _ = (probe @ probe).sum()
            return torch_mod.bfloat16
    except Exception:
        pass
    return torch_mod.float16


def _submodule_float_dtype(model, attr_path: str, default_dtype):
    """Returns the floating parameter dtype of a dotted submodule (e.g. `model.audio_tower`)."""
    cur = model
    for part in (attr_path or "").split("."):
        if not part:
            continue
        cur = getattr(cur, part, None)
        if cur is None:
            return default_dtype
    try:
        for p in cur.parameters():
            if p.is_floating_point():
                return p.dtype
    except Exception:
        pass
    return default_dtype


def _apply_t4_sdpa_fix() -> None:
    """Disables GQA-in-SDPA on pre-Ampere (T4 Turing) GPUs to prevent linear-memory SDPA kernels."""
    try:
        if _is_pre_ampere_gpu():
            import transformers.integrations.sdpa_attention as _sdpa

            _sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False
    except Exception:
        pass


def _build_gpu_max_mem(gpu_free: list[tuple[int, float]], reserve_gib: float) -> dict[int, str]:
    """Builds `max_memory` excluding GPUs without meaningful headroom above `reserve_gib`."""
    return {
        i: f"{free - reserve_gib:.2f}GiB"
        for i, free in gpu_free
        if free > reserve_gib + 0.8
    }


def _resolve_preload_precision(
    precision_mode: str,
    gpu_free: list[tuple[int, float]],
    is_pre_ampere: bool | None = None,
) -> str:
    """Picks 4-bit NF4 on < 19 GiB VRAM or pre-Ampere GPUs (e.g. T4), and native BF16 on Ampere+."""
    mode = str(precision_mode or "auto").strip().lower()
    if mode in ("4bit", "4-bit", "nf4"):
        return "4bit"
    if mode in ("bf16", "bfloat16"):
        return "bf16"
    total_free = sum(f for _, f in (gpu_free or []))
    if is_pre_ampere is None:
        is_pre_ampere = _is_pre_ampere_gpu()
    return "4bit" if (total_free < 19.0 or is_pre_ampere) else "bf16"


def _ensure_bitsandbytes() -> bool:
    """Ensures `bitsandbytes` is importable for fast single-GPU 4-bit NF4 on Colab/Kaggle T4."""
    if importlib.util.find_spec("bitsandbytes") is not None:
        return True
    print("[Gemma4] Installing bitsandbytes for fast 4-bit NF4 T4 inference...", flush=True)
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "bitsandbytes"]
        )
        importlib.invalidate_caches()
        return importlib.util.find_spec("bitsandbytes") is not None
    except Exception as exc:
        print(f"[Gemma4] WARNING: auto-install of bitsandbytes failed ({exc}).", flush=True)
        return False


def compute_max_new_tokens(duration_s: float) -> int:
    """Scales generation token cap to spoken audio length instead of always allocating 2048."""
    return min(1024, max(320, int(round(max(0.0, float(duration_s)) * 24.0)) + 220))


def _collect_eos_ids(model, processor) -> list[int] | None:
    """Collects all turn-end and EOS token IDs so greedy decoding stops immediately when done."""
    ids: set[int] = set()
    tok = getattr(processor, "tokenizer", None)
    unk_id = getattr(tok, "unk_token_id", None) if tok is not None else None
    raw_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for item in (raw_eos if isinstance(raw_eos, (list, tuple, set)) else [raw_eos]):
        if isinstance(item, int) and item >= 0:
            ids.add(item)
    if tok is not None:
        tok_eos = getattr(tok, "eos_token_id", None)
        if isinstance(tok_eos, int) and tok_eos >= 0:
            ids.add(tok_eos)
        for special in ("<turn|>", "<end_of_turn>"):
            try:
                tid = tok.convert_tokens_to_ids(special)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    ids.add(tid)
            except Exception:
                pass
    return sorted(ids) if ids else None


def _ensure_last_token_logits_only(model) -> None:
    """Avoids computing 262k-vocab logits for prompt positions when `logits_to_keep` is unsupported."""
    try:
        if "logits_to_keep" in inspect.signature(model.forward).parameters:
            return
        if hasattr(model, "lm_head") and not getattr(model.lm_head, "_gemma4_last_tok_hook", False):
            def _slice_last_tok(_module, args):
                states = args[0]
                if hasattr(states, "dim") and states.dim() == 3 and states.shape[1] > 1:
                    return (states[:, -1:, :],) + args[1:]
                return None

            model.lm_head.register_forward_pre_hook(_slice_last_tok)
            model.lm_head._gemma4_last_tok_hook = True
    except Exception:
        pass


class _ProgressStreamer:
    """Zero-sync token progress counter reporting live tok/s and prefill latency."""

    def __init__(self, on_progress: Callable[[int, str], None], prec_label: str = "4-bit"):
        self.on_progress = on_progress
        self.prec_label = prec_label
        self.t_start = time.perf_counter()
        self.t_first: float | None = None
        self.n_tokens = 0
        self._seen_prompt = False
        self._last_report_t = 0.0
        self._last_report_tok = 0

    def put(self, value) -> None:
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        now = time.perf_counter()
        if self.t_first is None:
            self.t_first = now
        step_tok = int(value.numel()) if hasattr(value, "numel") else 1
        self.n_tokens += max(1, step_tok)
        if (
            self.n_tokens == 1
            or (self.n_tokens // 8) > (self._last_report_tok // 8)
            or (now - self._last_report_t) >= 1.2
        ):
            self._last_report_tok = self.n_tokens
            self._last_report_t = now
            ttft = self.t_first - self.t_start
            dt_dec = max(1e-3, now - self.t_first)
            tps = (self.n_tokens / dt_dec) if self.n_tokens > 1 else 0.0
            pct = min(96, 68 + int(self.n_tokens / 18))
            self.on_progress(
                pct,
                f"Gemma 4 ({self.prec_label}): {self.n_tokens} tok, {tps:.1f} tok/s (prefill {ttft:.1f}s)...",
            )

    def end(self) -> None:
        pass


def _normalize_worker_url(url: str | None) -> str:
    u = str(url or "").strip().rstrip("/")
    if not u:
        return ""
    if not (u.lower().startswith("http://") or u.lower().startswith("https://")):
        u = "https://" + u
    u = re.sub(r"/api/oral_verifier(?:/.*)?$", "", u, flags=re.I)
    return u.rstrip("/")


def _remote_request_json(url: str, payload: dict | None = None, timeout: float = 15.0) -> dict:
    headers = {
        "User-Agent": "KnowledgeQuest-RPG/1.0",
        "Accept": "application/json",
    }
    data = None
    method = "GET"
    if payload is not None:
        method = "POST"
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:260]
        except Exception:
            detail = str(exc)
        raise RuntimeError(f"NB2 HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"NB2 connection error: {exc}") from exc


class OralExplanationVerifierService:
    """Async job manager executing Gemma 4 E4B oral verification (with safe local fallback)."""

    def __init__(
        self,
        llm_orchestrator=None,
        oral_coach_service=None,
        engine=None,
        remote_worker_url: str | None = None,
        keep_model_loaded: bool = False,
        precision_mode: str = "auto",
    ):
        self.llm_orchestrator = llm_orchestrator
        self.oral_coach_service = oral_coach_service
        self.engine = engine
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.remote_worker_url = _normalize_worker_url(
            remote_worker_url or os.environ.get("GEMMA4_WORKER_URL", "")
        )
        self.keep_model_loaded = bool(keep_model_loaded)
        self.precision_mode = str(precision_mode or "auto").strip().lower()
        self._cached_model = None
        self._cached_processor = None
        self._cached_precision = None
        self._cached_offloaded = 0
        self._pdf_cache: dict[str, str] = {}
        self._remote_cached_hashes: dict[str, set[str]] = {}

    def set_remote_worker_url(self, url: str | None) -> str:
        norm = _normalize_worker_url(url)
        with self._lock:
            self.remote_worker_url = norm
        return norm

    def _cache_pdf_bytes(self, sha256_hex: str, raw_pdf: bytes) -> str:
        """Caches up to 6 uploaded course PDFs on disk keyed by SHA-256 for reuse."""
        if not sha256_hex:
            fd, path = tempfile.mkstemp(suffix=".pdf")
            os.close(fd)
            with open(path, "wb") as pf:
                pf.write(raw_pdf)
            return path
        with self._lock:
            existing = self._pdf_cache.get(sha256_hex)
            if existing and os.path.isfile(existing):
                return existing
        fd, path = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        with open(path, "wb") as pf:
            pf.write(raw_pdf)
        evicted: list[str] = []
        with self._lock:
            self._pdf_cache[sha256_hex] = path
            while len(self._pdf_cache) > 6:
                oldest_key = next(iter(self._pdf_cache))
                old_p = self._pdf_cache.pop(oldest_key)
                if old_p != path:
                    evicted.append(old_p)
        for old_p in evicted:
            try:
                if os.path.isfile(old_p):
                    os.remove(old_p)
            except Exception:
                pass
        return path

    def _get_cached_pdf_path(self, sha256_hex: str | None) -> str | None:
        if not sha256_hex:
            return None
        with self._lock:
            path = self._pdf_cache.get(sha256_hex)
            if path and os.path.isfile(path):
                return path
            self._pdf_cache.pop(sha256_hex, None)
        return None

    def _load_gemma4_model(
        self,
        chosen_precision: str,
        gpu_free: list[tuple[int, float]],
        allow_bf16_fallback: bool = True,
    ) -> tuple[object, str, int, list[str]]:
        import torch
        from transformers import Gemma4ForConditionalGeneration

        attn_impl = {
            "text_config": "sdpa",
            "vision_config": "sdpa",
            "audio_config": "eager",
        }
        model = None
        prec_label = "bfloat16"

        if chosen_precision == "4bit":
            try:
                if not _ensure_bitsandbytes():
                    raise RuntimeError("bitsandbytes package unavailable")
                from transformers import BitsAndBytesConfig

                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=_bnb_compute_dtype(torch),
                    llm_int8_skip_modules=GEMMA4_BNB_SKIP_MODULES,
                )
                load_kwargs = {
                    "quantization_config": bnb_cfg,
                    "dtype": torch.bfloat16,
                    "attn_implementation": attn_impl,
                }
                best_idx, best_free = max(gpu_free, key=lambda x: x[1]) if gpu_free else (0, 0.0)
                if best_free >= 10.5:
                    load_kwargs["device_map"] = {"": f"cuda:{best_idx}"}
                else:
                    load_kwargs["device_map"] = "auto"
                    max_mem_4b = _build_gpu_max_mem(gpu_free, reserve_gib=1.6)
                    if max_mem_4b:
                        load_kwargs["max_memory"] = max_mem_4b
                model = Gemma4ForConditionalGeneration.from_pretrained(
                    DEFAULT_GEMMA4_MODEL_ID,
                    **load_kwargs,
                )
                prec_label = "4-bit NF4"
            except Exception as exc:
                if not allow_bf16_fallback:
                    raise
                print(
                    f"[Gemma4] WARNING: 4-bit NF4 load failed ({exc}); falling back to bfloat16...",
                    flush=True,
                )
                model = None
                _release_cuda_memory()

        if model is None:
            max_mem = _build_gpu_max_mem(gpu_free, reserve_gib=2.5)
            bf16_kwargs = {
                "device_map": "auto",
                "attn_implementation": attn_impl,
                "dtype": torch.bfloat16,
            }
            if max_mem:
                bf16_kwargs["max_memory"] = max_mem
            model = Gemma4ForConditionalGeneration.from_pretrained(
                DEFAULT_GEMMA4_MODEL_ID,
                **bf16_kwargs,
            )
            prec_label = "bfloat16"

        model.eval()
        _ensure_last_token_logits_only(model)
        dev_map = getattr(model, "hf_device_map", {}) or {}
        devs = (
            sorted({str(v) for v in dev_map.values()})
            if dev_map
            else [str(next(model.parameters()).device)]
        )
        offloaded = sum(1 for v in dev_map.values() if str(v).lower() in ("cpu", "disk"))
        audio_dt = _submodule_float_dtype(model, "model.audio_tower", torch.bfloat16)
        n_4bit = sum(1 for m in model.modules() if "4bit" in type(m).__name__.lower())
        print(
            f"[Gemma4] Loaded {prec_label} | audio_tower={audio_dt} | 4bit_layers={n_4bit} | offloaded={offloaded}",
            flush=True,
        )
        return model, prec_label, offloaded, devs

    def _preload_gemma4_unlocked(self, precision: str | None = None) -> dict:
        if self._cached_model is not None and self._cached_processor is not None:
            return {
                "loaded": True,
                "precision": self._cached_precision or "bfloat16",
                "model_id": DEFAULT_GEMMA4_MODEL_ID,
                "offloaded_modules": self._cached_offloaded,
                "free_vram": _free_cuda_gib_per_gpu(),
            }
        from transformers import AutoProcessor

        _apply_t4_sdpa_fix()
        _release_cuda_memory()
        gpu_free = _free_cuda_gib_per_gpu()
        chosen = _resolve_preload_precision(precision or self.precision_mode, gpu_free)
        processor = AutoProcessor.from_pretrained(DEFAULT_GEMMA4_MODEL_ID)
        model, prec_label, offloaded, devs = self._load_gemma4_model(
            chosen, gpu_free, allow_bf16_fallback=True
        )
        self._cached_model = model
        self._cached_processor = processor
        self._cached_precision = prec_label
        self._cached_offloaded = offloaded
        free_after = _free_cuda_gib_per_gpu()
        print(
            f"[Gemma4] Pre-loaded {prec_label} on devices={devs} | "
            f"free VRAM={[(i, round(f, 2)) for i, f in free_after]}",
            flush=True,
        )
        if offloaded > 0:
            print(
                f"[Gemma4] WARNING: {offloaded} module(s) offloaded to CPU/disk — inference will be slow! "
                "Install bitsandbytes or pass --precision 4bit on single-GPU T4.",
                flush=True,
            )
        return {
            "loaded": True,
            "precision": prec_label,
            "model_id": DEFAULT_GEMMA4_MODEL_ID,
            "devices": devs,
            "offloaded_modules": offloaded,
            "free_vram": free_after,
        }

    def preload_gemma4(self, precision: str | None = None) -> dict:
        """Pre-loads Gemma 4 E4B (auto-selecting 4-bit on T4 or BF16 on Ampere+) and keeps it resident."""
        with self._infer_lock:
            return self._preload_gemma4_unlocked(precision=precision)

    def preload_gemma4_bf16(self) -> dict:
        """Pre-loads Gemma 4 E4B in native bfloat16 and keeps it resident across requests."""
        return self.preload_gemma4(precision="bf16")

    def _local_runtime_info(self) -> tuple[bool, str, list[tuple[int, float]], float, bool]:
        gemma_ok, tf_ver = has_gemma4_support()
        gpu_free = _free_cuda_gib_per_gpu()
        total_free_gib = round(sum(g[1] for g in gpu_free), 2)
        has_pdf_lib = (
            importlib.util.find_spec("pymupdf") is not None
            or importlib.util.find_spec("fitz") is not None
        )
        return gemma_ok, tf_ver, gpu_free, total_free_gib, has_pdf_lib

    def get_status(self, active_course_meta: dict | None = None) -> dict:
        meta = active_course_meta or {}
        pdf_rel = meta.get("source_pdf_path")
        has_active_pdf = bool(pdf_rel and os.path.isfile(os.path.join(REPO_ROOT, pdf_rel)))
        active_fields = {
            "active_course_title": meta.get("course_title", ""),
            "active_pdf_path": pdf_rel if has_active_pdf else None,
            "active_source_file": meta.get("source_file", ""),
            "active_total_pages": int(meta.get("source_total_pages") or 0),
        }

        with self._lock:
            worker_url = self.remote_worker_url

        if worker_url:
            try:
                rem = _remote_request_json(f"{worker_url}/api/oral_verifier/status", timeout=2.5)
                model_loaded = bool(rem.get("model_loaded", False))
                gemma_rem = bool(rem.get("gemma4_supported", True))
                rem_prec = str(rem.get("precision") or "")
                rem_offloaded = int(rem.get("offloaded_modules") or 0)
                if rem_offloaded > 0:
                    rem_label = "Gemma 4 E4B (NB2 CPU OFFLOAD — SLOW!)"
                elif "4-bit" in rem_prec.lower():
                    rem_label = "Gemma 4 E4B (NB2 Remote 4-bit)"
                elif rem_prec:
                    rem_label = f"Gemma 4 E4B (NB2 Remote {rem_prec})"
                elif gemma_rem:
                    rem_label = "Gemma 4 E4B (NB2 Remote Ready)"
                else:
                    rem_label = "NB2 Remote Worker"
                return {
                    "model_id": rem.get("model_id") or DEFAULT_GEMMA4_MODEL_ID,
                    "gemma4_supported": gemma_rem,
                    "transformers_version": str(rem.get("transformers_version", "")),
                    "cuda_available": bool(rem.get("cuda_available", True)),
                    "total_free_vram_gib": rem.get("total_free_vram_gib", 0),
                    "model_loaded": model_loaded,
                    "precision": rem_prec,
                    "offloaded_modules": rem_offloaded,
                    "pymupdf_available": bool(rem.get("pymupdf_available", True)),
                    **active_fields,
                    "remote_worker_url": worker_url,
                    "remote_online": True,
                    "mode_label": rem_label,
                }
            except Exception as exc:
                gemma_ok, tf_ver, gpu_free, total_free_gib, has_pdf_lib = self._local_runtime_info()
                return {
                    "model_id": DEFAULT_GEMMA4_MODEL_ID,
                    "gemma4_supported": gemma_ok,
                    "transformers_version": tf_ver,
                    "cuda_available": bool(gpu_free),
                    "total_free_vram_gib": total_free_gib,
                    "model_loaded": self._cached_model is not None,
                    "precision": self._cached_precision or "",
                    "offloaded_modules": self._cached_offloaded,
                    "pymupdf_available": has_pdf_lib,
                    **active_fields,
                    "remote_worker_url": worker_url,
                    "remote_online": False,
                    "remote_error": str(exc),
                    "mode_label": "NB2 Worker Unreachable",
                }

        gemma_ok, tf_ver, gpu_free, total_free_gib, has_pdf_lib = self._local_runtime_info()
        if self._cached_model is not None:
            if self._cached_offloaded > 0:
                mode_label = "Gemma 4 E4B (CPU OFFLOAD — SLOW!)"
            else:
                mode_label = f"Gemma 4 E4B ({self._cached_precision or 'bfloat16'} Ready)"
        elif gemma_ok and gpu_free:
            rec_prec = _resolve_preload_precision(self.precision_mode, gpu_free)
            mode_label = f"Gemma 4 E4B ({'4-bit NF4' if rec_prec == '4bit' else 'bfloat16'})"
        else:
            mode_label = "Local Text Verifier Fallback"

        return {
            "model_id": DEFAULT_GEMMA4_MODEL_ID,
            "gemma4_supported": gemma_ok,
            "transformers_version": tf_ver,
            "cuda_available": bool(gpu_free),
            "total_free_vram_gib": total_free_gib,
            "model_loaded": self._cached_model is not None,
            "precision": self._cached_precision or "",
            "offloaded_modules": self._cached_offloaded,
            "pymupdf_available": has_pdf_lib,
            **active_fields,
            "remote_worker_url": "",
            "remote_online": False,
            "mode_label": mode_label,
        }

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return dict(job) if job is not None else None

    def _update_job(self, job_id: str, **kwargs) -> None:
        with self._lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(kwargs)

    def start_verify_job(
        self,
        pdf_path: str | None = None,
        pdf_b64: str | None = None,
        pdf_sha256: str | None = None,
        pdf_name: str = "course.pdf",
        page_selection: str | None = None,
        audio_b64: str | None = None,
        audio_filename: str = "recording.wav",
        pcm16_b64: str | None = None,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        transcript_hint: str = "",
        language: str = "fr",
        course_title: str = "",
        course_concepts: list | None = None,
        save_artifacts: bool = True,
        page_numbers_override: list[int] | None = None,
        total_pages_override: int | None = None,
    ) -> dict:
        job_id = uuid.uuid4().hex[:12]
        init_state = {
            "job_id": job_id,
            "job_status": "running",
            "progress": 5,
            "step": "Preparing PDF slides & spoken audio...",
            "result": None,
            "error": None,
        }
        with self._lock:
            self.jobs[job_id] = init_state

        kwargs = dict(
            job_id=job_id,
            pdf_path=pdf_path,
            pdf_b64=pdf_b64,
            pdf_sha256=pdf_sha256,
            pdf_name=pdf_name,
            page_selection=page_selection,
            audio_b64=audio_b64,
            audio_filename=audio_filename,
            pcm16_b64=pcm16_b64,
            sample_rate=sample_rate,
            transcript_hint=transcript_hint,
            language=language,
            course_title=course_title,
            course_concepts=course_concepts or [],
            save_artifacts=save_artifacts,
            page_numbers_override=page_numbers_override,
            total_pages_override=total_pages_override,
        )
        threading.Thread(
            target=self._run_job_worker, kwargs=kwargs, daemon=True, name=f"gemma4-verify-{job_id}"
        ).start()
        return dict(init_state)

    def _prune_jobs_and_runs(self, max_keep: int = MAX_RUNS_TO_KEEP) -> None:
        with self._lock:
            if len(self.jobs) > max_keep:
                finished = [
                    jid
                    for jid, st in self.jobs.items()
                    if st.get("job_status") in ("done", "error")
                ]
                for jid in finished[: max(0, len(self.jobs) - max_keep)]:
                    self.jobs.pop(jid, None)
        try:
            if os.path.isdir(RUNS_DIR):
                subdirs = [
                    os.path.join(RUNS_DIR, d)
                    for d in os.listdir(RUNS_DIR)
                    if os.path.isdir(os.path.join(RUNS_DIR, d))
                ]
                if len(subdirs) > max_keep:
                    subdirs.sort(key=lambda p: os.stat(p).st_mtime)
                    for old_dir in subdirs[: len(subdirs) - max_keep]:
                        shutil.rmtree(old_dir, ignore_errors=True)
        except Exception:
            pass

    def _run_gemma4_live(
        self,
        job_id: str,
        resolved_pdf_path: str,
        page_selection: str | None,
        segments: list[np.ndarray],
        duration_s: float,
        language: str,
        quality_warnings: list[str] | None = None,
        page_numbers_override: list[int] | None = None,
        total_pages_override: int | None = None,
    ) -> dict:
        import torch
        from transformers import AutoProcessor

        if self.oral_coach_service is not None:
            try:
                self.oral_coach_service.stop_session()
            except Exception:
                pass
        if self.llm_orchestrator is not None and hasattr(self.llm_orchestrator, "wait_for_reload"):
            try:
                self.llm_orchestrator.wait_for_reload()
            except Exception:
                pass
        if self.llm_orchestrator is not None and hasattr(self.llm_orchestrator, "set_vlm_busy"):
            try:
                self.llm_orchestrator.set_vlm_busy(True)
            except Exception:
                pass

        gpu_lock = getattr(self.llm_orchestrator, "_gpu_lock", None) if self.llm_orchestrator else None
        lock_cm = gpu_lock if gpu_lock is not None else contextlib.nullcontext()

        model = None
        processor = None
        parked_stage4 = False
        use_4bit = False
        offloaded = 0
        t0 = time.perf_counter()

        try:
            with lock_cm, self._infer_lock:
                if self.keep_model_loaded:
                    _apply_t4_sdpa_fix()
                    if self._cached_model is None or self._cached_processor is None:
                        self._update_job(
                            job_id,
                            progress=32,
                            step="Loading resident Gemma 4 E4B...",
                        )
                        self._preload_gemma4_unlocked()
                    model = self._cached_model
                    processor = self._cached_processor
                    use_4bit = (self._cached_precision == "4-bit NF4")
                    offloaded = self._cached_offloaded
                else:
                    vlm_eng = getattr(self.engine, "vlm_engine", None)
                    if vlm_eng is not None and hasattr(vlm_eng, "unload_live_vlm"):
                        try:
                            vlm_eng.unload_live_vlm()
                        except Exception:
                            pass
                    _release_cuda_memory()
                    _apply_t4_sdpa_fix()

                    processor = AutoProcessor.from_pretrained(DEFAULT_GEMMA4_MODEL_ID)
                    gpu_free = _free_cuda_gib_per_gpu()
                    total_free = sum(f for _, f in gpu_free)
                    chosen = _resolve_preload_precision(self.precision_mode, gpu_free)
                    print(
                        f"[Gemma4] Free VRAM after unloading idle VLM: {total_free:.2f} GiB "
                        f"{[(i, round(f, 2)) for i, f in gpu_free]} -> {chosen}",
                        flush=True,
                    )

                    if chosen == "bf16":
                        self._update_job(
                            job_id,
                            progress=36,
                            step=f"Loading Gemma 4 E4B (bfloat16, {total_free:.1f} GiB free)...",
                        )
                        model, prec_label, offloaded, _ = self._load_gemma4_model(
                            "bf16", gpu_free, allow_bf16_fallback=True
                        )
                    else:
                        self._update_job(
                            job_id,
                            progress=36,
                            step=f"Loading Gemma 4 E4B (4-bit NF4, {total_free:.1f} GiB free)...",
                        )
                        try:
                            model, prec_label, offloaded, _ = self._load_gemma4_model(
                                "4bit", gpu_free, allow_bf16_fallback=False
                            )
                        except Exception as exc_4bit:
                            print(
                                f"[Gemma4] 4-bit NF4 load failed ({exc_4bit}); reclaiming Stage 4 VRAM...",
                                flush=True,
                            )
                            model = None
                            _release_cuda_memory()
                            if self.llm_orchestrator is not None and hasattr(self.llm_orchestrator, "park_for_vram"):
                                parked_stage4 = self.llm_orchestrator.park_for_vram()
                            _release_cuda_memory()
                            gpu_free = _free_cuda_gib_per_gpu()
                            total_free = sum(f for _, f in gpu_free)
                            self._update_job(
                                job_id,
                                progress=42,
                                step=f"Reclaimed GPU VRAM ({total_free:.1f} GiB free) — loading Gemma 4 E4B...",
                            )
                            retry_prec = _resolve_preload_precision(self.precision_mode, gpu_free)
                            model, prec_label, offloaded, _ = self._load_gemma4_model(
                                retry_prec, gpu_free, allow_bf16_fallback=True
                            )
                    use_4bit = (prec_label == "4-bit NF4")

                is_en = str(language or "").lower().startswith("en")
                eos_ids = _collect_eos_ids(model, processor)
                pad_id = getattr(model.generation_config, "pad_token_id", None)
                if pad_id is None:
                    pad_id = getattr(getattr(processor, "tokenizer", None), "pad_token_id", None)
                raw_dtype = getattr(model, "dtype", None)
                model_dtype = (
                    raw_dtype if (raw_dtype is not None and raw_dtype.is_floating_point) else torch.bfloat16
                )
                audio_dtype = _submodule_float_dtype(model, "model.audio_tower", model_dtype)
                vision_dtype = _submodule_float_dtype(model, "model.vision_tower", model_dtype)
                prec_tag = "4-bit" if use_4bit else "BF16"

                def _resolve_input_dev():
                    dev = None
                    try:
                        dev = model.model.language_model.embed_tokens.weight.device
                    except Exception:
                        dev = None
                    if dev is None or str(dev) == "meta":
                        for p in model.parameters():
                            if p.device.type == "cuda":
                                dev = p.device
                                break
                    return dev if dev is not None else next(model.parameters()).device

                def _generate_text(
                    convo: list[dict],
                    max_tokens: int,
                    progress_label: str,
                    images=None,
                    audio=None,
                    max_soft_tokens: int | None = None,
                    resp_prefix: str = "",
                ) -> str:
                    prompt_txt = (
                        processor.apply_chat_template(
                            convo, add_generation_prompt=True, tokenize=False, enable_thinking=False
                        )
                        + resp_prefix
                    )
                    proc_kwargs: dict = {
                        "text": prompt_txt,
                        "return_tensors": "pt",
                        "text_kwargs": {"add_special_tokens": False},
                    }
                    if images:
                        proc_kwargs["images"] = images
                        if max_soft_tokens is not None:
                            proc_kwargs["images_kwargs"] = {"max_soft_tokens": max_soft_tokens}
                    if audio:
                        proc_kwargs["audio"] = audio
                    inputs = processor(**proc_kwargs)
                    in_ids_list = inputs["input_ids"][0].tolist()
                    img_tok_id = getattr(model.config, "image_token_id", None)
                    audio_tok_id = getattr(model.config, "audio_token_id", None)
                    n_img_tok = in_ids_list.count(img_tok_id) if img_tok_id is not None else 0
                    n_aud_tok = in_ids_list.count(audio_tok_id) if audio_tok_id is not None else 0
                    print(
                        f"[Gemma4] {progress_label}: total={len(in_ids_list)}, image={n_img_tok}, "
                        f"audio={n_aud_tok}, max_new={max_tokens}",
                        flush=True,
                    )
                    if audio and audio_tok_id is not None and n_aud_tok <= 0:
                        raise RuntimeError("Gemma 4 processor did not inject audio tokens into the prompt.")

                    input_dev = _resolve_input_dev()
                    moved = {}
                    for k, v in inputs.items():
                        if not isinstance(v, torch.Tensor):
                            moved[k] = v
                        elif v.is_floating_point():
                            tgt_dt = (
                                audio_dtype
                                if k == "input_features"
                                else (vision_dtype if k == "pixel_values" else model_dtype)
                            )
                            moved[k] = v.to(device=input_dev, dtype=tgt_dt)
                        else:
                            moved[k] = v.to(device=input_dev)

                    streamer = _ProgressStreamer(
                        lambda pct, msg: self._update_job(
                            job_id,
                            progress=pct,
                            step=f"{progress_label}: {msg.split(':', 1)[-1].strip()}",
                        ),
                        prec_label=prec_tag,
                    )
                    gen_kwargs = {"streamer": streamer}
                    try:
                        gen_cfg = model.generation_config.__class__.from_dict(
                            model.generation_config.to_dict()
                        )
                        gen_cfg.use_cache = True
                        gen_cfg.max_new_tokens = max_tokens
                        gen_cfg.do_sample = False
                        gen_cfg.repetition_penalty = 1.0
                        gen_cfg.temperature = None
                        gen_cfg.top_p = None
                        gen_cfg.top_k = None
                        if eos_ids is not None:
                            gen_cfg.eos_token_id = eos_ids
                        if pad_id is not None:
                            gen_cfg.pad_token_id = pad_id
                        gen_kwargs["generation_config"] = gen_cfg
                    except Exception:
                        gen_kwargs.update({
                            "use_cache": True,
                            "max_new_tokens": max_tokens,
                            "do_sample": False,
                            "repetition_penalty": 1.0,
                        })
                        if eos_ids is not None:
                            gen_kwargs["eos_token_id"] = eos_ids
                        if pad_id is not None:
                            gen_kwargs["pad_token_id"] = pad_id
                    with torch.inference_mode():
                        out_ids = model.generate(**moved, **gen_kwargs)
                    gen_ids = out_ids[:, moved["input_ids"].shape[1]:]
                    dt_total = max(1e-6, time.perf_counter() - streamer.t_start)
                    ttft = (streamer.t_first - streamer.t_start) if streamer.t_first else dt_total
                    n_tok = int(gen_ids.shape[1])
                    dt_dec = max(1e-6, dt_total - ttft) if (n_tok > 1 and dt_total > ttft) else dt_total
                    tps = n_tok / dt_dec
                    print(
                        f"[Gemma4] {progress_label}: Prefill {ttft:.1f}s | Generated {n_tok} tok in {dt_total:.1f}s ({tps:.1f} tok/s)",
                        flush=True,
                    )
                    decoded = processor.batch_decode(
                        gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )[0]
                    return resp_prefix + decoded

                # ---- PASS 1: Blind audio transcription (zero slides -> zero slide hallucination) ----
                self._update_job(
                    job_id,
                    progress=52,
                    step=f"Gemma 4 E4B ({prec_tag}) listening to {duration_s:.1f}s audio...",
                )
                listen_content: list[dict] = [{"type": "audio", "audio": seg} for seg in segments]
                listen_content.append({"type": "text", "text": build_gemma4_listen_prompt(language)})
                listen_convo = [{"role": "user", "content": listen_content}]
                listen_max_tok = min(384, max(96, int(round(duration_s * 14.0)) + 64))
                heard_raw = _generate_text(
                    listen_convo,
                    max_tokens=listen_max_tok,
                    progress_label=f"Pass 1 listening ({prec_tag})",
                    audio=segments,
                )
                heard_text = _clean_heard_transcript(heard_raw)
                print(f"[Gemma4 Pass 1] Heard ({duration_s:.1f}s): {heard_text}", flush=True)

                heard_low = _strip_accents(heard_text).lower()
                is_inaudible = (
                    not heard_text
                    or len(heard_text) < 4
                    or "[inaudible]" in heard_low
                    or heard_low in ("inaudible", "aucune parole", "no speech", "silence")
                    or bool(re.search(r"(.)\1{14,}", heard_text))
                )
                if is_inaudible:
                    inaud_msg = (
                        "Audio unintelligible or silent — play back the recording player above or record again closer to the mic."
                        if is_en
                        else "Audio inaudible ou vide — réécoutez l'enregistrement ci-dessus ou enregistrez à nouveau plus près du micro."
                    )
                    alerts = [inaud_msg]
                    for qw in (quality_warnings or []):
                        if qw not in alerts:
                            alerts.append(qw)
                    return {
                        "mode": "gemma4_live",
                        "model_id": DEFAULT_GEMMA4_MODEL_ID,
                        "precision": "4-bit NF4" if use_4bit else "bfloat16",
                        "offloaded_modules": offloaded,
                        "heard_transcript": heard_text,
                        "retrieval_mode": "inaudible",
                        "pages_analyzed": [],
                        "total_pages": 0,
                        "audio_duration_s": duration_s,
                        "audio_segments": len(segments),
                        "latency_s": round(time.perf_counter() - t0, 2),
                        "claims": [],
                        "errors": [],
                        "counts": {"total": 0, "correct": 0, "incorrect": 0, "unverifiable": 0, "unknown": 0},
                        "complete": False,
                        "alerts": alerts,
                        "markdown_report": inaud_msg,
                        "raw_response": heard_raw,
                    }

                # ---- Whole-course slide retrieval & rendering ----
                has_manual = bool(page_selection and str(page_selection).strip())
                retrieval_mode = "manual_pages" if has_manual else "whole_course_auto"
                selected_nums = None
                if not has_manual:
                    self._update_job(
                        job_id,
                        progress=66,
                        step="Searching entire course PDF for matching slides...",
                    )
                    all_texts, n_all = extract_all_pdf_texts(resolved_pdf_path, max_chars_per_page=1600)
                    selected_nums = retrieve_relevant_pages(all_texts, heard_text, max_pages=4)
                    print(
                        f"[Gemma4 Retrieval] Matched whole-course page(s) {selected_nums}/{n_all}",
                        flush=True,
                    )

                self._update_job(
                    job_id,
                    progress=72,
                    step=f"Rendering matched course slide(s) {selected_nums or page_selection or ''}...",
                )
                pages, n_total = render_pdf_pages(
                    resolved_pdf_path,
                    page_selection=(page_selection if has_manual else None),
                    explicit_page_nums=selected_nums,
                    token_budget=140,
                    max_pages=12,
                    page_numbers_override=page_numbers_override,
                    total_pages_override=total_pages_override,
                )

                # ---- PASS 2: Strict verification of locked transcript against matched slides ----
                verify_tokens = compute_max_new_tokens(duration_s)

                def _run_verify_slides(cur_pages: list[dict], budget: int) -> str:
                    sys_prompt, inst, resp_prefix = build_gemma4_verify_prompt(
                        len(cur_pages),
                        heard_transcript=heard_text,
                        total_pages=n_total,
                        include_pdf_text=True,
                        language=language,
                    )
                    hdr_course = (
                        f"Matched course slides ({len(cur_pages)} page(s)):\n"
                        if is_en
                        else f"Pages du cours retenues ({len(cur_pages)} page(s)) :\n"
                    )
                    content = [{"type": "text", "text": hdr_course}]
                    for p in cur_pages:
                        content.append({"type": "text", "text": f"\n--- Page {p['numero']}/{n_total} ---\n"})
                        content.append({"type": "image", "image": p["image"]})
                        if p.get("texte"):
                            txt_lbl = (
                                f"\nPage {p['numero']} PDF text:\n{p['texte']}\n"
                                if is_en
                                else f"\nTexte page {p['numero']} (PDF) :\n{p['texte']}\n"
                            )
                            content.append({"type": "text", "text": txt_lbl})
                    content.append({"type": "text", "text": "\n\n" + inst})
                    convo = [
                        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                        {"role": "user", "content": content},
                    ]
                    max_page_tok = max((p["tokens"] for p in cur_pages), default=budget)
                    eff_budget = budget if budget < 140 else next(
                        (b for b in VISUAL_BUDGETS if b >= max(budget, max_page_tok)), budget
                    )
                    pg_list = ",".join(str(p["numero"]) for p in cur_pages)
                    return _generate_text(
                        convo,
                        max_tokens=verify_tokens,
                        progress_label=f"Pass 2 checking p.{pg_list}",
                        images=[p["image"] for p in cur_pages],
                        max_soft_tokens=eff_budget,
                        resp_prefix=resp_prefix,
                    )

                try:
                    raw_out = _run_verify_slides(pages, 140)
                except Exception as exc:
                    is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                    if not is_oom:
                        raise
                    _release_cuda_memory()
                    self._update_job(
                        job_id,
                        progress=78,
                        step="Retrying Gemma 4 E4B at 70 visual tokens/page for tight VRAM...",
                    )
                    pages, n_total = render_pdf_pages(
                        resolved_pdf_path,
                        page_selection=(page_selection if has_manual else None),
                        explicit_page_nums=selected_nums,
                        token_budget=70,
                        max_pages=10,
                        page_numbers_override=page_numbers_override,
                        total_pages_override=total_pages_override,
                    )
                    try:
                        raw_out = _run_verify_slides(pages, 70)
                    except Exception as exc2:
                        is_oom2 = isinstance(exc2, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc2).lower()
                        if (
                            is_oom2
                            and not self.keep_model_loaded
                            and not parked_stage4
                            and self.llm_orchestrator is not None
                            and hasattr(self.llm_orchestrator, "park_for_vram")
                        ):
                            self._update_job(
                                job_id,
                                progress=80,
                                step="Temporarily parking Stage 4 LLMs and retrying Gemma 4 E4B...",
                            )
                            model = None
                            _release_cuda_memory()
                            parked_stage4 = self.llm_orchestrator.park_for_vram()
                            _release_cuda_memory()
                            cur_free = _free_cuda_gib_per_gpu()
                            model, prec_label, offloaded, _ = self._load_gemma4_model(
                                _resolve_preload_precision(self.precision_mode, cur_free),
                                cur_free,
                                allow_bf16_fallback=True,
                            )
                            use_4bit = (prec_label == "4-bit NF4")
                            raw_out = _run_verify_slides(pages, 70)
                        else:
                            raise

                parsed = parse_gemma4_response(raw_out, language=language)
                for qw in (quality_warnings or []):
                    if qw not in parsed["alerts"]:
                        parsed["alerts"].append(qw)
                parsed.update({
                    "mode": "gemma4_live",
                    "model_id": DEFAULT_GEMMA4_MODEL_ID,
                    "precision": "4-bit NF4" if use_4bit else "bfloat16",
                    "offloaded_modules": offloaded,
                    "heard_transcript": heard_text,
                    "retrieval_mode": retrieval_mode,
                    "pages_analyzed": [p["numero"] for p in pages],
                    "total_pages": n_total,
                    "audio_duration_s": duration_s,
                    "audio_segments": len(segments),
                    "latency_s": round(time.perf_counter() - t0, 2),
                })
                return parsed
        finally:
            if not self.keep_model_loaded:
                model = None
                processor = None
            _release_cuda_memory()
            if (
                parked_stage4
                and self.llm_orchestrator is not None
                and hasattr(self.llm_orchestrator, "reload_after_vram_async")
            ):
                try:
                    self.llm_orchestrator.reload_after_vram_async()
                except Exception:
                    if hasattr(self.llm_orchestrator, "set_vlm_busy"):
                        self.llm_orchestrator.set_vlm_busy(False)
            elif self.llm_orchestrator is not None and hasattr(self.llm_orchestrator, "set_vlm_busy"):
                try:
                    self.llm_orchestrator.set_vlm_busy(False)
                except Exception:
                    pass

    def _run_fallback_verifier(
        self,
        resolved_pdf_path: str | None,
        page_selection: str | None,
        segments: list[np.ndarray],
        duration_s: float,
        transcript_hint: str,
        language: str,
        course_title: str,
        course_concepts: list,
        quality_warnings: list[str] | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        transcript = str(transcript_hint or "").strip()

        # If faster-whisper is installed locally, transcribe segments cleanly
        if not transcript:
            try:
                from faster_whisper import WhisperModel

                wm = WhisperModel("base", device="cpu", compute_type="int8")
                parts = []
                for seg in segments:
                    segs, _ = wm.transcribe(seg, language=("fr" if language.startswith("fr") else "en"), beam_size=1)
                    parts.append(" ".join(s.text.strip() for s in segs if s.text))
                transcript = " ".join(parts).strip()
            except Exception:
                transcript = ""

        # Gather reference text passages by page/concept (scan whole PDF when page_selection is empty)
        ref_passages = []
        n_total = 0
        pages_used = []
        has_manual = bool(page_selection and str(page_selection).strip())
        if resolved_pdf_path and os.path.isfile(resolved_pdf_path):
            try:
                if has_manual:
                    pages, n_total = render_pdf_pages(
                        resolved_pdf_path, page_selection=page_selection, token_budget=140, max_pages=10
                    )
                    pages_used = [p["numero"] for p in pages]
                    for p in pages:
                        if p.get("texte"):
                            ref_passages.append((str(p["numero"]), p["texte"]))
                else:
                    all_texts, n_total = extract_all_pdf_texts(resolved_pdf_path, max_chars_per_page=1600)
                    for pg_no, txt in all_texts:
                        if txt:
                            ref_passages.append((str(pg_no), txt))
                    if transcript:
                        pages_used = retrieve_relevant_pages(all_texts, transcript, max_pages=4)
                    else:
                        pages_used = [pg for pg, _ in all_texts[:5]]
            except Exception:
                pass
        if not ref_passages and course_concepts:
            for idx, c in enumerate(course_concepts, start=1):
                bullets = "; ".join(str(b) for b in (c.get("summary_bullets") or []))
                txt = f"{c.get('title', '')}: {bullets}".strip()
                if txt:
                    ref_passages.append((str(idx), txt))
            n_total = len(ref_passages)
            pages_used = list(range(1, n_total + 1))

        if not transcript:
            msg = (
                "Mode local sans Gemma 4 : aucune transcription détectée "
                "(lancez sur Kaggle/Colab GPU avec Gemma 4 E4B pour l'écoute audio directe)."
            )
            alerts = [msg]
            for qw in (quality_warnings or []):
                if qw not in alerts:
                    alerts.append(qw)
            return {
                "mode": "fallback_text_verifier",
                "model_id": "Local Text Verifier (Gemma 4 Fallback)",
                "precision": "cpu-fallback",
                "heard_transcript": "",
                "retrieval_mode": "manual_pages" if has_manual else "whole_course_auto",
                "pages_analyzed": pages_used,
                "total_pages": n_total,
                "audio_duration_s": duration_s,
                "audio_segments": len(segments),
                "latency_s": round(time.perf_counter() - t0, 2),
                "claims": [],
                "errors": [],
                "counts": {"total": 0, "correct": 0, "incorrect": 0, "unverifiable": 0, "unknown": 0},
                "complete": False,
                "alerts": alerts,
                "markdown_report": msg,
                "raw_response": msg,
            }

        # Split transcript into sentence-level claims and check against reference passages
        raw_claims = [s.strip() for s in re.split(r"[.!?\n]+", transcript) if len(s.strip().split()) >= 3]
        if not raw_claims:
            raw_claims = [transcript]

        grader_fn = None
        grader_mod = getattr(self.engine, "grader_model", None) if self.engine is not None else None
        grader_tok = getattr(self.engine, "grader_tokenizer", None) if self.engine is not None else None
        grader_dev = getattr(self.engine, "grader_device", None) if self.engine is not None else None
        if grader_mod is not None and grader_tok is not None:
            try:
                ans_scripts = os.path.join(MODELS_DIR, "AnswerEvaluator", "scripts")
                if ans_scripts not in sys.path:
                    sys.path.insert(0, ans_scripts)
                from grader_models import grade_student_answer as grader_fn
            except Exception:
                grader_fn = None

        claims = []
        for idx, cl_txt in enumerate(raw_claims[:8], start=1):
            c_tokens = {w.lower() for w in re.findall(r"[a-zà-ÿ0-9]{4,}", cl_txt)}
            best_page, best_snippet, best_score = "", "", 0.0
            for pg, ref_txt in ref_passages:
                r_tokens = {w.lower() for w in re.findall(r"[a-zà-ÿ0-9]{4,}", ref_txt)}
                overlap = len(c_tokens & r_tokens) / float(max(1, len(c_tokens)))
                if overlap > best_score:
                    best_score = overlap
                    best_page = pg
                    best_snippet = ref_txt[:220]

            graded_semantically = False
            if grader_fn is not None and best_score >= 0.20 and best_snippet:
                try:
                    g_res = grader_fn(
                        grader_mod,
                        grader_tok,
                        reference_answer=best_snippet[:450],
                        student_answer=cl_txt,
                        device=grader_dev,
                    )
                    gv = str(g_res.get("verdict") or "").lower()
                    sem = float(g_res.get("semantic_score") or 0.0)
                    graded_semantically = True
                    if gv == "incorrect":
                        verdict = "INCORRECT"
                        why = (
                            f"Divergence ou inversion probable détectée par DeBERTa "
                            f"(score sémantique {round(sem * 100)}%, chevauchement {round(best_score * 100)}%)."
                        )
                        corr = best_snippet
                    elif gv == "partial":
                        verdict = "INCORRECT"
                        why = (
                            f"Formulation partielle ou imprécise par rapport au cours "
                            f"(score sémantique {round(sem * 100)}%, audit Gemma 4 recommandé)."
                        )
                        corr = best_snippet
                    else:
                        verdict = "CORRECT"
                        why = f"Correspondance sémantique ({round(sem * 100)}%) et lexicale ({round(best_score * 100)}%)."
                        corr = ""
                except Exception:
                    graded_semantically = False

            if not graded_semantically:
                if best_score >= 0.45:
                    verdict = "CORRECT"
                    why = f"Correspondance lexicale ({round(best_score * 100)}%) avec le support."
                    corr = ""
                elif best_score >= 0.18:
                    verdict = "INCORRECT"
                    why = "Formulation imprécise ou divergence avec les termes du cours (audit Gemma 4 complet recommandé sur Kaggle GPU)."
                    corr = best_snippet
                else:
                    verdict = "NON VÉRIFIABLE"
                    why = "Peu de termes communs trouvés dans les pages sélectionnées."
                    corr = ""
            claims.append({
                "id": f"A{idx}",
                "affirmation": cl_txt,
                "page": f"{best_page}/{n_total}" if (best_page and n_total) else best_page,
                "cours": best_snippet,
                "verdict": verdict,
                "pourquoi": why,
                "correction": corr,
                "probleme": "",
            })

        errors = [c for c in claims if c["verdict"] == "INCORRECT"]
        c_cnt = Counter(c["verdict"] for c in claims)
        alerts = ["Exécuté sans Gemma 4 E4B (mode repli local). Lancez sur Kaggle avec transformers>=5.24.0 pour la vérification audio+PDF native."]
        for qw in (quality_warnings or []):
            if qw not in alerts:
                alerts.append(qw)
        return {
            "mode": "fallback_text_verifier",
            "model_id": "Local Text Verifier (Gemma 4 Fallback)",
            "precision": "cpu-fallback",
            "heard_transcript": transcript,
            "retrieval_mode": "manual_pages" if has_manual else "whole_course_auto",
            "pages_analyzed": pages_used,
            "total_pages": n_total,
            "audio_duration_s": duration_s,
            "audio_segments": len(segments),
            "latency_s": round(time.perf_counter() - t0, 2),
            "claims": claims,
            "errors": errors,
            "counts": {
                "total": len(claims),
                "correct": c_cnt.get("CORRECT", 0),
                "incorrect": c_cnt.get("INCORRECT", 0),
                "unverifiable": c_cnt.get("NON VÉRIFIABLE", 0),
                "unknown": 0,
            },
            "complete": True,
            "alerts": alerts,
            "markdown_report": "\n".join(f"- **{c['id']} [{c['verdict']}]**: {c['affirmation']}" for c in claims),
            "raw_response": transcript,
        }

    def _run_gemma4_remote(
        self,
        job_id: str,
        worker_url: str,
        resolved_pdf_path: str | None,
        pdf_b64: str | None,
        pdf_name: str,
        page_selection: str | None,
        audio_b64: str | None,
        audio_filename: str,
        pcm16_b64: str | None,
        sample_rate: int,
        transcript_hint: str,
        language: str,
        course_title: str,
    ) -> dict:
        has_manual = bool(page_selection and str(page_selection).strip())
        pdf_sha256: str | None = None
        full_pdf_b64: str | None = None
        page_override = None
        total_override = None
        fwd_page_sel = page_selection if has_manual else None

        if has_manual:
            full_pdf_b64, fwd_page_sel, page_override, total_override = _build_trimmed_pdf_b64(
                resolved_pdf_path, pdf_b64, page_selection
            )
            already_cached = False
        else:
            if pdf_b64:
                raw_pdf_bytes = _decode_b64(pdf_b64)
                full_pdf_b64 = pdf_b64
            elif resolved_pdf_path and os.path.isfile(resolved_pdf_path):
                with open(resolved_pdf_path, "rb") as pf:
                    raw_pdf_bytes = pf.read()
                full_pdf_b64 = base64.b64encode(raw_pdf_bytes).decode("ascii")
            else:
                raise RuntimeError(
                    "No PDF attached — upload a course PDF before verifying on Notebook 2."
                )
            pdf_sha256 = hashlib.sha256(raw_pdf_bytes).hexdigest()
            with self._lock:
                already_cached = pdf_sha256 in self._remote_cached_hashes.get(worker_url, set())

        def _submit_and_poll(send_b64: str | None) -> dict:
            step_txt = (
                "Sending spoken audio to Notebook 2 Gemma 4 worker (using cached course PDF)..."
                if (pdf_sha256 and send_b64 is None)
                else "Sending course PDF + spoken audio to Notebook 2 Gemma 4 worker..."
            )
            self._update_job(job_id, progress=15, step=step_txt)
            start_res = _remote_request_json(
                f"{worker_url}/api/oral_verifier/verify",
                payload={
                    "pdf_b64": send_b64,
                    "pdf_sha256": pdf_sha256,
                    "pdf_name": pdf_name or (os.path.basename(resolved_pdf_path) if resolved_pdf_path else "course.pdf"),
                    "page_selection": fwd_page_sel,
                    "page_numbers_override": page_override,
                    "total_pages_override": total_override,
                    "audio_b64": audio_b64,
                    "audio_filename": audio_filename or "recording.wav",
                    "pcm16_b64": pcm16_b64,
                    "sample_rate": sample_rate,
                    "transcript_hint": transcript_hint,
                    "language": language,
                    "course_title": course_title,
                },
                timeout=60.0,
            )
            if start_res.get("job_status") == "done" and start_res.get("result"):
                return start_res["result"]
            remote_job_id = start_res.get("job_id")
            if not remote_job_id:
                raise RuntimeError(f"Notebook 2 returned invalid job payload: {start_res}")

            errs = 0
            for _ in range(720):
                time.sleep(0.5)
                try:
                    q = urllib.parse.urlencode({"job_id": remote_job_id})
                    poll = _remote_request_json(
                        f"{worker_url}/api/oral_verifier/job?{q}",
                        timeout=15.0,
                    )
                    errs = 0
                except Exception as exc:
                    errs += 1
                    if errs >= 8:
                        raise RuntimeError(f"Lost connection to Notebook 2 worker: {exc}") from exc
                    continue

                self._update_job(
                    job_id,
                    progress=max(20, min(98, int(poll.get("progress") or 20))),
                    step=f"[NB2] {poll.get('step') or 'Analyzing with Gemma 4 E4B...'}",
                )
                st = poll.get("job_status")
                if st == "done" and poll.get("result"):
                    return poll["result"]
                if st == "error":
                    raise RuntimeError(poll.get("error") or poll.get("step") or "Notebook 2 verification failed")

            raise RuntimeError("Notebook 2 Gemma 4 worker timed out after 360s.")

        if already_cached and pdf_sha256:
            try:
                res = _submit_and_poll(None)
                return res
            except RuntimeError as exc:
                if "PDF_CACHE_MISS" not in str(exc):
                    raise
                with self._lock:
                    self._remote_cached_hashes.get(worker_url, set()).discard(pdf_sha256)

        res = _submit_and_poll(full_pdf_b64)
        if pdf_sha256:
            with self._lock:
                self._remote_cached_hashes.setdefault(worker_url, set()).add(pdf_sha256)
        return res

    def _run_job_worker(
        self,
        job_id: str,
        pdf_path: str | None,
        pdf_b64: str | None,
        pdf_sha256: str | None,
        pdf_name: str,
        page_selection: str | None,
        audio_b64: str | None,
        audio_filename: str,
        pcm16_b64: str | None,
        sample_rate: int,
        transcript_hint: str,
        language: str,
        course_title: str,
        course_concepts: list,
        save_artifacts: bool,
        page_numbers_override: list[int] | None = None,
        total_pages_override: int | None = None,
    ) -> None:
        tmp_pdf = None
        try:
            with self._lock:
                worker_url = self.remote_worker_url

            resolved_pdf = None
            if not pdf_b64 and pdf_path:
                cand = pdf_path if os.path.isabs(pdf_path) else os.path.join(REPO_ROOT, pdf_path)
                if os.path.isfile(cand):
                    resolved_pdf = cand

            if worker_url:
                result = self._run_gemma4_remote(
                    job_id=job_id,
                    worker_url=worker_url,
                    resolved_pdf_path=resolved_pdf,
                    pdf_b64=pdf_b64,
                    pdf_name=pdf_name,
                    page_selection=page_selection,
                    audio_b64=audio_b64,
                    audio_filename=audio_filename,
                    pcm16_b64=pcm16_b64,
                    sample_rate=sample_rate,
                    transcript_hint=transcript_hint,
                    language=language,
                    course_title=course_title,
                )
            else:
                self._update_job(job_id, progress=12, step="Decoding & normalizing 16 kHz audio stream...")
                raw_audio = _decode_b64(audio_b64) if audio_b64 else None
                aud_res = load_and_segment_audio(
                    audio_bytes=raw_audio,
                    audio_filename=audio_filename or "recording.wav",
                    pcm16_b64=pcm16_b64,
                    sample_rate=sample_rate,
                    normalize=True,
                )
                segments = aud_res["segments"]
                duration_s = aud_res["duration_s"]
                quality_warnings = aud_res.get("quality_warnings") or []

                if pdf_b64:
                    raw_pdf = _decode_b64(pdf_b64)
                    if pdf_sha256:
                        resolved_pdf = self._cache_pdf_bytes(pdf_sha256, raw_pdf)
                    else:
                        fd, tmp_pdf = tempfile.mkstemp(suffix=".pdf")
                        os.close(fd)
                        with open(tmp_pdf, "wb") as pf:
                            pf.write(raw_pdf)
                        resolved_pdf = tmp_pdf
                elif pdf_sha256 and not resolved_pdf:
                    cached_p = self._get_cached_pdf_path(pdf_sha256)
                    if not cached_p:
                        raise RuntimeError("PDF_CACHE_MISS")
                    resolved_pdf = cached_p

                gemma_ok, _ = has_gemma4_support()
                gpu_free = _free_cuda_gib_per_gpu()

                if gemma_ok and gpu_free and resolved_pdf:
                    result = self._run_gemma4_live(
                        job_id=job_id,
                        resolved_pdf_path=resolved_pdf,
                        page_selection=page_selection,
                        segments=segments,
                        duration_s=duration_s,
                        language=language,
                        quality_warnings=quality_warnings,
                        page_numbers_override=page_numbers_override,
                        total_pages_override=total_pages_override,
                    )
                else:
                    self._update_job(
                        job_id,
                        progress=55,
                        step="Running local explanation verification fallback (Gemma 4 E4B requires GPU + transformers 5.24)...",
                    )
                    result = self._run_fallback_verifier(
                        resolved_pdf_path=resolved_pdf,
                        page_selection=page_selection,
                        segments=segments,
                        duration_s=duration_s,
                        transcript_hint=transcript_hint,
                        language=language,
                        course_title=course_title,
                        course_concepts=course_concepts,
                        quality_warnings=quality_warnings,
                    )

            if save_artifacts:
                out_dir = os.path.join(RUNS_DIR, job_id)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "analyse.json"), "w", encoding="utf-8") as jf:
                    json.dump(result, jf, ensure_ascii=False, indent=2)
                with open(os.path.join(out_dir, "rapport_analyse.md"), "w", encoding="utf-8") as mf:
                    mf.write(result.get("markdown_report", ""))

            self._update_job(
                job_id,
                job_status="done",
                progress=100,
                step=f"Done! Analyzed {result['counts']['total']} claim(s) ({result['counts']['incorrect']} error(s)).",
                result=result,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                job_status="error",
                progress=0,
                step=f"Verification failed: {exc}",
                error=str(exc),
            )
        finally:
            self._prune_jobs_and_runs()
            if tmp_pdf and os.path.isfile(tmp_pdf):
                try:
                    os.remove(tmp_pdf)
                except Exception:
                    pass
