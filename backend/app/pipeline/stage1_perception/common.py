from __future__ import annotations

import re
import uuid
from typing import List


FORMULA_PATTERNS = [
    r"\$[^$]+\$",
    r"\\frac\{",
    r"\\sum|\\int|\\sqrt|\\alpha|\\beta|\\gamma|\\theta|\\lambda|\\sigma|\\nabla",
    r"[A-Za-z]\s*=\s*[-+]?\d*\.?\d*[A-Za-z\(\)]+",
    r"\b(?:O\([^)]+\)|f\(x\)|P\([^)]+\)|E\[[^\]]+\]|argmin|argmax|softmax)\b",
    r"[∑∫√≈≠≤≥±∂∇∞→⇒∈∀∃]",
]
_FORMULA_RE = re.compile("|".join(FORMULA_PATTERNS))


def make_unit_id(prefix: str = "u") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def estimate_token_count(text: str) -> int:
    # Lightweight language-agnostic word/subword token approximation (EN/FR/AR)
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return len(tokens)


def detect_formula(text: str) -> bool:
    return bool(_FORMULA_RE.search(text))


def split_into_chunks(text: str, max_words: int = 160, overlap_words: int = 20) -> List[str]:
    """
    Splits long paragraphs cleanly on sentence boundaries while keeping chunks
    compact enough for dense semantic alignment and grounded citation.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    words = cleaned.split()
    if len(words) <= max_words:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?؟])\s+", cleaned)
    chunks: List[str] = []
    buf: List[str] = []
    buf_words = 0

    for sent in sentences:
        sw = len(sent.split())
        if buf and buf_words + sw > max_words:
            chunks.append(" ".join(buf))
            # Retain tail overlap for continuity
            overlap_tokens = " ".join(buf).split()[-overlap_words:]
            buf = [" ".join(overlap_tokens), sent] if overlap_tokens else [sent]
            buf_words = sum(len(s.split()) for s in buf)
        else:
            buf.append(sent)
            buf_words += sw

    if buf:
        chunks.append(" ".join(buf))
    return chunks
