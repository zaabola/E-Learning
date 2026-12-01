"""Stage 1 (script): extract text from TXT/DOCX/PDF/pasted, clean, check language."""

from __future__ import annotations

import io
import re
from pathlib import Path

from psa.schemas import ScriptDocument

_EN_STOPWORDS = set("""
a about after all also an and any are as at be because been but by can could do does
for from had has have he her his how i if in into is it its just more most my no not of
on one or our out so some than that the their them then there these they this to up us
very was we were what when which who will with would you your
""".split())


def english_likelihood(text: str) -> float:
    """Share of tokens that are common English function words, scaled to [0, 1].

    English prose is typically ~40-55% function words; we map 0.25+ to 1.0.
    A cheap, dependency-free gate, not a language identifier.
    """
    toks = re.findall(r"[A-Za-z']+", text.lower())
    if len(toks) < 5:
        return 0.0
    share = sum(t in _EN_STOPWORDS for t in toks) / len(toks)
    return round(min(1.0, share / 0.25), 3)


def _read_bytes(name: str, data: bytes) -> tuple[str, str]:
    ext = Path(name).suffix.lower()
    if ext == ".docx":
        import docx

        doc = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in doc.paragraphs), "docx"
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            return "\n\n".join((p.extract_text() or "") for p in reader.pages), "pdf"
        except ImportError:
            try:
                import pymupdf
            except ImportError:
                import fitz as pymupdf

            doc = pymupdf.open(stream=data, filetype="pdf")
            try:
                return "\n\n".join((doc[i].get_text("text") or "") for i in range(doc.page_count)), "pdf"
            finally:
                doc.close()
    return data.decode("utf-8", errors="replace"), "txt"


def clean_text(raw: str) -> list[str]:
    raw = raw.replace("\r\n", "\n").replace(" ", " ")
    raw = re.sub(r"[‘’]", "'", raw)
    raw = re.sub(r"[“”]", '"', raw)
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", raw):
        # join hard-wrapped lines inside a paragraph, but keep headings (short lines w/o period)
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        # Join only real hard wraps: the line has no sentence ending AND the next line starts
        # in lower case. Headings, bullets and complete lines stay separate paragraphs. The
        # old code joined every line of a block (despite this comment's intent), which glued
        # "1. The Problem" onto its first sentence and merged bullet lists (2026-11-23).
        buf: list[str] = []
        for ln in lines:
            bullet = bool(re.match(r"^[-*•]\s+", ln))
            ln = re.sub(r"^[-*•]\s+", "", ln)       # bullets
            ln = re.sub(r"^#+\s*", "", ln)               # markdown headings
            if (buf and not bullet and ln[:1].islower()
                    and not re.search(r"[.!?:;]\s*$", buf[-1])):
                buf[-1] = buf[-1] + " " + ln
            else:
                buf.append(ln)
        for para in buf:
            para = re.sub(r"\s+", " ", para).strip()
            if para:
                paragraphs.append(para)
    return paragraphs


def load_script(*, text: str | None = None, filename: str | None = None,
                data: bytes | None = None) -> ScriptDocument:
    if text is not None:
        raw, fmt = text, "pasted"
    elif data is not None and filename:
        raw, fmt = _read_bytes(filename, data)
    elif filename:
        p = Path(filename)
        raw, fmt = _read_bytes(p.name, p.read_bytes())
    else:
        raise ValueError("Provide script text or a file.")
    paragraphs = clean_text(raw)
    cleaned = "\n\n".join(paragraphs)
    warnings: list[str] = []
    if not cleaned:
        warnings.append("The script is empty.")
    eng = english_likelihood(cleaned)
    if cleaned and eng < 0.5:
        warnings.append("The script does not look like English text.")
    return ScriptDocument(text=cleaned, paragraphs=paragraphs, source_format=fmt,
                          english_likelihood=eng, warnings=warnings)
