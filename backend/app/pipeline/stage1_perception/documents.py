from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional

import pymupdf as fitz  # PyMuPDF
from docx import Document as DocxDocument
from pptx import Presentation

from app.config import settings
from app.models.schemas import ExtractedUnit, Modality, ProvenancePointer
from app.pipeline.stage1_perception.common import (
    detect_formula,
    estimate_token_count,
    make_unit_id,
    split_into_chunks,
)

logger = logging.getLogger(__name__)


def _normalize_pdf_text(text: str) -> str:
    """
    Repairs common LaTeX/Type1 PDF artifacts: detached combining accents
    ('´e' -> 'é', '`a' -> 'à'), control chars (\x10..), and collapsed spaces.
    """
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    accent_map = [
        (r"[´ˊ]\s*e", "é"), (r"[´ˊ]\s*E", "É"),
        (r"`\s*a", "à"), (r"`\s*A", "À"),
        (r"`\s*e", "è"), (r"`\s*E", "È"),
        (r"`\s*u", "ù"),
        (r"[ˆ^]\s*e", "ê"), (r"[ˆ^]\s*a", "â"), (r"[ˆ^]\s*o", "ô"),
        (r"[ˆ^]\s*i", "î"), (r"[ˆ^]\s*u", "û"),
        (r"¨\s*i", "ï"), (r"¨\s*e", "ë"),
        (r"¸\s*c", "ç"), (r"¸\s*C", "Ç"),
    ]
    for pat, repl in accent_map:
        text = re.sub(pat, repl, text)
    text = re.sub(r"([,;:])([A-Za-zÀ-ÖØ-öø-ÿ])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _join_line_spans_with_spacing(spans: list) -> str:
    """
    Joins PyMuPDF spans while restoring missing spaces using horizontal bbox gaps
    (critical for LaTeX-compiled PDFs where spaces are encoded as glyph offsets).
    """
    parts: List[str] = []
    prev_x1: Optional[float] = None
    for span in spans:
        t = span.get("text", "")
        if not t:
            continue
        bbox = span.get("bbox")
        sz = float(span.get("size", 10.0) or 10.0)
        if prev_x1 is not None and bbox and len(bbox) == 4:
            gap = float(bbox[0]) - prev_x1
            if gap > max(1.4, sz * 0.14):
                if parts and not parts[-1].endswith(" ") and not t.startswith(" "):
                    parts.append(" ")
        parts.append(t)
        if bbox and len(bbox) == 4:
            prev_x1 = float(bbox[2])
    return "".join(parts).strip()


def extract_pdf(
    course_id: str,
    source_id: str,
    file_path: Path,
    source_file: str,
) -> List[ExtractedUnit]:
    """
    PyMuPDF extractor preserving page numbers, font-size-derived heading hierarchy,
    figure captions, bounding boxes, and proper word spacing on LaTeX PDFs.
    """
    doc = fitz.open(str(file_path))
    total_pages = max(len(doc), 1)
    units: List[ExtractedUnit] = []
    active_heading: Optional[str] = None

    try:
        # Compute median body font size across first 10 pages for heading inference
        font_sizes: List[float] = []
        for idx in range(min(len(doc), 10)):
            page_dict = doc[idx].get_text("dict")
            for block in page_dict.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        sz = float(span.get("size", 0))
                        if sz > 0 and span.get("text", "").strip():
                            font_sizes.append(sz)
        font_sizes.sort()
        median_font = font_sizes[len(font_sizes) // 2] if font_sizes else 11.0

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            norm_pos = page_idx / max(total_pages - 1, 1) if total_pages > 1 else 0.0
            page_dict = page.get_text("dict")
            word_spaced_blocks = page.get_text("blocks")

            page_blocks_text: List[tuple[str, List[float], Optional[int]]] = []
            for b_idx, block in enumerate(page_dict.get("blocks", [])):
                if block.get("type") != 0:
                    continue
                bbox = [round(float(v), 2) for v in block.get("bbox", [0, 0, 0, 0])]
                lines_txt: List[str] = []
                max_span_size = 0.0
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    for span in spans:
                        if span.get("text", "").strip():
                            max_span_size = max(max_span_size, float(span.get("size", 0)))
                    joined = _join_line_spans_with_spacing(spans)
                    if joined:
                        lines_txt.append(joined)
                block_text = _normalize_pdf_text(" ".join(lines_txt))

                # Prefer PyMuPDF native blocks text if it preserves more word spaces
                if b_idx < len(word_spaced_blocks) and len(word_spaced_blocks[b_idx]) >= 5:
                    native_txt = _normalize_pdf_text(str(word_spaced_blocks[b_idx][4]))
                    if native_txt.count(" ") > block_text.count(" "):
                        block_text = native_txt

                if not block_text:
                    continue

                heading_level: Optional[int] = None
                if max_span_size >= median_font * 1.45 and len(block_text.split()) <= 18:
                    heading_level = 1
                    active_heading = block_text
                elif max_span_size >= median_font * 1.2 and len(block_text.split()) <= 20:
                    heading_level = 2
                    active_heading = block_text

                page_blocks_text.append((block_text, bbox, heading_level))

            # Group short contiguous body blocks into cohesive chunks while keeping figure captions intact
            buffer_text: List[str] = []
            buffer_bbox: Optional[List[float]] = None
            buffer_heading_level: Optional[int] = None

            def flush_buffer() -> None:
                nonlocal buffer_text, buffer_bbox, buffer_heading_level
                combined = "\n".join(buffer_text).strip()
                if not combined:
                    return
                for chunk in split_into_chunks(combined, max_words=170):
                    units.append(
                        ExtractedUnit(
                            unit_id=make_unit_id("pdf"),
                            course_id=course_id,
                            text=chunk,
                            modality=Modality.PDF,
                            provenance=ProvenancePointer(
                                source_id=source_id,
                                source_file=source_file,
                                modality=Modality.PDF,
                                page_number=page_num,
                                bounding_box=buffer_bbox,
                                heading_path=active_heading,
                            ),
                            normalized_position=round(norm_pos, 4),
                            token_count=estimate_token_count(chunk),
                            has_formula=detect_formula(chunk),
                            heading_level=buffer_heading_level,
                            metadata={"total_pages": total_pages},
                        )
                    )
                buffer_text = []
                buffer_bbox = None
                buffer_heading_level = None

            for btxt, bbox, hlevel in page_blocks_text:
                is_caption = bool(re.match(r"^(?:Fig(?:ure)?|Table|Equation|Diagram)\s*\.?\s*\d+", btxt, re.I))
                if hlevel in (1, 2) or is_caption:
                    flush_buffer()
                    buffer_text = [btxt]
                    buffer_bbox = bbox
                    buffer_heading_level = hlevel
                    if is_caption:
                        flush_buffer()
                else:
                    buffer_text.append(btxt)
                    if buffer_bbox is None:
                        buffer_bbox = list(bbox)
                    else:
                        buffer_bbox = [
                            min(buffer_bbox[0], bbox[0]),
                            min(buffer_bbox[1], bbox[1]),
                            max(buffer_bbox[2], bbox[2]),
                            max(buffer_bbox[3], bbox[3]),
                        ]
                    if sum(len(x.split()) for x in buffer_text) >= 140:
                        flush_buffer()

            flush_buffer()
    finally:
        doc.close()

    return units


def extract_pptx(
    course_id: str,
    source_id: str,
    file_path: Path,
    source_file: str,
) -> List[ExtractedUnit]:
    """
    python-pptx extractor preserving slide numbers, slide titles, bullet hierarchy,
    tables, and speaker notes.
    """
    prs = Presentation(str(file_path))
    total_slides = max(len(prs.slides), 1)
    units: List[ExtractedUnit] = []

    for idx, slide in enumerate(prs.slides):
        slide_num = idx + 1
        norm_pos = idx / max(total_slides - 1, 1) if total_slides > 1 else 0.0
        title_text = ""
        body_parts: List[str] = []

        if slide.shapes.title and slide.shapes.title.text:
            title_text = slide.shapes.title.text.strip()

        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
                if txt and txt != title_text:
                    body_parts.append(txt)
            elif shape.has_table:
                rows_txt = []
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    rows_txt.append(" | ".join(cells))
                if rows_txt:
                    body_parts.append("Table:\n" + "\n".join(rows_txt))

        notes_text = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()

        composed_parts = []
        if title_text:
            composed_parts.append(f"Slide {slide_num}: {title_text}")
        if body_parts:
            composed_parts.append("\n".join(body_parts))
        if notes_text:
            composed_parts.append(f"Speaker Notes: {notes_text}")

        full_slide_text = "\n".join(composed_parts).strip()
        if not full_slide_text:
            continue

        for chunk in split_into_chunks(full_slide_text, max_words=180):
            units.append(
                ExtractedUnit(
                    unit_id=make_unit_id("pptx"),
                    course_id=course_id,
                    text=chunk,
                    modality=Modality.PPTX,
                    provenance=ProvenancePointer(
                        source_id=source_id,
                        source_file=source_file,
                        modality=Modality.PPTX,
                        slide_number=slide_num,
                        page_number=slide_num,
                        heading_path=title_text or f"Slide {slide_num}",
                    ),
                    normalized_position=round(norm_pos, 4),
                    token_count=estimate_token_count(chunk),
                    has_formula=detect_formula(chunk),
                    heading_level=1 if title_text else None,
                    metadata={"total_slides": total_slides, "has_speaker_notes": bool(notes_text)},
                )
            )
    return units


def extract_docx(
    course_id: str,
    source_id: str,
    file_path: Path,
    source_file: str,
) -> List[ExtractedUnit]:
    """
    python-docx extractor preserving Word heading hierarchy and structured tables.
    """
    doc = DocxDocument(str(file_path))
    units: List[ExtractedUnit] = []
    paragraphs = [p for p in doc.paragraphs if p.text.strip()]
    total_paras = max(len(paragraphs), 1)
    active_heading: Optional[str] = None
    buf: List[str] = []
    buf_hlevel: Optional[int] = None

    def flush(pos: float) -> None:
        nonlocal buf, buf_hlevel
        text = "\n".join(buf).strip()
        if not text:
            return
        for chunk in split_into_chunks(text, max_words=170):
            units.append(
                ExtractedUnit(
                    unit_id=make_unit_id("docx"),
                    course_id=course_id,
                    text=chunk,
                    modality=Modality.DOCX,
                    provenance=ProvenancePointer(
                        source_id=source_id,
                        source_file=source_file,
                        modality=Modality.DOCX,
                        heading_path=active_heading,
                    ),
                    normalized_position=round(pos, 4),
                    token_count=estimate_token_count(chunk),
                    has_formula=detect_formula(chunk),
                    heading_level=buf_hlevel,
                )
            )
        buf = []
        buf_hlevel = None

    for idx, p in enumerate(paragraphs):
        style_name = (p.style.name or "").lower() if p.style else ""
        norm_pos = idx / max(total_paras - 1, 1) if total_paras > 1 else 0.0
        if "heading" in style_name:
            flush(norm_pos)
            active_heading = p.text.strip()
            m = re.search(r"(\d+)", style_name)
            buf_hlevel = int(m.group(1)) if m else 1
            buf = [active_heading]
        else:
            buf.append(p.text.strip())
            if sum(len(x.split()) for x in buf) >= 150:
                flush(norm_pos)
    flush(1.0)

    for t_idx, table in enumerate(doc.tables):
        rows = [" | ".join(c.text.strip() for c in r.cells) for r in table.rows]
        t_text = f"Table {t_idx + 1}:\n" + "\n".join(rows)
        units.append(
            ExtractedUnit(
                unit_id=make_unit_id("docx"),
                course_id=course_id,
                text=t_text,
                modality=Modality.DOCX,
                provenance=ProvenancePointer(
                    source_id=source_id,
                    source_file=source_file,
                    modality=Modality.DOCX,
                    heading_path=active_heading or f"Table {t_idx + 1}",
                ),
                normalized_position=1.0,
                token_count=estimate_token_count(t_text),
                has_formula=detect_formula(t_text),
            )
        )
    return units


def extract_text_file(
    course_id: str,
    source_id: str,
    file_path: Path,
    source_file: str,
    modality: Modality = Modality.TXT,
) -> List[ExtractedUnit]:
    """
    Extracts structured sections from .txt / Markdown / raw student notes.
    """
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    sections = re.split(r"\n{2,}", raw)
    units: List[ExtractedUnit] = []
    active_heading: Optional[str] = None
    non_empty = [s.strip() for s in sections if s.strip()]
    total = max(len(non_empty), 1)

    for idx, sec in enumerate(non_empty):
        norm_pos = idx / max(total - 1, 1) if total > 1 else 0.0
        heading_level: Optional[int] = None
        first_line = sec.splitlines()[0].strip()
        if first_line.startswith("#"):
            hashes = len(first_line) - len(first_line.lstrip("#"))
            heading_level = min(hashes, 3)
            active_heading = first_line.lstrip("#").strip()

        for chunk in split_into_chunks(sec, max_words=170):
            units.append(
                ExtractedUnit(
                    unit_id=make_unit_id("txt"),
                    course_id=course_id,
                    text=chunk,
                    modality=modality,
                    provenance=ProvenancePointer(
                        source_id=source_id,
                        source_file=source_file,
                        modality=modality,
                        heading_path=active_heading,
                    ),
                    normalized_position=round(norm_pos, 4),
                    token_count=estimate_token_count(chunk),
                    has_formula=detect_formula(chunk),
                    heading_level=heading_level,
                )
            )
    return units
