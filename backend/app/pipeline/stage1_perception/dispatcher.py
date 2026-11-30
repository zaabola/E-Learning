from __future__ import annotations

from pathlib import Path
from typing import List

from app.models.schemas import ExtractedUnit, Modality
from app.pipeline.stage1_perception.audio_video import extract_audio, extract_video
from app.pipeline.stage1_perception.documents import (
    extract_docx,
    extract_pdf,
    extract_pptx,
    extract_text_file,
)
from app.pipeline.stage1_perception.visual_ocr import extract_image


EXTENSION_TO_MODALITY = {
    ".mp4": Modality.VIDEO,
    ".mkv": Modality.VIDEO,
    ".webm": Modality.VIDEO,
    ".mov": Modality.VIDEO,
    ".mp3": Modality.AUDIO,
    ".wav": Modality.AUDIO,
    ".m4a": Modality.AUDIO,
    ".ogg": Modality.AUDIO,
    ".flac": Modality.AUDIO,
    ".pdf": Modality.PDF,
    ".pptx": Modality.PPTX,
    ".docx": Modality.DOCX,
    ".txt": Modality.TXT,
    ".md": Modality.TXT,
    ".png": Modality.IMAGE,
    ".jpg": Modality.IMAGE,
    ".jpeg": Modality.IMAGE,
    ".webp": Modality.IMAGE,
}


def detect_modality(filename: str) -> Modality:
    ext = Path(filename).suffix.lower()
    if ext not in EXTENSION_TO_MODALITY:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Supported: {', '.join(sorted(EXTENSION_TO_MODALITY))}"
        )
    return EXTENSION_TO_MODALITY[ext]


async def run_stage1_for_source(
    course_id: str,
    source_id: str,
    file_path: Path,
    source_file: str,
    modality: Modality,
) -> List[ExtractedUnit]:
    if modality == Modality.PDF:
        return extract_pdf(course_id, source_id, file_path, source_file)
    if modality == Modality.PPTX:
        return extract_pptx(course_id, source_id, file_path, source_file)
    if modality == Modality.DOCX:
        return extract_docx(course_id, source_id, file_path, source_file)
    if modality in (Modality.TXT, Modality.RAW_TEXT):
        return extract_text_file(course_id, source_id, file_path, source_file, modality=modality)
    if modality == Modality.IMAGE:
        return await extract_image(course_id, source_id, file_path, source_file, modality=Modality.IMAGE)
    if modality == Modality.AUDIO:
        return await extract_audio(course_id, source_id, file_path, source_file)
    if modality == Modality.VIDEO:
        return await extract_video(course_id, source_id, file_path, source_file)
    raise ValueError(f"Unsupported modality for Stage 1 extraction: {modality}")
