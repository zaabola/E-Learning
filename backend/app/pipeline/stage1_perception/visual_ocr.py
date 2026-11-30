from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

from app.models.schemas import ExtractedUnit, Modality, ProvenancePointer
from app.pipeline.stage1_perception.common import (
    detect_formula,
    estimate_token_count,
    make_unit_id,
)
from app.services.llm_client import LLMConfigurationError, qwen_client

logger = logging.getLogger(__name__)

_ocr_engine: Any = None


def _get_ocr_engine() -> Any:
    """
    Lazy-loads RapidOCR (official PaddleOCR neural weights over ONNX Runtime).
    Lightweight (~150 MB RAM) and works cleanly on Windows CPU/GPU.
    """
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    return _ocr_engine


def run_ocr(image_path: Path) -> Tuple[str, Optional[List[float]], Optional[float]]:
    """
    Runs real PaddleOCR-ONNX inference returning:
    - concatenated text
    - enclosing bounding box [x1, y1, x2, y2] in pixels
    - mean OCR confidence score
    """
    engine = _get_ocr_engine()
    result, _ = engine(str(image_path))
    if not result:
        return "", None, None

    texts: List[str] = []
    confs: List[float] = []
    xs: List[float] = []
    ys: List[float] = []

    for item in result:
        # item = [quad_points, text, confidence]
        quad, txt, conf = item[0], str(item[1]).strip(), float(item[2])
        if not txt:
            continue
        texts.append(txt)
        confs.append(conf)
        for pt in quad:
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))

    if not texts:
        return "", None, None

    bbox = [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]
    avg_conf = round(sum(confs) / len(confs), 4)
    return "\n".join(texts), bbox, avg_conf


async def extract_image(
    course_id: str,
    source_id: str,
    image_path: Path,
    source_file: str,
    modality: Modality = Modality.IMAGE,
    timestamp_start: Optional[float] = None,
    timestamp_end: Optional[float] = None,
    normalized_position: float = 0.0,
    keyframe_rel_path: Optional[str] = None,
) -> List[ExtractedUnit]:
    """
    Combines real OCR (RapidOCR/PaddleOCR) with Qwen2.5-VL multimodal visual
    comprehension for diagrams, equations, whiteboard photos, and video keyframes.
    """
    ocr_text, bbox, ocr_conf = run_ocr(image_path)

    vlm_desc: Optional[str] = None
    vlm_status = "skipped_unconfigured"
    if qwen_client.is_vlm_configured():
        try:
            vlm_desc = await qwen_client.describe_image(image_path, ocr_hint=ocr_text)
            vlm_status = "qwen2.5_vl_ok"
        except LLMConfigurationError:
            vlm_status = "skipped_unconfigured"
        except Exception as exc:
            logger.warning("Qwen2.5-VL inference failed for %s: %s", image_path.name, exc)
            vlm_status = f"vlm_error: {type(exc).__name__}"

    parts: List[str] = []
    if vlm_desc:
        parts.append(f"[Visual Analysis — {source_file}]\n{vlm_desc}")
    if ocr_text:
        parts.append(f"[OCR Extracted Text]\n{ocr_text}")

    combined = "\n\n".join(parts).strip()
    if not combined:
        return []

    unit = ExtractedUnit(
        unit_id=make_unit_id("vis" if modality == Modality.VIDEO_KEYFRAME else "img"),
        course_id=course_id,
        text=combined,
        modality=modality,
        provenance=ProvenancePointer(
            source_id=source_id,
            source_file=source_file,
            modality=modality,
            timestamp_start=timestamp_start,
            timestamp_end=timestamp_end,
            bounding_box=bbox,
            keyframe_path=keyframe_rel_path or str(image_path),
        ),
        normalized_position=round(normalized_position, 4),
        token_count=estimate_token_count(combined),
        has_formula=detect_formula(combined),
        ocr_confidence=ocr_conf,
        vlm_description=vlm_desc,
        metadata={"vlm_status": vlm_status},
    )
    return [unit]
