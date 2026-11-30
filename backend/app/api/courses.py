from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import List, Optional

import pymupdf as fitz
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response

from app.config import settings
from app.models.schemas import CourseCreate, CourseDetail, CourseSource, ExtractedUnit, Modality
from app.pipeline.stage1_perception.dispatcher import detect_modality, run_stage1_for_source
from app.storage.db import db

router = APIRouter(prefix="/api/courses", tags=["courses"])


@router.post("", response_model=CourseDetail)
async def create_course(payload: CourseCreate) -> CourseDetail:
    course_id = f"crs_{uuid.uuid4().hex[:10]}"
    return db.create_course(course_id=course_id, title=payload.title, description=payload.description)


@router.get("", response_model=List[CourseDetail])
async def list_courses() -> List[CourseDetail]:
    return db.list_courses()


@router.get("/{course_id}", response_model=CourseDetail)
async def get_course(course_id: str) -> CourseDetail:
    course = db.get_course(course_id)
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    return course


@router.delete("/{course_id}")
async def delete_course(course_id: str) -> dict:
    if not db.delete_course(course_id):
        raise HTTPException(status_code=404, detail="Course not found")
    return {"deleted": True, "course_id": course_id}


@router.post("/{course_id}/upload", response_model=List[CourseSource])
async def upload_course_files(
    course_id: str,
    files: List[UploadFile] = File(...),
    extract_immediately: bool = Form(True),
) -> List[CourseSource]:
    course = db.get_course(course_id)
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    saved_sources: List[CourseSource] = []
    course_upload_dir = settings.uploads_dir / course_id
    course_upload_dir.mkdir(parents=True, exist_ok=True)

    for upload in files:
        filename = Path(upload.filename or "untitled.txt").name
        try:
            modality = detect_modality(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        source_id = f"src_{uuid.uuid4().hex[:10]}"
        dest = course_upload_dir / f"{source_id}_{filename}"
        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        size = dest.stat().st_size

        src = CourseSource(
            source_id=source_id,
            course_id=course_id,
            filename=filename,
            modality=modality,
            file_path=str(dest),
            file_size_bytes=size,
            extracted_unit_count=0,
        )
        db.add_source(src)

        if extract_immediately:
            units = await run_stage1_for_source(
                course_id=course_id,
                source_id=source_id,
                file_path=dest,
                source_file=filename,
                modality=modality,
            )
            db.save_extracted_units(course_id, source_id, units)
            src.extracted_unit_count = len(units)

        saved_sources.append(src)

    return saved_sources


@router.post("/{course_id}/notes", response_model=CourseSource)
async def add_raw_note(
    course_id: str,
    title: str = Form("Student Notes"),
    content: str = Form(...),
    extract_immediately: bool = Form(True),
) -> CourseSource:
    course = db.get_course(course_id)
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    if not content.strip():
        raise HTTPException(status_code=400, detail="Note content cannot be empty")

    source_id = f"src_{uuid.uuid4().hex[:10]}"
    safe_name = "".join(c if c.isalnum() or c in " -_." else "_" for c in title).strip() or "student_notes"
    filename = f"{safe_name}.txt"
    course_upload_dir = settings.uploads_dir / course_id
    course_upload_dir.mkdir(parents=True, exist_ok=True)
    dest = course_upload_dir / f"{source_id}_{filename}"
    dest.write_text(content, encoding="utf-8")

    src = CourseSource(
        source_id=source_id,
        course_id=course_id,
        filename=filename,
        modality=Modality.RAW_TEXT,
        file_path=str(dest),
        file_size_bytes=dest.stat().st_size,
        extracted_unit_count=0,
    )
    db.add_source(src)

    if extract_immediately:
        units = await run_stage1_for_source(
            course_id=course_id,
            source_id=source_id,
            file_path=dest,
            source_file=filename,
            modality=Modality.RAW_TEXT,
        )
        db.save_extracted_units(course_id, source_id, units)
        src.extracted_unit_count = len(units)

    return src


@router.get("/{course_id}/units", response_model=List[ExtractedUnit])
async def get_course_units(course_id: str) -> List[ExtractedUnit]:
    if not db.get_course(course_id):
        raise HTTPException(status_code=404, detail="Course not found")
    return db.get_extracted_units(course_id)


@router.get("/sources/{source_id}/file")
async def serve_source_file(source_id: str) -> FileResponse:
    src = db.get_source(source_id)
    if not src or not Path(src.file_path).exists():
        raise HTTPException(status_code=404, detail="Source file not found")
    return FileResponse(src.file_path, filename=src.filename)


@router.get("/sources/{source_id}/pdf-page")
async def render_pdf_page_image(
    source_id: str,
    page: int = Query(1, ge=1),
    dpi: int = Query(150, ge=72, le=300),
) -> Response:
    """
    Renders the exact cited PDF page as a crisp PNG for the frontend 'View Source' drawer.
    """
    src = db.get_source(source_id)
    if not src or src.modality != Modality.PDF or not Path(src.file_path).exists():
        raise HTTPException(status_code=404, detail="PDF source not found")

    doc = fitz.open(src.file_path)
    try:
        if page < 1 or page > len(doc):
            raise HTTPException(status_code=400, detail=f"Page {page} out of range (1..{len(doc)})")
        pix = doc[page - 1].get_pixmap(dpi=dpi)
        png_bytes = pix.tobytes("png")
        return Response(content=png_bytes, media_type="image/png")
    finally:
        doc.close()


@router.get("/sources/{source_id}/text-preview")
async def preview_source_text(
    source_id: str,
    slide: Optional[int] = Query(None),
    page: Optional[int] = Query(None),
) -> dict:
    src = db.get_source(source_id)
    if not src:
        raise HTTPException(status_code=404, detail="Source not found")
    units = [u for u in db.get_extracted_units(src.course_id) if u.provenance.source_id == source_id]
    if slide is not None:
        filtered = [u for u in units if u.provenance.slide_number == slide]
        units = filtered or units
    elif page is not None:
        filtered = [u for u in units if u.provenance.page_number == page]
        units = filtered or units
    return {
        "source_id": src.source_id,
        "filename": src.filename,
        "modality": src.modality.value,
        "units": [u.model_dump() for u in units[:12]],
    }
