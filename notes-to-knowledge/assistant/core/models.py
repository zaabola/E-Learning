"""Shared types for the whole project. Later phases fill them; they are defined now so every module agrees."""

from typing import Literal

from pydantic import BaseModel

Lang = Literal["fr", "en", "mixed", "unknown"]
BlockType = Literal[
    "heading", "paragraph", "list", "table", "formula",
    "figure_description", "image_text", "transcript_segment", "code",
]


class Block(BaseModel):
    id: str
    type: BlockType
    text: str                                   # Markdown (LaTeX for math)
    level: int | None = None                    # heading level
    page: int | None = None                     # PDF/office page or slide number
    bbox: tuple[float, float, float, float] | None = None
    start_s: float | None = None                # audio timestamps
    end_s: float | None = None
    extractor: str
    confidence: float | None = None
    verified_by: list[str] = []                 # second extractor that agreed (formulas)
    important: bool = False                     # teacher emphasis, "à retenir" boxes
    language: Lang = "unknown"
    section_path: list[str] = []
    image_path: str | None = None               # PNG crop of a figure / formula / table zone (P1-T28)
    # Developer debug data (P1-T15: model, cache, time, SigLIP 2 score, raw OCR...). NEVER shown in the
    # student interface and NEVER used for chunking, embedding or indexing (P1-T18, P1-T19).
    debug: dict = {}


class PageReport(BaseModel):
    page: int
    page_class: Literal["TEXT", "MIXED", "SCANNED", "COMPLEX"] | None = None
    reason: str | None = None                   # why the page got its class (P1-T13)
    vector_figures: list[dict] = []             # accepted vector figures: {bbox, score, signals} (P1-T13)
    text_chars: int = 0
    image_coverage: float = 0.0
    images_total: int = 0
    images_processed: int = 0
    extractors: list[str] = []
    rerouted_by_missed_text: bool = False
    duration_ms: int = 0
    warnings: list[str] = []


class DocumentIR(BaseModel):
    doc_id: str
    notebook_id: str
    filename: str
    kind: Literal["pdf", "image", "audio", "text", "markdown", "docx", "pptx"]
    language: Lang = "unknown"
    title: str | None = None
    blocks: list[Block] = []
    page_reports: list[PageReport] = []
    warnings: list[str] = []
    pipeline_version: str = "1"


class Chunk(BaseModel):
    id: str                                     # uuid5 string (Qdrant point id)
    key: str                                    # f"{doc_id}:c{n}"
    notebook_id: str
    doc_id: str
    filename: str
    kind: str
    order: int
    text: str                                   # text shown to the LLM
    embed_text: str                             # text with contextual header (what gets embedded)
    section_path: list[str] = []
    page_start: int | None = None
    page_end: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    language: Lang = "unknown"
    important: bool = False
    block_ids: list[str] = []
    min_confidence: float | None = None
    image_paths: list[str] = []                 # crops of the chunk's blocks (Block.image_path), for the chat (P1-T22)
    concept_ids: list[str] = []


class Citation(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None = None
    start_s: float | None = None
    snippet: str
    section_path: list[str] = []                # P1-T22: shown with the citation
    image_path: str | None = None               # P1-T22: figure crop of the cited chunk, when it has one
