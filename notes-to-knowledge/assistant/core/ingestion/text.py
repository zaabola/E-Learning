"""Text and Markdown files → Document IR (P1-T06).

`markdown_to_blocks()` is reusable: the vision transcription of scanned pages (P1-T16) and of handwritten
notes (Phase 3) is Markdown and goes through the same parser.
"""

import logging
import re
import unicodedata
from pathlib import PurePath
from typing import Literal

from markdown_it import MarkdownIt
from markdown_it.token import Token
from mdit_py_plugins.dollarmath import dollarmath_plugin

from assistant.core.config import get_settings
from assistant.core.ingestion.ir_store import block_id
from assistant.core.ingestion.normalize import detect_language, document_language, normalize_text
from assistant.core.ingestion.router import decode_text
from assistant.core.models import Block, BlockType, DocumentIR

log = logging.getLogger(__name__)

_MD = MarkdownIt("commonmark").enable("table").use(dollarmath_plugin)
_CONTAINERS = {"bullet_list_open": "list", "ordered_list_open": "list", "table_open": "table",
               "blockquote_open": "paragraph"}
_QUOTE_MARK = re.compile(r"^\s*> ?", re.MULTILINE)
# "> **Figure :** …" (the vision transcription's figure format, P1-T09) → figure_description block.
_FIGURE_PREFIX = re.compile(r"^\s*\*\*\s*figure\s*:\s*\*\*\s*|^\s*\*\*\s*figure\s*\*\*\s*:\s*", re.IGNORECASE)

# Plain-text heading patterns → level.
_KEYWORD = re.compile(r"^(chapitre|chapter|partie|part)\s+([0-9]+|[IVXLCDM]+)\b", re.IGNORECASE)
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+\S")
_ROMAN = re.compile(r"^[IVXLCDM]+[.)]\s+\S")
_LIST_LINE = re.compile(r"^\s*([-•*]|\d+[.)])\s+\S")
_PARAGRAPHS = re.compile(r"\n[ \t]*\n")


class _Builder:
    """Accumulates blocks with ids and keeps section_path updated from headings."""

    def __init__(self, doc_id: str, extractor: str, page: int | None, section_path: list[str] | None):
        self.doc_id, self.extractor, self.page = doc_id, extractor, page
        self.stack: list[tuple[int, str]] = [(i + 1, t) for i, t in enumerate(section_path or [])]
        self.blocks: list[Block] = []

    def add(self, type_: BlockType, text: str, level: int | None = None, *, normalize: bool = True) -> None:
        text = normalize_text(text) if normalize else unicodedata.normalize("NFC", text).strip("\n")
        if not text.strip():
            return
        if type_ == "heading":
            assert level is not None
            while self.stack and self.stack[-1][0] >= level:
                self.stack.pop()
            self.stack.append((level, text))
        lang = (detect_language(text) if type_ in ("heading", "paragraph", "list", "table", "figure_description")
                else "unknown")
        self.blocks.append(Block(
            id=block_id(self.doc_id, self.page, len(self.blocks)), type=type_, text=text, level=level,
            page=self.page, extractor=self.extractor, language=lang, section_path=[t for _, t in self.stack],
        ))


def _close_index(tokens: list[Token], i: int) -> int:
    close = tokens[i].type.replace("_open", "_close")
    level = tokens[i].level
    for j in range(i + 1, len(tokens)):
        if tokens[j].type == close and tokens[j].level == level:
            return j
    return len(tokens) - 1


def markdown_to_blocks(md: str, *, doc_id: str, extractor: str, page: int | None = None,
                       section_path: list[str] | None = None) -> list[Block]:
    """Markdown → blocks: headings (with level), paragraphs, lists (one block per whole list), tables,
    code, formulas ($$…$$). Inline $…$ stays inside its paragraph. Block text is sliced from the source,
    so bullets, emphasis, tables and LaTeX stay exactly as written.
    `section_path` continues the heading path of a previous page."""
    md = md.replace("\r\n", "\n").replace("\r", "\n")
    lines = md.split("\n")
    tokens = _MD.parse(md)
    b = _Builder(doc_id, extractor, page, section_path)

    def source(tok: Token) -> str:
        start, end = tok.map or (0, 0)
        return "\n".join(lines[start:end])

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.level != 0:
            i += 1
            continue
        if tok.type == "heading_open":
            b.add("heading", tokens[i + 1].content, level=int(tok.tag[1]))
            i = _close_index(tokens, i)
        elif tok.type == "paragraph_open":
            b.add("paragraph", tokens[i + 1].content)
            i = _close_index(tokens, i)
        elif tok.type in _CONTAINERS:
            text = source(tok)
            type_ = _CONTAINERS[tok.type]
            if tok.type == "blockquote_open":
                text = _QUOTE_MARK.sub("", text)
                if _FIGURE_PREFIX.match(text):
                    text, type_ = _FIGURE_PREFIX.sub("", text, count=1), "figure_description"
            b.add(type_, text)  # type: ignore[arg-type]
            i = _close_index(tokens, i)
        elif tok.type in ("fence", "code_block"):
            b.add("code", tok.content, normalize=False)
        elif tok.type.startswith("math_block"):
            b.add("formula", tok.content.strip())
        # hr, html_block, front matter: ignored
        i += 1
    return b.blocks


def _plain_heading_level(line: str, is_last: bool) -> int | None:
    """Heading heuristic for plain text: short line, no final period, followed by a blank line, and
    ALL CAPS, numbered (1. / 1.2 / I. / Chapitre 3 / Partie II), or ending with ':' (few words)."""
    cfg = get_settings().section("text")
    line = line.strip()
    if is_last or not line or len(line) >= cfg.get("heading_max_chars", 80) or line.endswith("."):
        return None
    if _KEYWORD.match(line) or _ROMAN.match(line):
        return 1
    if m := _NUMBERED.match(line):
        return min(m.group(1).count(".") + 1, 6)
    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        return 1
    if line.endswith(":") and len(line.rstrip(":").split()) <= cfg.get("heading_colon_max_words", 4):
        return 3
    return None


def plain_text_to_blocks(text: str, *, doc_id: str, extractor: str = "text") -> list[Block]:
    """Plain text → blocks: blank-line separated paragraphs, heading heuristic, bullet-only paragraphs → list."""
    b = _Builder(doc_id, extractor, None, None)
    chunks = [c for c in _PARAGRAPHS.split(normalize_text(text)) if c.strip()]
    for n, chunk in enumerate(chunks):
        chunk_lines = [l for l in chunk.split("\n") if l.strip()]
        if len(chunk_lines) == 1 and (level := _plain_heading_level(chunk_lines[0], n == len(chunks) - 1)):
            b.add("heading", chunk_lines[0], level=level)
        elif all(_LIST_LINE.match(l) for l in chunk_lines):
            b.add("list", chunk)
        else:
            b.add("paragraph", chunk)
    return b.blocks


def extract_text_file(doc_id: str, notebook_id: str, filename: str, data: bytes,
                      kind: Literal["text", "markdown"]) -> DocumentIR:
    text = decode_text(data)
    if text is None:
        raise ValueError(f"Document {doc_id} could not be decoded as text")
    if kind == "markdown":
        blocks = markdown_to_blocks(text, doc_id=doc_id, extractor="markdown")
    else:
        blocks = plain_text_to_blocks(text, doc_id=doc_id)
    title = next((bl.text for bl in blocks if bl.type == "heading"), None)
    log.info("document %s: %d blocks from %s", doc_id[:8], len(blocks), kind)
    return DocumentIR(doc_id=doc_id, notebook_id=notebook_id, filename=filename, kind=kind,
                      language=document_language(blocks), title=title or PurePath(filename).stem, blocks=blocks)
