"""Chunker (P1-T18, decision 009): the blocks of a DocumentIR → chunks for the index and the chat.

Input: a DocumentIR whose blocks are in reading order with their section_path — merged blocks for a PDF (P1-T17,
`merge_document`: final ids, regular heading levels, title out of the section_path), or the blocks of a text /
Markdown file (P1-T06). Rules (thresholds in config.yaml `chunking:`):

- a heading of level ≤ `section_break_max_level` (2 = chapter) starts a new chunk;
- a chunk is closed once it reaches `target_tokens` before a new content block, and never grows past `max_tokens`;
- `atomic_types` blocks (table, formula, list, figure description) are never split: too big → their own chunk
  (no table row split, decision 009); a too long paragraph is split at sentence boundaries;
- a heading is never the last block of a chunk;
- a size split inside one section starts with the last sentences of the previous paragraph (overlap);
- the document title is never in the section_path (Markdown files keep it there: it is removed here).

Only Block.text and the metadata fields are read. **Block.debug is never read**: it never reaches the chunk text,
the embedded text, the vectors or the payload (notes of P1-T15 / P1-T18).
"""

import hashlib
import logging
import re
import uuid
from collections import Counter
from dataclasses import dataclass

from assistant.core.config import get_settings
from assistant.core.models import Block, Chunk, DocumentIR, Lang

log = logging.getLogger(__name__)

# Sentence boundary of the guide (end mark, spaces, capital letter), plus …, closing quotes, « and digits.
_BOUNDARY = re.compile(r"(?<=[.!?…»\"])\s+(?=[«\"(A-ZÀ-ÝÉÈÊ0-9])")
# Words ending with a full stop that do not end a sentence (compared lowercase, without the dot).
_ABBREVIATIONS = {"m", "mme", "mlle", "mm", "dr", "pr", "st", "ste", "p", "pp", "cf", "ex", "etc", "fig", "chap",
                  "vol", "n", "no", "art", "env", "resp", "vs", "e.g", "i.e", "c.-à-d", "al"}
_LAST_WORD = re.compile(r"(\S+)\.$")


def _cfg() -> dict:
    return get_settings().section("chunking")


def approx_tokens(text: str) -> int:
    return max(1, int(len(text) / float(_cfg()["chars_per_token"])))


def split_sentences(text: str) -> list[str]:
    """Sentences of a paragraph. "M. Dupont", "p. 3", "etc." and initials ("J. Martin") do not end a sentence."""
    parts = [p for p in _BOUNDARY.split(text.strip()) if p]
    out: list[str] = []
    for p in parts:
        prev = out[-1] if out else None
        m = _LAST_WORD.search(prev) if prev else None
        word = m.group(1).lower().lstrip("(«\"") if m else ""
        if prev is not None and (word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha())):
            out[-1] = f"{prev} {p}"
        else:
            out.append(p)
    return out


@dataclass
class _Piece:
    block: Block
    text: str
    tokens: int

    @property
    def is_heading(self) -> bool:
        return self.block.type == "heading"


def _split_long(text: str, max_tokens: int) -> list[str]:
    """A paragraph longer than max_tokens → parts of whole sentences (a sentence still too long → split by words)."""
    units: list[str] = []
    for s in split_sentences(text):
        if approx_tokens(s) <= max_tokens:
            units.append(s)
            continue
        words, cur = s.split(), []
        for w in words:
            if cur and approx_tokens(" ".join(cur + [w])) > max_tokens:
                units.append(" ".join(cur))
                cur = []
            cur.append(w)
        if cur:
            units.append(" ".join(cur))
    parts, cur_text = [], ""
    for u in units:
        candidate = f"{cur_text} {u}".strip()
        if cur_text and approx_tokens(candidate) > max_tokens:
            parts.append(cur_text)
            cur_text = u
        else:
            cur_text = candidate
    if cur_text:
        parts.append(cur_text)
    return parts


def _pieces(blocks: list[Block], max_tokens: int, atomic: set[str]) -> list[_Piece]:
    out: list[_Piece] = []
    for b in blocks:
        if not b.text.strip():
            continue
        tokens = approx_tokens(b.text)
        if b.type != "heading" and b.type not in atomic and tokens > max_tokens:
            out.extend(_Piece(b, t, approx_tokens(t)) for t in _split_long(b.text, max_tokens))
        else:
            out.append(_Piece(b, b.text, tokens))
    return out


def _render(p: _Piece) -> str:
    if p.is_heading:
        return "#" * min(max(p.block.level or 2, 1), 6) + " " + p.text.strip()
    return p.text.strip()


def _overlap(p: _Piece, budget: int) -> str:
    """Last sentences of a paragraph piece, up to `budget` tokens (nothing if the last sentence alone is longer)."""
    if p.block.type != "paragraph" or budget <= 0:
        return ""
    taken: list[str] = []
    for s in reversed(split_sentences(p.text)):
        if approx_tokens(" ".join([s] + taken)) > budget:
            break
        taken.insert(0, s)
    return " ".join(taken)


def _language(pieces: list[_Piece]) -> Lang:
    weights: Counter[str] = Counter()
    for p in pieces:
        if p.block.language in ("fr", "en", "mixed"):
            weights[p.block.language] += len(p.text)
    return weights.most_common(1)[0][0] if weights else "unknown"  # type: ignore[return-value]


def _section(pieces: list[_Piece], title: str | None) -> list[str]:
    first = next((p for p in pieces if not p.is_heading), pieces[0])
    path = list(first.block.section_path)
    if path and title and path[0].strip() == title.strip():
        path = path[1:]
    return path


def embed_text(text: str, *, notebook_name: str, filename: str, title: str | None, section_path: list[str]) -> str:
    head = [f"[Cours: {notebook_name}]", f"[Fichier: {filename}]"]
    if title:
        head.append(f"[Titre: {title}]")
    if section_path:
        head.append(f"[Section: {' > '.join(section_path)}]")
    return " ".join(head) + "\n" + text


def chunk_id(key: str, text: str) -> str:
    """uuid5 of the key + the text hash: a changed text gives a new id (clean re-indexing)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]))


def chunk_document(ir: DocumentIR, notebook_name: str) -> list[Chunk]:
    cfg = _cfg()
    target, max_tokens = int(cfg["target_tokens"]), int(cfg["max_tokens"])
    budget = int(float(cfg["overlap_ratio"]) * target)
    break_level = int(cfg["section_break_max_level"])
    atomic = set(cfg.get("atomic_types") or [])
    title = ir.title

    groups: list[tuple[list[_Piece], str]] = []          # (pieces, overlap prefix)
    cur: list[_Piece] = []
    prefix = ""

    def tokens() -> int:
        return (approx_tokens(prefix) if prefix else 0) + sum(p.tokens for p in cur)

    def close() -> None:
        nonlocal cur, prefix
        if cur:                                           # headings only happens at the very end: kept anyway
            groups.append((cur, prefix))
        cur, prefix = [], ""

    for p in _pieces(ir.blocks, max_tokens, atomic):
        has_content = any(not q.is_heading for q in cur)
        if p.is_heading:
            # headings alone are never a chunk: a chapter heading closes the chunk only if it has content
            if has_content and ((p.block.level or 2) <= break_level or tokens() + p.tokens > max_tokens
                                or tokens() >= target):
                close()
            cur.append(p)
            continue
        if has_content and (tokens() + p.tokens > max_tokens or tokens() >= target):
            carry: list[_Piece] = []
            while cur and cur[-1].is_heading:              # a heading is never the last block of a chunk
                carry.insert(0, cur.pop())
            last = cur[-1] if cur else None
            same_section = last is not None and not carry and last.block.section_path == p.block.section_path
            close()
            cur = carry
            if same_section:
                prefix = _overlap(last, budget)  # type: ignore[arg-type]
                if prefix and approx_tokens(prefix) + p.tokens > max_tokens:
                    prefix = ""                            # the overlap never pushes a chunk past max_tokens
        cur.append(p)
    close()

    chunks: list[Chunk] = []
    for order, (pieces, pre) in enumerate(groups):
        text = "\n\n".join(([pre] if pre else []) + [_render(p) for p in pieces])
        blocks = list({id(p.block): p.block for p in pieces}.values())
        pages = [b.page for b in blocks if b.page is not None]
        confidences = [b.confidence for b in blocks if b.confidence is not None]
        section = _section(pieces, title)
        key = f"{ir.doc_id}:c{order}"
        chunks.append(Chunk(
            id=chunk_id(key, text), key=key, notebook_id=ir.notebook_id, doc_id=ir.doc_id, filename=ir.filename,
            kind=ir.kind, order=order, text=text,
            embed_text=embed_text(text, notebook_name=notebook_name, filename=ir.filename, title=title,
                                  section_path=section),
            section_path=section, page_start=min(pages) if pages else None, page_end=max(pages) if pages else None,
            language=_language(pieces), important=any(b.important for b in blocks),
            block_ids=[b.id for b in blocks], min_confidence=min(confidences) if confidences else None,
            image_paths=list(dict.fromkeys(b.image_path for b in blocks if b.image_path)),
        ))
    log.info("document %s: %d blocks → %d chunks", ir.doc_id[:8], len(ir.blocks), len(chunks))
    return chunks
