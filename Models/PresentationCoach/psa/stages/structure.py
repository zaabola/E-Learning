"""Script structure: headings, bullet lists, table rows and sections (P3 in
docs/limitations_and_optimization.md).

A structured document (a specification, slides pasted as text) is not a speech script:
pasted, its headings, bullet items and flattened tables arrive as separate "paragraphs".
The first real upload (2026-11-22) turned 1,152 words into 161 "ideas", most of them
headings or 2-word fragments ("Geospatial context"). The audio model then echoed those
fragments instead of quoting the speech (43 of 54 quotes).

``analyse_structure`` classifies each paragraph and assigns SECTIONS (used by pitch mode):

  title      first paragraph, short, no sentence ending          -> weight 0, shown
  heading    numbered ("2.", "4.1") or Title-Case short line      -> weight 0, shown;
             a top-level number starts a new section             (a number glued to
                                                                    content is stripped)
  list       a run of >= 2 short lines without sentence ending   -> ONE idea, items joined
  table_row  long line, no sentence punctuation, mostly Capitals -> ONE idea (not split),
             flagged. Kept counted: on the real upload the flattened "Supported Missions"
             table was exactly what the pitch summarised
  prose      everything else                                     -> unchanged

It only switches on for a STRUCTURED document (>= 3 numbered headings, or >= 30 % short
fragment lines). A prose script passes through unchanged: each paragraph is one section.
All rules are deterministic and explained to the user (nothing is silently dropped).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUM = re.compile(r"^(\d+)((?:\.\d+)*)\.?\s+(?=\S)")
_STEP = re.compile(r"^(step|phase|part)\s+\d+\b", re.I)
_SENT_END = re.compile(r"[.!?:]\s*$")
_SMALL = {"a", "an", "the", "of", "and", "or", "for", "to", "in", "on", "at", "by", "with",
          "vs", "&", "-", "—", "–", "/"}

FRAGMENT_MAX_WORDS = 8
# Bullet runs: one idea per item (False) or one idea per list (True). Measured on the real
# upload (2026-11-23): merging cut equivalent text-path matches 15 -> 4 (a pitch sentence
# naming one item no longer matched a 4-item idea), so items stay separate details; pitch
# mode handles granularity through SECTIONS instead.
MERGE_LISTS = False
TABLE_MIN_WORDS = 12


@dataclass
class Block:
    text: str              # text to extract ideas from (number prefix removed)
    kind: str              # title | heading | list | table_row | prose
    section: int           # 0-based section index
    weight: float          # 0 = shown but not counted
    note: str = ""


def _words(t: str) -> list[str]:
    return t.split()


def is_fragment(t: str) -> bool:
    """Short line without a sentence ending (bullet item or heading)."""
    w = _words(t)
    return 0 < len(w) <= FRAGMENT_MAX_WORDS and not _SENT_END.search(t)


def _title_case(t: str) -> bool:
    w = [x for x in _words(t) if re.search(r"[A-Za-z]", x) and x.lower() not in _SMALL]
    return bool(w) and all(x[0].isupper() or not x[0].isalpha() for x in w)


def _table_like(t: str) -> bool:
    w = _words(t)
    if len(w) < TABLE_MIN_WORDS or re.search(r"[.!?;]", t.rstrip(".")):
        return False
    caps = sum(1 for x in w if x[:1].isupper())
    return caps / len(w) >= 0.5


def is_structured(paragraphs: list[str]) -> bool:
    if not paragraphs:
        return False
    numbered = sum(1 for p in paragraphs if _NUM.match(p))
    fragments = sum(1 for p in paragraphs if is_fragment(_NUM.sub("", p)))
    return numbered >= 3 or (len(paragraphs) >= 6 and fragments / len(paragraphs) >= 0.3)


def analyse_structure(paragraphs: list[str], merge_lists: bool = MERGE_LISTS
                      ) -> tuple[list[Block], list[str], bool]:
    """-> (blocks, section titles, structured?)."""
    if not is_structured(paragraphs):
        return ([Block(p, "prose", i, 1.0) for i, p in enumerate(paragraphs)],
                [_short(p) for p in paragraphs], False)

    blocks: list[Block] = []
    titles: list[str] = []
    section = -1
    pending: list[str] = []          # current run of fragment lines

    def new_section(title: str) -> None:
        nonlocal section
        section += 1
        titles.append(title)

    def flush() -> None:
        nonlocal pending
        if not pending:
            return
        if section < 0:
            new_section(_short(pending[0]))
        if len(pending) == 1:
            t = pending[0]
            kind = "heading" if _title_case(t) else "prose"
            blocks.append(Block(t, kind, section, 0.0 if kind == "heading" else 1.0,
                                "heading" if kind == "heading" else ""))
        elif merge_lists:
            blocks.append(Block(", ".join(pending), "list", section, 1.0,
                                f"{len(pending)} list items joined into one idea"))
        else:      # each bullet stays one detail; a Title-Case lead line is its heading
            items = list(pending)
            if _title_case(items[0]) and not _title_case(items[1]):
                blocks.append(Block(items.pop(0), "heading", section, 0.0, "heading"))
            blocks.extend(Block(t, "list", section, 1.0, "list item") for t in items)
        pending = []

    for n, raw in enumerate(paragraphs):
        p = raw.strip()
        m = _NUM.match(p)
        body = p[m.end():] if m else p
        if m and not m.group(2):               # top-level number: new section
            flush()
            new_section(_short(body))
        elif m or _STEP.match(body):           # sub-number / "Step 2": ends a list
            flush()
        if n == 0 and not m and is_fragment(p):
            new_section(_short(p))
            blocks.append(Block(p, "title", section, 0.0, "document title"))
            continue
        if _table_like(body):
            flush()
            if section < 0:
                new_section(_short(body))
            blocks.append(Block(body, "table_row", section, 1.0,
                                "looks like a flattened table row: read as one idea"))
            continue
        if is_fragment(body):
            pending.append(body)
            continue
        flush()
        if section < 0:
            new_section(_short(body))
        blocks.append(Block(body, "prose", section, 1.0))
    flush()
    return blocks, titles, True


def _short(t: str, n: int = 6) -> str:
    w = _words(t)
    return " ".join(w[:n]) + (" …" if len(w) > n else "")
