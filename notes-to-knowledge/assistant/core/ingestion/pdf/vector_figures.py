"""Vector figures, step "WHERE" (P1-T13 note, decision 003 update of 2026-11-22). Code only, no model.

Diagrams drawn with lines, rectangles and curves (not images) would leave a page TEXT and lose the arrows.
Here the pdfplumber drawings outside the tables are grouped into candidate zones, and each zone gets signals
that tell a diagram (boxes joined by connectors) from a framed text box ("À retenir"). Runs inside
`analyze_page` (CPU pool, pdfplumber page already open): it gets its thresholds as arguments, never
imports CLIP. Step "WHAT" (SigLIP 2, only for the zones the code cannot decide) is in classify.py.

Coordinates: PDF points, origin at the top-left (pdfplumber convention, decision 004).
"""

from typing import Literal

from pydantic import BaseModel

BBox = tuple[float, float, float, float]
CodeVerdict = Literal["figure", "boxed_text", "unclear"]


class VectorParams(BaseModel):
    """Thresholds from config.yaml `pdf:` (passed to the pool as a value)."""
    group_gap_pt: float
    min_area_ratio: float
    box_min_pt: float
    border_tol_pt: float = 1.5
    min_connector_pt: float = 5.0
    boxed_text_min_text_ratio: float
    figure_min_boxes: int
    figure_min_connectors: int

    @classmethod
    def from_config(cls, cfg: dict) -> "VectorParams":
        return cls(
            group_gap_pt=float(cfg["vector_group_gap_pt"]),
            min_area_ratio=float(cfg["vector_figure_min_area_ratio"]),
            box_min_pt=float(cfg["vector_box_min_pt"]),
            border_tol_pt=float(cfg.get("vector_border_tol_pt", 1.5)),
            min_connector_pt=float(cfg.get("vector_min_connector_pt", 5.0)),
            boxed_text_min_text_ratio=float(cfg["boxed_text_min_text_ratio"]),
            figure_min_boxes=int(cfg["vector_figure_min_boxes"]),
            figure_min_connectors=int(cfg["vector_figure_min_connectors"]),
        )


class VectorSignals(BaseModel):
    drawings: int              # lines + rects + curves in the zone
    boxes: int                 # shapes with both sides ≥ box_min_pt
    connectors: int            # lines / curves that are not a box, not a small shape, not on a box border
    small_shapes: int          # curves / rects smaller than box_min_pt on both sides (arrowheads, bullets)
    text_ratio: float          # area of the text-layer characters inside the zone / zone area


class VectorCandidate(BaseModel):
    bbox: BBox
    area_ratio: float          # zone area / page area
    signals: VectorSignals
    verdict: CodeVerdict       # "unclear" → CLIP decides when layout.enabled


def _w(b: BBox) -> float:
    return b[2] - b[0]


def _h(b: BBox) -> float:
    return b[3] - b[1]


def _gap(a: BBox, b: BBox) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy)


def _union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _inside(b: BBox, outer: BBox, tol: float = 1.0) -> bool:
    return (outer[0] - tol <= b[0] and outer[1] - tol <= b[1]
            and b[2] <= outer[2] + tol and b[3] <= outer[3] + tol)


def _on_border(seg: BBox, box: BBox, tol: float) -> bool:
    """A segment lying along one edge of a box (the frame of a framed text box)."""
    if not _inside(seg, box, tol):
        return False
    horizontal_edge = any(abs(seg[1] - y) <= tol and abs(seg[3] - y) <= tol for y in (box[1], box[3]))
    vertical_edge = any(abs(seg[0] - x) <= tol and abs(seg[2] - x) <= tol for x in (box[0], box[2]))
    return horizontal_edge or vertical_edge


def group_drawings(drawings: list[tuple[str, BBox]], gap: float) -> list[tuple[BBox, list[tuple[str, BBox]]]]:
    """Merge drawings whose bboxes are closer than `gap` points (transitively) into zones."""
    groups: list[tuple[BBox, list[tuple[str, BBox]]]] = []
    for d in drawings:
        box, members = d[1], [d]
        merged = True
        while merged:
            merged = False
            for i, (gb, gm) in enumerate(groups):
                if _gap(gb, box) <= gap:
                    groups.pop(i)
                    box, members = _union(gb, box), gm + members
                    merged = True
                    break
        groups.append((box, members))
    return groups


def signals(members: list[tuple[str, BBox]], zone: BBox, chars: list[BBox], p: VectorParams) -> VectorSignals:
    boxes = [b for _, b in members if _w(b) >= p.box_min_pt and _h(b) >= p.box_min_pt]
    small = [b for k, b in members if k != "lines" and _w(b) < p.box_min_pt and _h(b) < p.box_min_pt]
    connectors = [
        b for k, b in members
        if not (_w(b) >= p.box_min_pt and _h(b) >= p.box_min_pt)
        and not (k != "lines" and _w(b) < p.box_min_pt and _h(b) < p.box_min_pt)
        and max(_w(b), _h(b)) >= p.min_connector_pt
        and not any(_on_border(b, x, p.border_tol_pt) for x in boxes)
    ]
    area = max(_w(zone) * _h(zone), 1e-9)
    text = sum(_w(c) * _h(c) for c in chars if _inside(c, zone, 0.5))
    return VectorSignals(drawings=len(members), boxes=len(boxes), connectors=len(connectors),
                         small_shapes=len(small), text_ratio=min(1.0, text / area))


def verdict(s: VectorSignals, p: VectorParams) -> CodeVerdict:
    """Clear signals only; everything else is "unclear" (CLIP, or a warning when layout is off)."""
    if s.connectors == 0 and s.text_ratio >= p.boxed_text_min_text_ratio:
        return "boxed_text"            # a frame full of text, nothing joining boxes ("À retenir")
    if s.boxes >= p.figure_min_boxes and s.connectors >= p.figure_min_connectors:
        return "figure"                # boxes joined by lines / arrows
    return "unclear"


def find_candidates(drawings: list[tuple[str, BBox]], tables: list[BBox], chars: list[BBox],
                    page_box: BBox, p: VectorParams) -> list[VectorCandidate]:
    """drawings = [("lines" | "rects" | "curves", bbox)]; tables = table bboxes (their borders and cells
    are dropped); chars = bboxes of the non-blank text-layer characters."""
    page_area = max(_w(page_box) * _h(page_box), 1e-9)
    kept = [d for d in drawings if not any(_inside(d[1], t) for t in tables)]
    out: list[VectorCandidate] = []
    for zone, members in group_drawings(kept, p.group_gap_pt):
        ratio = _w(zone) * _h(zone) / page_area
        if ratio < p.min_area_ratio:
            continue
        s = signals(members, zone, chars, p)
        out.append(VectorCandidate(bbox=zone, area_ratio=ratio, signals=s, verdict=verdict(s, p)))
    out.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
    return out


def page_candidates(page, tables: list[BBox], p: VectorParams) -> list[VectorCandidate]:
    """Candidates of an open pdfplumber page."""
    def bb(o: dict) -> BBox:
        return (float(o["x0"]), float(o["top"]), float(o["x1"]), float(o["bottom"]))

    drawings = [(kind, bb(o)) for kind in ("lines", "rects", "curves") for o in getattr(page, kind)]
    chars = [bb(c) for c in page.chars if str(c.get("text", "")).strip()]
    page_box: BBox = tuple(float(v) for v in page.bbox)  # type: ignore[assignment]
    return find_candidates(drawings, tables, chars, page_box, p)
