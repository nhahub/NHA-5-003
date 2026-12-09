"""Deterministic, geometry-based reading order (no LLM involved).

Pipeline
  1. Column gutters are found from the x-projection of *narrow* fragments (<= half the page width).
     A gutter must separate columns that each hold >= 2 fragments and overlap vertically.
  2. Fragments that fully cross a gutter (headings, footers, full-width lines) are "spanning". They split
     the page into vertical zones; each zone is read column by column (right-to-left on Arabic pages),
     and spanning lines are read between zones.
  3. Inside a column, fragments become lines (vertical overlap); each line is ordered right-to-left when
     it is mostly Arabic, else left-to-right (ties follow the page direction).
  4. Lines become blocks using vertical gaps (paragraph breaks) and are labelled heading/paragraph by
     simple heuristics (bigger text, or an isolated short line without end punctuation).

Original crop metadata is untouched; only reading_order / column_index / block_index are filled in.
Known limitations: tables and forms (label/value rows) look like columns; rotated or vertical text and
irregular magazine layouts are not handled; headings are heuristic labels, not ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

from app.services.ocr.models import CropResult
from app.services.ocr.routing import ARABIC_LETTER, LATIN_LETTER

_TERMINAL = tuple(".!?:;\u061F\u06D4")


@dataclass
class TextBlock:
    lines: List[List[CropResult]]
    kind: str  # "heading" | "paragraph"
    column: Optional[int]  # None for full-width blocks

    @property
    def text(self) -> str:
        return "\n".join(" ".join(f.text.strip() for f in line) for line in self.lines)


@dataclass
class PageLayout:
    blocks: List[TextBlock]
    columns: int
    direction: str  # "ltr" | "rtl"
    gutters: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def lines(self) -> List[List[CropResult]]:
        return [line for b in self.blocks for line in b.lines]

    def summary(self) -> Dict:
        return {"columns": self.columns, "direction": self.direction, "blocks": len(self.blocks),
                "headings": sum(b.kind == "heading" for b in self.blocks)}


def _is_rtl(frags: Sequence[CropResult], default: bool = False) -> bool:
    text = " ".join(f.text for f in frags)
    ar, la = len(ARABIC_LETTER.findall(text)), len(LATIN_LETTER.findall(text))
    return default if ar == la else ar > la


def _group_lines(frags: Sequence[CropResult], median_h: float, page_rtl: bool,
                 tolerance: float = 0.5) -> List[List[CropResult]]:
    items = sorted(frags, key=lambda f: (f.bbox.center_y, f.bbox.center_x))
    lines: List[List[CropResult]] = []
    for frag in items:
        if lines:
            mean_y = sum(f.bbox.center_y for f in lines[-1]) / len(lines[-1])
            if abs(frag.bbox.center_y - mean_y) <= tolerance * median_h:
                lines[-1].append(frag)
                continue
        lines.append([frag])
    for line in lines:
        line.sort(key=lambda f: f.bbox.center_x, reverse=_is_rtl(line, page_rtl))
    return lines


def _line_top(line): return min(f.bbox.y_min for f in line)
def _line_bottom(line): return max(f.bbox.y_max for f in line)
def _line_height(line): return max(f.bbox.height for f in line)


def _split_paragraphs(lines: List[List[CropResult]], median_h: float) -> List[List[List[CropResult]]]:
    if not lines:
        return []
    gaps = [_line_top(b) - _line_bottom(a) for a, b in zip(lines, lines[1:])]
    typical = median(gaps) if len(gaps) >= 3 else 0.0
    threshold = max(0.75 * median_h, 1.8 * max(typical, 0.0))
    paragraphs, current = [], [lines[0]]
    for gap, line in zip(gaps, lines[1:]):
        if gap > threshold:
            paragraphs.append(current)
            current = [line]
        else:
            current.append(line)
    paragraphs.append(current)
    return paragraphs


def _kind(paragraph: List[List[CropResult]], median_h: float, isolated_before: bool, isolated_after: bool) -> str:
    if len(paragraph) != 1:
        return "paragraph"
    line = paragraph[0]
    if _line_height(line) >= 1.3 * median_h:
        return "heading"
    text = " ".join(f.text.strip() for f in line)
    if isolated_before and isolated_after and len(text.split()) <= 8 and not text.rstrip().endswith(_TERMINAL):
        return "heading"
    return "paragraph"


def _make_blocks(frags: Sequence[CropResult], median_h: float, page_rtl: bool,
                 column: Optional[int]) -> List[TextBlock]:
    # Blocks inside a column are separated by paragraph breaks (or the column boundary), so each
    # single-line block counts as isolated on both sides.
    paragraphs = _split_paragraphs(_group_lines(frags, median_h, page_rtl), median_h)
    return [TextBlock(p, _kind(p, median_h, True, True), column) for p in paragraphs]


def _detect_gutters(items: Sequence[CropResult], median_h: float) -> List[Tuple[float, float]]:
    x0 = min(f.bbox.x_min for f in items)
    x1 = max(f.bbox.x_max for f in items)
    page_w = x1 - x0
    narrow = [f for f in items if f.bbox.width <= 0.5 * page_w]
    if page_w <= 0 or len(narrow) < 4:
        return []
    min_gutter = max(median_h, 0.02 * page_w)

    segs: List[List[float]] = []  # [x_min, x_max, count, y_min, y_max]
    for f in sorted(narrow, key=lambda f: f.bbox.x_min):
        b = f.bbox
        if segs and b.x_min <= segs[-1][1]:
            s = segs[-1]
            s[1], s[2] = max(s[1], b.x_max), s[2] + 1
            s[3], s[4] = min(s[3], b.y_min), max(s[4], b.y_max)
        else:
            segs.append([b.x_min, b.x_max, 1, b.y_min, b.y_max])

    def merge(i: int) -> None:  # merge segment i with i+1
        a, b = segs[i], segs[i + 1]
        segs[i:i + 2] = [[a[0], max(a[1], b[1]), a[2] + b[2], min(a[3], b[3]), max(a[4], b[4])]]

    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i in range(len(segs) - 1):
            a, b = segs[i], segs[i + 1]
            overlap = min(a[4], b[4]) - max(a[3], b[3])
            small_gap = b[0] - a[1] < min_gutter
            few = a[2] < 2 or b[2] < 2
            no_overlap = overlap < 0.3 * min(a[4] - a[3], b[4] - b[3])
            if small_gap or few or no_overlap:
                merge(i)
                changed = True
                break
    return [(segs[i][1], segs[i + 1][0]) for i in range(len(segs) - 1)]


def analyze_layout(fragments: Sequence[CropResult], line_tolerance: float = 0.5) -> PageLayout:
    items = [f for f in fragments if f.text.strip()]
    if not items:
        return PageLayout([], 0, "ltr")
    median_h = median(f.bbox.height for f in items) or 1.0
    page_rtl = _is_rtl(items, False)

    gutters = _detect_gutters(items, median_h)

    def crosses(f: CropResult) -> bool:
        return any(f.bbox.x_min < g0 and f.bbox.x_max > g1 for g0, g1 in gutters)

    spanning = [f for f in items if crosses(f)] if gutters else []
    if gutters and len(spanning) * 2 >= len(items):  # not really columns
        gutters, spanning = [], []
    span_ids = {id(f) for f in spanning}
    body = [f for f in items if id(f) not in span_ids]
    n_cols = len(gutters) + 1
    mids = [(g0 + g1) / 2 for g0, g1 in gutters]

    span_lines = _group_lines(spanning, median_h, page_rtl, line_tolerance) if spanning else []
    span_y = [sum(f.bbox.center_y for f in line) / len(line) for line in span_lines]

    zones: List[List[CropResult]] = [[] for _ in range(len(span_lines) + 1)]
    for f in body:
        zones[sum(1 for y in span_y if y < f.bbox.center_y)].append(f)

    blocks: List[TextBlock] = []
    pending: List[List[CropResult]] = []

    def flush_spanning() -> None:
        nonlocal pending
        if pending:
            for para in _split_paragraphs(pending, median_h):
                blocks.append(TextBlock(para, _kind(para, median_h, True, True), None))
            pending = []

    for z, zone in enumerate(zones):
        if zone:
            flush_spanning()
            by_col: Dict[int, List[CropResult]] = {}
            for f in zone:
                by_col.setdefault(sum(1 for m in mids if m < f.bbox.center_x), []).append(f)
            order = sorted(by_col, reverse=page_rtl)
            for col in order:
                blocks.extend(_make_blocks(by_col[col], median_h, page_rtl, col if n_cols > 1 else None))
        if z < len(span_lines):
            pending.append(span_lines[z])
    flush_spanning()

    order_no = 0
    for bi, block in enumerate(blocks):
        for line in block.lines:
            for f in line:
                f.reading_order, f.column_index, f.block_index = order_no, block.column, bi
                order_no += 1
    return PageLayout(blocks, n_cols, "rtl" if page_rtl else "ltr", gutters)


def layout_to_text(layout: PageLayout) -> str:
    """Lines separated by newlines, blocks (paragraphs/headings) by blank lines."""
    return "\n\n".join(b.text for b in layout.blocks)


# --- backward-compatible helpers -------------------------------------------------------------
def order_lines(fragments: Sequence[CropResult], line_tolerance: float = 0.5) -> List[List[CropResult]]:
    return analyze_layout(fragments, line_tolerance).lines


def lines_to_text(lines: Sequence[Sequence[CropResult]]) -> str:
    return "\n".join(" ".join(f.text.strip() for f in line) for line in lines)
