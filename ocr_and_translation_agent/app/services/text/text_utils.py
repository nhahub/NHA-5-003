from __future__ import annotations

import re
from typing import List

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\u061F\u06D4])\s+|\n+")


def split_text(text: str, max_chars: int) -> List[str]:
    """Split on sentence/line boundaries into chunks <= max_chars (hard-splits oversize units)."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    current = ""
    for unit in (u.strip() for u in _SENTENCE_SPLIT.split(text) if u and u.strip()):
        while len(unit) > max_chars:  # oversize unit: split on whitespace, else hard cut
            cut = unit.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(unit[:cut].strip())
            unit = unit[cut:].strip()
        if not unit:
            continue
        if current and len(current) + 1 + len(unit) > max_chars:
            chunks.append(current)
            current = unit
        else:
            current = f"{current} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks
