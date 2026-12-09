"""Adapter for text produced by an EXTERNAL sign-language recognition system (not part of this repository).

Proposed integration contract (not an existing API):
    {"source": "sign_language", "text": "Hello, how are you?", "language": "en", "metadata": {...}}
This module only validates and sanitizes the payload; it contains no recognition logic and never calls OCR.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from app.core.errors import InvalidInputError, UnsupportedLanguageError
from app.core.languages import normalize_language

MAX_METADATA_ITEMS = 20
MAX_METADATA_STRING = 200
_SENSITIVE_KEY = re.compile(r"(key|token|secret|passw|auth|credential|cookie|bearer)", re.I)
_SAFE_KEY = re.compile(r"^[A-Za-z0-9_.-]{1,50}$")


@dataclass
class SignLanguageInput:
    text: str
    language: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def sanitize_metadata(metadata: Optional[Mapping[str, Any]]) -> Tuple[Dict[str, Any], bool]:
    """Keep only small scalar values under safe, non-sensitive-looking keys. Returns (clean, dropped_any)."""
    clean: Dict[str, Any] = {}
    dropped = False
    for key, value in (metadata or {}).items():
        ok = (isinstance(key, str) and _SAFE_KEY.match(key) and not _SENSITIVE_KEY.search(key)
              and isinstance(value, (str, int, float, bool)) and len(clean) < MAX_METADATA_ITEMS)
        if ok and isinstance(value, str):
            value = value[:MAX_METADATA_STRING]
        if ok:
            clean[key] = value
        else:
            dropped = True
    return clean, dropped


def parse_sign_language_payload(text: Any, language: Optional[str] = None, source: Optional[str] = None,
                                metadata: Optional[Mapping[str, Any]] = None) -> SignLanguageInput:
    if source not in (None, "sign_language"):
        raise InvalidInputError("unexpected source")
    if not isinstance(text, str):
        raise InvalidInputError("text must be a string")
    lang = None
    if language:
        lang = normalize_language(language)
        if lang is None:
            raise UnsupportedLanguageError(str(language))
    clean, dropped = sanitize_metadata(metadata)
    return SignLanguageInput(text=text, language=lang, metadata=clean,
                             warnings=["metadata_keys_dropped"] if dropped else [])
