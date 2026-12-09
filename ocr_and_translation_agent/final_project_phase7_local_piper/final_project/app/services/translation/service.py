"""Reusable translation service: translate_text(text, source_language, target_language).

Extensible: add a (source, target) entry to _PROMPTS to support a new direction.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional

from app.core.config import Settings
from app.core.errors import AppError, UnsupportedLanguageError
from app.core.languages import normalize_language
from app.services.llm import LLMClient
from app.services.text.text_utils import split_text
from app.services.text.validation import tokenize

logger = logging.getLogger(__name__)

_COMMON = ("Keep personal names, brand names, numbers, dates, email addresses, URLs and technical terms "
           "unchanged. Do not include the original text, transliteration, explanations, notes or quotation "
           "marks. Return ONLY the translation.")
_PROMPTS = {
    ("en", "ar"): "You are a professional translator. Translate the user's English text into clear, "
                  "natural Modern Standard Arabic. " + _COMMON,
}
SUPPORTED_PAIRS = tuple(_PROMPTS)


@dataclass
class TranslationResult:
    status: str  # "ok" | "skipped_same_language" | "skipped_empty" | "failed"
    text: str
    source_language: str
    target_language: str
    model: Optional[str] = None
    attempts: int = 0
    error_code: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def translate_text(text: str, source_language: str, target_language: str, *, client: LLMClient,
                   settings: Settings, sleep: Callable[[float], None] = time.sleep) -> TranslationResult:
    src, tgt = normalize_language(source_language), normalize_language(target_language)
    if src is None or tgt is None:
        raise UnsupportedLanguageError(f"{source_language}->{target_language}")
    if src == tgt:
        return TranslationResult("skipped_same_language", text or "", src, tgt)
    if (src, tgt) not in _PROMPTS:
        raise UnsupportedLanguageError(f"{src}->{tgt}")
    if not text or not text.strip():
        return TranslationResult("skipped_empty", "", src, tgt)

    translated, attempts = [], 0
    for chunk in split_text(text, settings.translate_max_chunk_chars):
        out, last_error = "", "translation_unavailable"
        for attempt in range(settings.max_retries):
            attempts += 1
            try:
                resp = client.complete(system=_PROMPTS[(src, tgt)], user=chunk,
                                       model=settings.translation_model,
                                       max_tokens=max(512, min(8000, len(chunk) * 3)))
                if resp.finish_reason == "length":
                    last_error = "translation_truncated"
                elif not resp.text.strip():
                    last_error = "empty_translation"
                else:
                    out = resp.text.strip()
                    break
            except AppError as exc:
                last_error = "translation_unavailable"
                logger.warning("translation attempt %d failed: %s", attempt + 1, exc.code)
            if attempt < settings.max_retries - 1:
                sleep(settings.retry_backoff_s * (2 ** attempt))
        if not out:
            return TranslationResult("failed", "", src, tgt, settings.translation_model, attempts, last_error)
        translated.append(out)

    result_text = "\n\n".join(translated)
    warnings = []
    if tgt == "ar" and not re.search(r"[\u0600-\u06FF]", result_text):
        warnings.append("translation_has_no_arabic_script")
    src_numbers = {t for t in tokenize(text) if any(c.isdigit() for c in t)}
    if src_numbers - set(tokenize(result_text)):
        warnings.append("some_numbers_not_preserved")
    return TranslationResult("ok", result_text, src, tgt, settings.translation_model, attempts, None, warnings)
