"""Reusable text-reconstruction service (replaces the file-driven ocr/text_reconstruction.py flow).

Receives OCR results as arguments. Never returns unverified LLM output: normal attempt ->
stricter retry (with concrete feedback) -> safe layout-ordered raw-OCR fallback.
Review flags travel as metadata; nothing like '[REVIEW]' is injected into the text.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from app.core.config import Settings
from app.core.errors import AppError
from app.services.llm import LLMClient
from app.services.ocr.models import CropResult
from app.services.text.layout import analyze_layout, layout_to_text
from app.services.text.validation import ValidationReport, validate_preservation

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a text-layout editor for OCR output. The input is OCR text already in reading order, one visual line per row.
Your only job is to organize it into clean paragraphs and headings.
Rules:
1. Keep the original language(s). Never translate.
2. Do not summarize, paraphrase, correct, add, remove, or guess any word, name, number or date.
3. Keep every word and number exactly as written, in the same order.
4. You may only join lines into paragraphs and separate paragraphs/headings with blank lines.
5. Output plain text only: no markdown symbols, no commentary, no labels."""

STRICT_ADDENDUM = """
STRICT MODE: a previous attempt was rejected because it changed the content.
The output must contain exactly the same words and numbers, in exactly the same order, as the input.
If unsure, copy the input lines unchanged."""


@dataclass
class AttemptRecord:
    kind: str  # "normal" | "strict"
    ok: bool
    reasons: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class ReconstructionResult:
    raw_text: str
    text: str
    method: str  # "llm" | "llm_strict" | "fallback" | "empty"
    validation: ValidationReport
    attempts: List[List[AttemptRecord]]
    review_crop_ids: List[str]
    warnings: List[str]
    layout: dict = field(default_factory=dict)  # columns / direction / block counts

    @property
    def used_fallback(self) -> bool:
        return self.method == "fallback"


def _clean(text: str) -> str:
    text = re.sub(r"^```[a-zA-Z]*\n|\n?```$", "", text.strip())
    return text.strip()


def _feedback(report: ValidationReport) -> str:
    parts = []
    if report.missing_tokens:
        parts.append("missing words: " + ", ".join(list(report.missing_tokens)[:20]))
    if report.added_tokens:
        parts.append("added words: " + ", ".join(list(report.added_tokens)[:20]))
    if report.changed_words:
        parts.append("changed words: " + ", ".join(f"{c['original']} -> {c['output']}"
                                                   for c in report.changed_words[:10]))
    if report.repeat_changes:
        parts.append("repeated words changed: " + ", ".join(list(report.repeat_changes)[:10]))
    if report.numbers_missing or report.numbers_added or report.dates_missing or report.phones_missing:
        parts.append("numbers/dates/phones must be copied exactly")
    if "reordered" in report.reasons:
        parts.append("word order was changed")
    if "llm_commentary" in report.suspicious:
        parts.append("remove any introductory or explanatory text")
    return "Problems found: " + "; ".join(parts) + "." if parts else ""


def _chunk_lines(text: str, max_chars: int) -> List[str]:
    chunks, current = [], ""
    for line in text.split("\n"):
        if current and len(current) + 1 + len(line) > max_chars:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


def _reconstruct_chunk(raw: str, client: Optional[LLMClient], settings: Settings):
    attempts: List[AttemptRecord] = []
    if client is None:
        return raw, "fallback", attempts
    feedback = ""
    for kind in ("normal", "strict"):
        system = SYSTEM_PROMPT + (STRICT_ADDENDUM if kind == "strict" else "")
        user = raw if not feedback else f"{feedback}\n\nOCR TEXT:\n{raw}"
        try:
            resp = client.complete(system=system, user=user, model=settings.format_model,
                                   max_tokens=max(1024, min(8000, len(raw) * 2)))
        except AppError as exc:
            attempts.append(AttemptRecord(kind, False, error=exc.code))
            continue
        if resp.finish_reason == "length":
            attempts.append(AttemptRecord(kind, False, error="truncated"))
            continue
        candidate = _clean(resp.text)
        report = validate_preservation(raw, candidate, settings.order_similarity_threshold)
        attempts.append(AttemptRecord(kind, report.passed, reasons=list(report.reasons)))
        if report.passed:
            return candidate, ("llm" if kind == "normal" else "llm_strict"), attempts
        feedback = _feedback(report)
    return raw, "fallback", attempts


def reconstruct_text(fragments: Sequence[CropResult], client: Optional[LLMClient],
                     settings: Settings) -> ReconstructionResult:
    layout = analyze_layout(fragments)
    raw = layout_to_text(layout)
    review_ids = [f.crop_id for line in layout.lines for f in line if f.needs_review]
    if not raw.strip():
        return ReconstructionResult("", "", "empty", validate_preservation("", ""), [], review_ids,
                                    ["no_text_to_reconstruct"], layout.summary())
    outputs, methods, all_attempts = [], [], []
    for chunk in _chunk_lines(raw, settings.reconstruct_max_chars):
        text, method, attempts = _reconstruct_chunk(chunk, client, settings)
        outputs.append(text)
        methods.append(method)
        all_attempts.append(attempts)
    final = "\n\n".join(outputs) if len(outputs) > 1 else outputs[0]
    method = ("fallback" if "fallback" in methods else "llm_strict" if "llm_strict" in methods else "llm")
    warnings = []
    if "fallback" in methods:
        warnings.append("reconstruction_fell_back_to_raw_ocr")
    if review_ids:
        warnings.append("some_fragments_flagged_for_review")
    validation = validate_preservation(raw, final, settings.order_similarity_threshold)
    if not validation.passed:  # defensive: chunk joins must never break preservation silently
        final, method = raw, "fallback"
        warnings.append("final_validation_failed_used_raw_ocr")
        validation = validate_preservation(raw, final, settings.order_similarity_threshold)
    return ReconstructionResult(raw, final, method, validation, all_attempts, review_ids, warnings,
                                layout.summary())
