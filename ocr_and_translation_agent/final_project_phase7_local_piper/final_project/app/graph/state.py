"""Shared typed state for the Master Orchestrator graph, plus the request object that seeds it.

Design notes
  * Nodes return PARTIAL updates; list fields that several nodes append to use an `operator.add` reducer
    (warnings, errors, steps). Everything else is last-write-wins.
  * The state never contains secrets. Paths inside the state (image_path) are internal; the public result only
    carries paths RELATIVE to the request folder (and the API turns those into URLs).
  * `ocr_crops` holds live CropResult objects (needed by reconstruction) -> the state is in-memory only (no
    checkpointer); JSON-friendly copies are in `raw_ocr_results`.
"""
from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

INPUT_TYPES = ("image", "text", "sign_language", "audio")
OUTPUT_MODES = ("all", "text_only", "translation_only", "audio_only")


class GraphState(TypedDict, total=False):
    # identity / input
    request_id: str
    input_type: str
    output_mode: str
    original_input: str          # raw text exactly as received (text / sign_language)
    image_path: str              # internal absolute path of the stored upload
    audio_path: str              # internal absolute path of the stored audio upload (input_type "audio")
    stt_language: Optional[str]  # optional spoken-language hint for Whisper ("en" / "ar"); None = auto-detect
    language_hint: Optional[str]
    input_metadata: Dict[str, Any]
    normalized_text: str
    # speech-to-text
    transcription: Dict[str, Any]  # public transcription metadata (language, probability, segments, model, ...)
    # OCR
    ocr_crops: List[Any]
    raw_ocr_results: List[Dict[str, Any]]
    ocr_summary: Dict[str, Any]
    raw_ocr_text: str
    # text intelligence
    reconstructed_text: str
    reconstruction: Dict[str, Any]
    validation: Dict[str, Any]
    validated_text: str
    # language / planning
    language: str
    language_confidence: float
    language_reliable: bool
    language_reasons: List[str]
    text_segments: List[Dict[str, Any]]
    plan: Dict[str, Any]
    # outputs
    translation: str
    segment_translations: List[Dict[str, Any]]
    translation_complete: bool
    audio_paths: Dict[str, str]      # {"original": rel, "translated": rel}
    audio_details: Dict[str, Any]
    # bookkeeping (reducers: lists are appended to, not replaced)
    warnings: Annotated[List[str], operator.add]
    errors: Annotated[List[Dict[str, str]], operator.add]
    steps: Annotated[List[Dict[str, Any]], operator.add]
    fatal: bool
    processing_status: str
    started_at: float
    result: Dict[str, Any]


@dataclass
class ProcessRequest:
    """What every entry point (API, CLI, tests) hands to the orchestrator."""

    input_type: str
    output_mode: str = "all"
    text: Optional[str] = None
    image_path: Optional[Path] = None
    audio_path: Optional[Path] = None
    stt_language: Optional[str] = None
    language_hint: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_id: Optional[str] = None
    pre_warnings: List[str] = field(default_factory=list)


def initial_state(request: ProcessRequest, request_id: str) -> GraphState:
    state: GraphState = {
        "request_id": request_id,
        "input_type": request.input_type,
        "output_mode": request.output_mode,
        "input_metadata": dict(request.metadata or {}),
        "warnings": list(request.pre_warnings),
        "errors": [],
        "steps": [],
        "fatal": False,
        "started_at": time.perf_counter(),
    }
    if request.text is not None:
        state["original_input"] = request.text
    if request.image_path is not None:
        state["image_path"] = str(request.image_path)
    if request.audio_path is not None:
        state["audio_path"] = str(request.audio_path)
    if request.stt_language:
        state["stt_language"] = request.stt_language
    if request.language_hint:
        state["language_hint"] = request.language_hint
    return state
