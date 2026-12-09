"""Builds the domain result (the contract the API exposes) from the final graph state. Pure functions."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from app.graph.messages import describe
from app.graph.state import GraphState

ALL_STEPS = ["validate_input", "run_ocr", "reconstruct", "validate_text", "transcribe_audio", "detect_language",
             "plan_tasks", "translate", "speak", "assemble_output"]


def _messages(codes: List[str]) -> List[Dict[str, str]]:
    seen, out = set(), []
    for code in codes:
        if code not in seen:
            seen.add(code)
            out.append({"code": code, "message": describe(code)})
    return out


def _public_crop(c: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("crop_id", "reading_order", "column_index", "block_index", "text", "confidence", "model",
            "predicted_script", "classifier_confidence", "needs_review", "review_reasons", "fallback_used",
            "comparison_performed")
    out = {k: c.get(k) for k in keys}
    out["bbox"] = c.get("bbox")
    return out


def compute_status(state: GraphState) -> str:
    if state.get("fatal"):
        return "failed"
    return "partial" if state.get("errors") else "completed"


def build_result(state: GraphState) -> Dict[str, Any]:
    plan = state.get("plan") or {}
    status = compute_status(state)
    executed = [s["name"] for s in state.get("steps", [])]
    errors = [{"code": e["code"], "stage": e.get("stage", ""), "message": describe(e["code"])}
              for e in state.get("errors", [])]
    language: Optional[Dict[str, Any]] = None
    if state.get("language"):
        language = {"code": state["language"], "confidence": state.get("language_confidence"),
                    "reliable": state.get("language_reliable"), "reasons": state.get("language_reasons", [])}
        if state["language"] == "mixed":
            language["segments"] = [{k: s[k] for k in ("text", "language", "confidence")}
                                    for s in state.get("text_segments", [])]
    audio_paths = state.get("audio_paths") or {}
    expose_audio = bool(plan.get("expose_audio"))
    results: Dict[str, Any] = {
        "original_text": state.get("validated_text") or None,
        "raw_ocr_text": state.get("raw_ocr_text") if state.get("input_type") == "image" else None,
        "translated_text": state.get("translation") if plan.get("expose_translation") else None,
        "segment_translations": state.get("segment_translations") if plan.get("expose_translation") else None,
        "audio": {"original": audio_paths.get("original") if expose_audio else None,
                  "translated": audio_paths.get("translated") if expose_audio else None},
        "audio_details": state.get("audio_details") if expose_audio else {},
        "ocr": None,
        "transcription": state.get("transcription"),
    }
    if state.get("raw_ocr_results") is not None:
        results["ocr"] = {**(state.get("ocr_summary") or {}),
                          "crops": [_public_crop(c) for c in state["raw_ocr_results"]]}
    reconstruction = state.get("reconstruction") or {}
    started = state.get("started_at")
    return {
        "request_id": state.get("request_id"),
        "status": status,
        "input_type": state.get("input_type"),
        "output_mode": state.get("output_mode"),
        "language": language,
        "results": results,
        "validation": state.get("validation") or None,
        "warnings": _messages(list(state.get("warnings", []))),
        "errors": errors,
        "metadata": {
            "processing_steps": list(state.get("steps", [])),
            "skipped_steps": [n for n in ALL_STEPS if n not in executed and n != "assemble_output"],
            "duration_ms": int((time.perf_counter() - started) * 1000) if started else None,
            "reconstruction_method": reconstruction.get("method"),
            "reconstruction_layout": reconstruction.get("layout"),
            "plan": plan or None,
            "input_metadata": state.get("input_metadata") or None,
        },
    }


def failed_result(request_id: Optional[str], input_type: Optional[str], output_mode: Optional[str],
                  code: str, stage: str) -> Dict[str, Any]:
    """Result for failures that happen outside the graph (bad upload, unexpected crash)."""
    return {
        "request_id": request_id, "status": "failed", "input_type": input_type, "output_mode": output_mode,
        "language": None,
        "results": {"original_text": None, "raw_ocr_text": None, "translated_text": None,
                    "segment_translations": None, "audio": {"original": None, "translated": None},
                    "audio_details": {}, "ocr": None, "transcription": None},
        "validation": None, "warnings": [],
        "errors": [{"code": code, "stage": stage, "message": describe(code)}],
        "metadata": {"processing_steps": [], "skipped_steps": list(ALL_STEPS), "duration_ms": 0,
                     "reconstruction_method": None, "reconstruction_layout": None, "plan": None,
                     "input_metadata": None},
    }
