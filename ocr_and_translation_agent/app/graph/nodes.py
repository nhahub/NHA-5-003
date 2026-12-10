"""Graph nodes and routing functions. Each node is small, returns a PARTIAL state update, and delegates all
business logic to the existing services (no OCR / translation / TTS logic lives here).

Error policy: expected service failures become entries in state["errors"] (non-fatal -> status "partial");
errors that make further processing pointless set fatal=True (-> status "failed"). Domain exceptions never
escape a node; unexpected exceptions are caught by the instrumentation wrapper and reported as internal_error.
Retries: the services already retry their own transient failures (LLM, TTS). The graph adds a retry only around
the OCR node for transient infrastructure errors (e.g. a model download timing out).
"""
from __future__ import annotations

import logging
import re
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.core.errors import AppError, ConfigurationError, InvalidImageError
from app.core.languages import normalize_language
from app.core.storage import request_dir, write_json_atomic
from app.graph.deps import OrchestratorDeps
from app.graph.planner import TaskPlan, plan_tasks
from app.graph.result import build_result
from app.graph.state import INPUT_TYPES, OUTPUT_MODES, GraphState
from app.services.ocr.cropping import validate_image
from app.services.ocr.service import process_image
from app.services.speech.service import generate_speech
from app.services.stt.service import transcribe_audio as run_transcription
from app.services.stt.validation import validate_audio_file
from app.services.text.language import detect_language
from app.services.text.layout import analyze_layout, layout_to_text
from app.services.text.reconstruction import reconstruct_text
from app.services.text.store import save_reconstruction
from app.services.text.validation import validate_preservation
from app.services.translation.service import translate_text

logger = logging.getLogger(__name__)

TRANSIENT_ERRORS: Tuple[type, ...] = (TimeoutError, ConnectionError)
NODE_ORDER = ["validate_input", "run_ocr", "reconstruct", "validate_text", "transcribe_audio", "detect_language",
              "plan_tasks", "translate", "speak", "assemble_output"]
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HINT_SCRIPT = {"en": "latin", "ar": "arabic"}


def retry_transient(fn: Callable[[], Any], *, attempts: int, retry_on: Tuple[type, ...] = TRANSIENT_ERRORS,
                    sleep: Callable[[float], None] = time.sleep, backoff: float = 0.5) -> Any:
    """Retry `fn` only for transient exception types; anything else (validation, invalid input) propagates."""
    for attempt in range(max(1, attempts)):
        try:
            return fn()
        except retry_on as exc:
            if attempt >= attempts - 1:
                raise
            logger.warning("transient failure (%s); retrying", type(exc).__name__)
            sleep(backoff * (2 ** attempt))


def normalize_input_text(text: str) -> Tuple[str, bool]:
    """Strip control characters and surrounding whitespace; the original is kept untouched elsewhere."""
    cleaned = _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    return cleaned.strip(), cleaned != text.replace("\r\n", "\n").replace("\r", "\n")


def _error(code: str, stage: str) -> Dict[str, str]:
    return {"code": code, "stage": stage}


def _fatal(code: str, stage: str) -> Dict[str, Any]:
    return {"errors": [_error(code, stage)], "fatal": True}


def _has_letters(text: str) -> bool:
    return any(unicodedata.category(c).startswith("L") for c in text)


class GraphNodes:
    def __init__(self, deps: OrchestratorDeps) -> None:
        self.deps = deps
        self.settings = deps.settings

    # ---- registry with timing / safety wrapper ------------------------------------------------
    def registry(self) -> Dict[str, Callable[[GraphState], Dict[str, Any]]]:
        return {name: self._instrument(name, getattr(self, name)) for name in NODE_ORDER}

    def _instrument(self, name: str, fn: Callable[[GraphState], Dict[str, Any]]):
        def wrapped(state: GraphState) -> Dict[str, Any]:
            started = time.perf_counter()
            try:
                update = dict(fn(state) or {})
            except Exception as exc:  # last line of defence: never lose the request
                logger.exception("unexpected error in node %s (%s)", name, type(exc).__name__)
                update = _fatal("internal_error", name)
            status = "error" if update.get("errors") else "ok"
            step = {"name": name, "status": status, "duration_ms": int((time.perf_counter() - started) * 1000)}
            update["steps"] = list(update.get("steps", [])) + [step]
            return update
        wrapped.__name__ = name
        return wrapped

    # ---- nodes ----------------------------------------------------------------------------------
    def validate_input(self, state: GraphState) -> Dict[str, Any]:
        s = self.settings
        itype = state.get("input_type")
        if itype not in INPUT_TYPES:
            return _fatal("invalid_input_type", "validate_input")
        mode = state.get("output_mode") or "all"
        if mode not in OUTPUT_MODES:
            return _fatal("invalid_output_mode", "validate_input")
        request_dir(s, state["request_id"])  # request-level isolation: folder exists, id validated
        update: Dict[str, Any] = {"output_mode": mode}
        if itype == "image":
            path = state.get("image_path")
            if not path:
                return _fatal("invalid_image", "validate_input")
            try:
                validate_image(path, s)
            except InvalidImageError as exc:
                return _fatal(exc.code, "validate_input")
            return update
        if itype == "audio":
            path = state.get("audio_path")
            if not path:
                return _fatal("invalid_audio", "validate_input")
            try:
                validate_audio_file(path, s)
            except AppError as exc:
                return _fatal(exc.code, "validate_input")
            hint = state.get("stt_language")
            if hint:
                normalized = normalize_language(hint)
                if normalized is None:
                    return _fatal("unsupported_language", "validate_input")
                update["stt_language"] = normalized
            return update
        raw = state.get("original_input")
        if not isinstance(raw, str):
            return _fatal("invalid_input", "validate_input")
        clean, changed = normalize_input_text(raw)
        if not clean:
            return _fatal("empty_text", "validate_input")
        if len(clean) > s.max_text_chars:
            return _fatal("text_too_long", "validate_input")
        hint = state.get("language_hint")
        if hint:
            normalized = normalize_language(hint)
            if normalized is None:
                return _fatal("unsupported_language", "validate_input")
            update["language_hint"] = normalized
        update.update({"normalized_text": clean, "validated_text": clean})
        if changed:
            update["warnings"] = ["input_normalized"]
        return update

    def run_ocr(self, state: GraphState) -> Dict[str, Any]:
        try:
            pipeline = self.deps.get_pipeline()
            run = retry_transient(lambda: process_image(state["image_path"], state["request_id"],
                                                        pipeline=pipeline, settings=self.settings),
                                  attempts=self.settings.max_retries, sleep=self.deps.sleep)
        except ImportError:
            return _fatal("ocr_unavailable", "run_ocr")
        except AppError as exc:
            return _fatal(exc.code, "run_ocr")
        except Exception as exc:
            logger.error("OCR failed (%s)", type(exc).__name__)
            return _fatal("ocr_failed", "run_ocr")
        crops = run.crops
        raw = []
        for crop in crops:
            d = crop.to_dict()
            d.pop("image_path", None)  # internal path: never part of results
            raw.append(d)
        update: Dict[str, Any] = {
            "ocr_crops": crops, "raw_ocr_results": raw, "warnings": list(run.warnings),
            "ocr_summary": {"image_size": {"width": run.image_size[0], "height": run.image_size[1]},
                            "crop_count": len(crops), "review_count": sum(c.needs_review for c in crops)},
        }
        if not any(c.text.strip() for c in crops):
            update.update(_fatal("no_text_found", "run_ocr"))
        return update

    def reconstruct(self, state: GraphState) -> Dict[str, Any]:
        crops = state["ocr_crops"]
        warnings: List[str] = []
        try:
            client: Optional[Any] = self.deps.get_llm()
        except ConfigurationError:
            client = None
            warnings.append("llm_unavailable")
        try:
            result = reconstruct_text(crops, client, self.settings)
        except Exception as exc:  # reconstruction must never take the request down
            logger.error("reconstruction failed (%s)", type(exc).__name__)
            raw = layout_to_text(analyze_layout(crops))
            return {"raw_ocr_text": raw, "reconstructed_text": raw, "validated_text": raw,
                    "reconstruction": {"method": "fallback", "used_fallback": True},
                    "warnings": warnings + ["reconstruction_failed_used_raw_ocr"]}
        try:
            save_reconstruction(self.settings, state["request_id"], result)
        except OSError:
            warnings.append("persistence_failed")
        return {
            "raw_ocr_text": result.raw_text, "reconstructed_text": result.text,
            "validation": result.validation.to_dict(),
            "reconstruction": {"method": result.method, "used_fallback": result.used_fallback,
                               "review_crop_ids": result.review_crop_ids, "layout": result.layout},
            "warnings": warnings + list(result.warnings),
        }

    def validate_text(self, state: GraphState) -> Dict[str, Any]:
        """Independent re-check: only text that provably preserves the raw OCR content moves downstream."""
        raw, candidate = state.get("raw_ocr_text", ""), state.get("reconstructed_text", "")
        report = validate_preservation(raw, candidate, self.settings.order_similarity_threshold)
        if report.passed:
            return {"validated_text": candidate, "validation": report.to_dict()}
        return {"validated_text": raw, "validation": report.to_dict(),
                "warnings": ["validation_failed_used_raw_ocr"]}

    def transcribe_audio(self, state: GraphState) -> Dict[str, Any]:
        """Speech -> text. From here on the transcript is ordinary text: it re-enters the shared pipeline at
        detect_language (same language detection, planning, translation, speech and result assembly)."""
        try:
            provider = self.deps.get_stt()
            result = run_transcription(state["audio_path"], state["request_id"], provider=provider,
                                       settings=self.settings, language=state.get("stt_language"))
        except ImportError:
            return _fatal("stt_unavailable", "transcribe_audio")
        except AppError as exc:
            return _fatal(exc.code, "transcribe_audio")
        except Exception as exc:
            logger.error("transcription failed (%s)", type(exc).__name__)
            return _fatal("transcription_failed", "transcribe_audio")
        text, changed = normalize_input_text(result.text)
        if not text:
            return _fatal("no_speech_detected", "transcribe_audio")
        update: Dict[str, Any] = {"transcription": result.to_public_dict(), "validated_text": text,
                                  "normalized_text": text, "warnings": list(result.warnings)}
        if changed:
            update["warnings"].append("input_normalized")
        return update

    def detect_language(self, state: GraphState) -> Dict[str, Any]:
        text = state.get("validated_text", "")
        det = detect_language(text)
        language, confidence, reliable = det.language, det.confidence, det.reliable
        warnings: List[str] = []
        hint = state.get("language_hint")
        if hint:
            if language == "unknown" and det.dominant_script == _HINT_SCRIPT.get(hint):
                language, confidence, reliable = hint, 0.5, False
                warnings.append("language_from_supplied_hint")
            elif language in ("en", "ar") and language != hint:
                warnings.append("language_hint_mismatch")
        if language == "unknown":
            warnings.append("language_unknown")
        elif not reliable:
            warnings.append("language_low_confidence")
        return {"language": language, "language_confidence": confidence, "language_reliable": reliable,
                "language_reasons": list(det.reasons), "warnings": warnings,
                "text_segments": [{"text": s.text, "language": s.language, "confidence": s.confidence,
                                   "start": s.start, "end": s.end} for s in det.segments]}

    def plan_tasks(self, state: GraphState) -> Dict[str, Any]:
        plan = plan_tasks(state["language"], state["output_mode"])
        return {"plan": plan.to_dict(), "warnings": list(plan.warnings)}

    def translate(self, state: GraphState) -> Dict[str, Any]:
        plan = TaskPlan(**state["plan"])
        try:
            client = self.deps.get_llm()
        except ConfigurationError:
            return {"errors": [_error("translation_not_configured", "translate")], "translation_complete": False}
        text, warnings, errors = state["validated_text"], [], []

        def call(chunk: str):
            return translate_text(chunk, "en", "ar", client=client, settings=self.settings,
                                  sleep=self.deps.sleep)

        if plan.translate == "full":
            res = call(text)
            warnings += res.warnings
            if res.status != "ok":
                errors.append(_error(res.error_code or "translation_unavailable", "translate"))
                return {"errors": errors, "warnings": warnings, "translation_complete": False}
            update = {"translation": res.text, "translation_complete": True, "warnings": warnings}
        else:  # mixed: translate English segments only; Arabic and neutral segments are copied untouched
            pieces, seg_results, failed = [], [], 0
            for index, seg in enumerate(state["text_segments"]):
                if seg["language"] == "en" and _has_letters(seg["text"]):
                    res = call(seg["text"].strip())
                    warnings += res.warnings
                    if res.status == "ok":
                        tail = seg["text"][len(seg["text"].rstrip()):]
                        pieces.append(res.text + tail)
                        seg_results.append({"index": index, "source": seg["text"].strip(), "translated": res.text,
                                            "start": seg["start"], "end": seg["end"]})
                        continue
                    failed += 1
                    errors.append(_error(res.error_code or "translation_unavailable", "translate"))
                pieces.append(seg["text"])
            if failed:
                warnings.append("translation_incomplete")
            update = {"translation": "".join(pieces), "segment_translations": seg_results,
                      "translation_complete": failed == 0, "warnings": warnings}
            if errors:
                update["errors"] = errors[:1]  # one entry per stage; details stay in the warning/log
        try:
            write_json_atomic(self.settings, state["request_id"], "text/translation.json",
                              {"translation": update["translation"], "segments": update.get("segment_translations", [])})
        except OSError:
            update["warnings"] = update["warnings"] + ["persistence_failed"]
        return update

    def speak(self, state: GraphState) -> Dict[str, Any]:
        plan = TaskPlan(**state["plan"])
        rid = state["request_id"]
        base = request_dir(self.settings, rid)
        paths: Dict[str, str] = {}
        details: Dict[str, Any] = {}
        warnings: List[str] = []
        errors: List[Dict[str, str]] = []

        def run(slot: str, text: str, lang: str) -> None:
            try:
                res = generate_speech(text, lang, rid, provider=self.deps.speech_provider,
                                      settings=self.settings, sleep=self.deps.sleep)
            except AppError as exc:
                errors.append(_error(exc.code, "speak"))
                return
            paths[slot] = res.path.relative_to(base).as_posix()
            details[slot] = {"language": res.language, "duration_s": res.duration_s, "single_file": res.single_file,
                             "parts": [p.relative_to(base).as_posix() for p in res.parts], "chunks": res.chunks}
            warnings.extend(res.warnings)

        if plan.speak_original:
            run("original", state["validated_text"], "en" if state["language"] == "en" else "ar")
        if plan.speak_arabic:
            if state.get("translation_complete") and state.get("translation"):
                run("translated", state["translation"], "ar")
            else:
                warnings.append("arabic_audio_skipped_translation_failed")
        return {"audio_paths": paths, "audio_details": details, "warnings": warnings, "errors": errors}

    def assemble_output(self, state: GraphState) -> Dict[str, Any]:
        result = build_result(state)
        try:
            write_json_atomic(self.settings, state["request_id"], "result.json", result)
        except OSError:
            result["warnings"].append({"code": "persistence_failed", "message": "Result could not be saved."})
        return {"result": result, "processing_status": result["status"]}


# ---- routing (pure functions of the state) ---------------------------------------------------------
def route_after_validate(state: GraphState) -> str:
    if state.get("fatal"):
        return "assemble_output"
    return {"image": "run_ocr", "audio": "transcribe_audio"}.get(state.get("input_type"), "detect_language")


def route_after_ocr(state: GraphState) -> str:
    return "assemble_output" if state.get("fatal") else "reconstruct"


def route_after_transcribe(state: GraphState) -> str:
    return "assemble_output" if state.get("fatal") else "detect_language"


def route_after_plan(state: GraphState) -> str:
    plan = state.get("plan", {})
    if plan.get("translate", "none") != "none":
        return "translate"
    return "speak" if plan.get("speak_original") or plan.get("speak_arabic") else "assemble_output"


def route_after_translate(state: GraphState) -> str:
    plan = state.get("plan", {})
    return "speak" if plan.get("speak_original") or plan.get("speak_arabic") else "assemble_output"
