"""TEST-ONLY composition of the Phase-2 services (NOT the Phase-3 LangGraph orchestrator).

It chains: OCR -> reconstruction(+validation) -> language detection -> translation -> speech, following the
ALL output policy, so integration tests can check how the services interact. Phase 3 will replace this with a
real graph; nothing under app/ depends on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.errors import AppError
from app.core.storage import create_request, save_upload
from app.services.ocr.service import process_image
from app.services.speech.service import generate_speech
from app.services.text.language import detect_language
from app.services.text.reconstruction import reconstruct_text
from app.services.text.store import save_reconstruction
from app.services.translation.service import translate_text


@dataclass
class WorkflowResult:
    request_id: str
    input_type: str
    raw_text: str = ""
    text: str = ""
    detection: Any = None
    reconstruction: Any = None
    ocr_run: Any = None
    translation: Optional[str] = None
    segment_translations: List[Dict] = field(default_factory=list)
    audio: Dict[str, Any] = field(default_factory=lambda: {"original": None, "arabic": None})
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def _speak(result: WorkflowResult, slot: str, text: str, lang: str, settings, provider) -> None:
    try:
        result.audio[slot] = generate_speech(text, lang, result.request_id, provider=provider, settings=settings)
    except AppError as exc:
        result.errors.append(exc.code)


def _downstream(result: WorkflowResult, text: str, settings, translate_llm, provider) -> WorkflowResult:
    result.text = text
    if not text.strip():
        result.warnings.append("no_text")
        return result
    result.detection = det = detect_language(text)
    if det.language == "unknown":
        result.warnings.append("language_unreliable")
        return result
    if det.language == "ar":
        _speak(result, "arabic", text, "ar", settings, provider)
    elif det.language == "en":
        tr = translate_text(text, "en", "ar", client=translate_llm, settings=settings)
        if tr.status == "ok":
            result.translation = tr.text
            _speak(result, "arabic", tr.text, "ar", settings, provider)
        else:
            result.errors.append(tr.error_code or "translation_failed")
        _speak(result, "original", text, "en", settings, provider)
    else:  # mixed: translate only English segments, keep Arabic segments untouched
        pieces = []
        for seg in det.segments:
            if seg.language == "en" and any(c.isalpha() for c in seg.text):
                tr = translate_text(seg.text.strip(), "en", "ar", client=translate_llm, settings=settings)
                if tr.status == "ok":
                    tail = seg.text[len(seg.text.rstrip()):]
                    pieces.append(tr.text + tail)
                    result.segment_translations.append({"source": seg.text, "translated": tr.text,
                                                        "start": seg.start, "end": seg.end})
                    continue
                result.errors.append(tr.error_code or "translation_failed")
            pieces.append(seg.text)
        result.translation = "".join(pieces)
        _speak(result, "arabic", result.translation, "ar", settings, provider)
        result.warnings.append("mixed_original_audio_not_generated")
    return result


def run_text_workflow(text: str, *, settings, translate_llm, provider, input_type: str = "text") -> WorkflowResult:
    result = WorkflowResult(create_request(settings), input_type, raw_text=text)
    return _downstream(result, text, settings, translate_llm, provider)


def run_image_workflow(image_bytes: bytes, *, settings, pipeline, format_llm, translate_llm, provider) -> WorkflowResult:
    rid = create_request(settings)
    result = WorkflowResult(rid, "image")
    upload = save_upload(settings, rid, "scan.png", image_bytes)
    result.ocr_run = process_image(upload, rid, pipeline=pipeline, settings=settings)
    result.warnings += result.ocr_run.warnings  # OCR warnings must reach the final result
    result.reconstruction = rec = reconstruct_text(result.ocr_run.crops, format_llm, settings)
    save_reconstruction(settings, rid, rec)
    result.raw_text = rec.raw_text
    result.warnings += rec.warnings
    return _downstream(result, rec.text, settings, translate_llm, provider)
