"""Framework-independent API logic. Routes only translate HTTP <-> these methods, so there is no business logic
(and no duplication between endpoints) in the FastAPI layer. Every entry point validates its input, builds a
ProcessRequest and calls the SAME MasterOrchestrator.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, Mapping, Optional, Union

from app.adapters.external_text import parse_sign_language_payload
from app.core.config import Settings
from app.core.errors import InvalidAudioError, InvalidImageError, InvalidInputError, UnsupportedLanguageError
from app.core.storage import (create_request, existing_request_path, read_json_if_exists, write_json_atomic)
from app.graph.messages import describe
from app.graph.orchestrator import MasterOrchestrator
from app.graph.result import failed_result
from app.graph.state import OUTPUT_MODES, ProcessRequest

API_PREFIX = "/api/v1"
_AUDIO_NAME = re.compile(r"^[A-Za-z0-9._-]{1,120}\.mp3$")
_AUDIO_CONTENT_TYPES = {"application/octet-stream", "application/ogg", "video/webm", "video/mp4"}


def _audio_content_type_ok(content_type: Optional[str]) -> bool:
    if not content_type:
        return True  # the extension and magic-byte checks still apply
    base = content_type.split(";")[0].strip().lower()
    return base.startswith("audio/") or base in _AUDIO_CONTENT_TYPES

STATUS_BY_ERROR = {
    "invalid_input_type": 422, "invalid_output_mode": 422, "invalid_input": 422, "empty_text": 422,
    "text_too_long": 422, "invalid_image": 422, "unsupported_language": 422, "no_text_found": 422,
    "file_too_large": 413, "unsupported_image_type": 415, "request_not_found": 404,
    "invalid_audio": 422, "unsupported_audio_type": 415, "audio_too_long": 422, "no_speech_detected": 422,
    "stt_unavailable": 503,
    "ocr_unavailable": 503, "classifier_missing": 503, "classifier_incompatible": 503,
    "configuration_error": 503, "langgraph_missing": 503,
}


@dataclass
class ApiOutcome:
    body: Dict[str, Any]
    status_code: int


class ProcessingService:
    def __init__(self, orchestrator: MasterOrchestrator, settings: Settings) -> None:
        self.orchestrator = orchestrator
        self.settings = settings

    # ---- entry points -------------------------------------------------------------------------
    def process_image(self, data: Union[bytes, BinaryIO], filename: str, output_mode: str = "all") -> ApiOutcome:
        if output_mode not in OUTPUT_MODES:
            return self._outcome(failed_result(None, "image", output_mode, "invalid_output_mode", "validate_input"))
        from app.core.storage import save_upload
        rid = create_request(self.settings)
        try:
            path = save_upload(self.settings, rid, filename or "", data)
        except InvalidImageError as exc:
            result = failed_result(rid, "image", output_mode, exc.code, "validate_input")
            self._persist(rid, result)
            return self._outcome(result)
        return self._run(ProcessRequest(input_type="image", output_mode=output_mode, image_path=path, request_id=rid))

    def process_audio(self, data: Union[bytes, BinaryIO], filename: str, output_mode: str = "all",
                      language: Optional[str] = None, content_type: Optional[str] = None) -> ApiOutcome:
        """Audio upload -> the SAME orchestrator (the audio branch transcribes, then the shared text pipeline runs)."""
        if output_mode not in OUTPUT_MODES:
            return self._outcome(failed_result(None, "audio", output_mode, "invalid_output_mode", "validate_input"))
        if not _audio_content_type_ok(content_type):
            return self._outcome(failed_result(None, "audio", output_mode, "unsupported_audio_type", "validate_input"))
        from app.core.storage import save_audio_upload
        rid = create_request(self.settings)
        try:
            path = save_audio_upload(self.settings, rid, filename or "", data)
        except InvalidAudioError as exc:
            result = failed_result(rid, "audio", output_mode, exc.code, "validate_input")
            self._persist(rid, result)
            return self._outcome(result)
        return self._run(ProcessRequest(input_type="audio", output_mode=output_mode, audio_path=path,
                                        stt_language=language or None, request_id=rid))

    def process_text(self, text: Any, output_mode: str = "all") -> ApiOutcome:
        return self._run(ProcessRequest(input_type="text", output_mode=output_mode, text=text))

    def process_sign_language(self, text: Any, language: Optional[str] = None, source: Optional[str] = None,
                              metadata: Optional[Mapping[str, Any]] = None, output_mode: str = "all") -> ApiOutcome:
        try:
            parsed = parse_sign_language_payload(text, language, source, metadata)
        except UnsupportedLanguageError:
            return self._outcome(failed_result(None, "sign_language", output_mode, "unsupported_language",
                                               "validate_input"))
        except InvalidInputError:
            return self._outcome(failed_result(None, "sign_language", output_mode, "invalid_input", "validate_input"))
        return self._run(ProcessRequest(input_type="sign_language", output_mode=output_mode, text=parsed.text,
                                        language_hint=parsed.language, metadata=parsed.metadata,
                                        pre_warnings=parsed.warnings))

    def get_request(self, request_id: str) -> ApiOutcome:
        base = existing_request_path(self.settings, request_id)
        if base is None:
            body = failed_result(None, None, None, "request_not_found", "lookup")
            return ApiOutcome(self._public(body), 404)
        stored = read_json_if_exists(self.settings, request_id, "result.json")
        if stored is None:
            return ApiOutcome({"request_id": request_id, "status": "processing"}, 200)
        # the resource exists, so 200 -- the stored `status` field says completed / partial / failed
        return ApiOutcome(self._public(stored), 200)

    def resolve_audio_file(self, request_id: str, language: str, filename: str) -> Optional[Path]:
        """Safe lookup of a generated audio file; returns None for anything that is not exactly that."""
        if language not in ("en", "ar") or not _AUDIO_NAME.match(filename or ""):
            return None
        base = existing_request_path(self.settings, request_id)
        if base is None:
            return None
        candidate = base / "audio" / language / filename
        if candidate.is_symlink() or not candidate.is_file():
            return None
        resolved = candidate.resolve()
        return resolved if (base / "audio" / language).resolve() in resolved.parents else None

    # ---- internals ------------------------------------------------------------------------------
    def _run(self, request: ProcessRequest) -> ApiOutcome:
        return self._outcome(self.orchestrator.run(request))

    def _persist(self, request_id: str, result: Dict[str, Any]) -> None:
        try:
            write_json_atomic(self.settings, request_id, "result.json", result)
        except OSError:
            pass

    def _outcome(self, result: Dict[str, Any]) -> ApiOutcome:
        public = self._public(result)
        if result.get("status") == "failed":
            first = (result.get("errors") or [{}])[0].get("code", "internal_error")
            return ApiOutcome(public, STATUS_BY_ERROR.get(first, 500))
        return ApiOutcome(public, 200)

    def _public(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Domain result (paths relative to the request folder) -> API response (URLs only)."""
        out = copy.deepcopy(result)
        rid = out.get("request_id")
        res = out.get("results") or {}
        audio = res.get("audio") or {}
        for slot in ("original", "translated"):
            audio[slot] = self._url(rid, audio.get(slot))
        for details in (res.get("audio_details") or {}).values():
            details["parts"] = [self._url(rid, p) for p in details.get("parts", [])]
        for item in out.get("errors", []):
            item.setdefault("message", describe(item.get("code", "internal_error")))
        return out

    @staticmethod
    def _url(request_id: Optional[str], rel: Optional[str]) -> Optional[str]:
        if not rel or not request_id:
            return None
        parts = rel.split("/")
        if len(parts) != 3 or parts[0] != "audio":
            return None
        return f"{API_PREFIX}/files/{request_id}/audio/{parts[1]}/{parts[2]}"
