from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from app.core.config import Settings
from app.core.storage import write_json_atomic, write_text_atomic
from app.services.stt.base import SpeechToTextProvider, TranscriptionResult
from app.services.stt.validation import validate_audio_file

logger = logging.getLogger(__name__)


def transcribe_audio(audio_path, request_id: str, *, provider: SpeechToTextProvider, settings: Settings,
                     language: Optional[str] = None, persist: bool = True) -> TranscriptionResult:
    """Validate the stored upload, transcribe it, and save the result under the request folder
    (stt/transcription.json and text/transcript.txt). Raises the project's AppError subclasses."""
    validate_audio_file(audio_path, settings)
    result = provider.transcribe(Path(audio_path), language)
    if persist:
        try:
            write_json_atomic(settings, request_id, "stt/transcription.json", {**result.to_public_dict(), "text": result.text,
                                                                               "warnings": result.warnings})
            write_text_atomic(settings, request_id, "text/transcript.txt", result.text)
        except OSError:
            result.warnings.append("persistence_failed")
    return result
