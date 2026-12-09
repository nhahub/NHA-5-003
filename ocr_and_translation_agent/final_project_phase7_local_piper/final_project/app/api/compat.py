"""Framework-independent logic behind the legacy translation API (translation/main.py).

Keeps the old endpoint behaviour while reusing the shared services (one Groq configuration, one translation
prompt, one TTS implementation). Plain functions: callable from tests, scripts or future LangGraph nodes
without any HTTP request.

Behaviour notes (documented migration):
  * error `detail` strings are now generic (the old API echoed raw exception text);
  * a missing GROQ_API_KEY no longer crashes the whole app at import: translation answers 503, TTS still works;
  * the legacy 2000-character limit is kept by the route's request model; speech is generated as ONE chunk so
    the endpoint can always return a single MP3 without FFmpeg.
"""
from __future__ import annotations

import logging
from dataclasses import replace

from app.core.config import Settings
from app.core.errors import ConfigurationError, ExternalServiceError, InvalidInputError
from app.core.storage import create_request, delete_request
from app.services.llm import make_llm_client
from app.services.speech.factory import make_speech_provider
from app.services.speech.service import generate_speech
from app.services.translation.service import translate_text

logger = logging.getLogger(__name__)

LEGACY_MAX_TEXT_CHARS = 2000


class CompatError(Exception):
    """An HTTP-style error (status code + safe message) for the route layer to translate."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def translate_to_arabic(text: str, *, settings: Settings) -> str:
    try:
        client = make_llm_client(settings)
    except ConfigurationError:
        logger.error("Translation requested but GROQ_API_KEY is not configured")
        raise CompatError(503, "Translation service is not configured.") from None
    result = translate_text(text, "en", "ar", client=client, settings=settings)
    if result.status == "failed":
        if result.error_code == "empty_translation":
            raise CompatError(502, "Translation returned an empty result")
        raise CompatError(502, "Translation service is temporarily unavailable.")
    if result.status == "skipped_empty":
        raise CompatError(422, "Text must not be empty.")
    return result.text


def speak(text: str, language: str, *, settings: Settings) -> bytes:
    """Return MP3 bytes. Uses (and then removes) a private request folder, so the legacy stateless
    endpoints never accumulate files."""
    request_id = create_request(settings)
    effective = replace(settings, tts_max_chunk_chars=max(settings.tts_max_chunk_chars, LEGACY_MAX_TEXT_CHARS))
    try:
        result = generate_speech(text, language, request_id, provider=make_speech_provider(settings), settings=effective)
        if not result.single_file:  # cannot happen for <= 2000 chars, kept as a safeguard
            raise CompatError(502, "Text-to-speech service unavailable.")
        return result.path.read_bytes()
    except InvalidInputError:
        raise CompatError(422, "Text must not be empty.") from None
    except ConfigurationError:
        raise CompatError(503, "Text-to-speech is not configured.") from None
    except ExternalServiceError:
        raise CompatError(502, "Text-to-speech service unavailable.") from None
    finally:
        delete_request(settings, request_id)
