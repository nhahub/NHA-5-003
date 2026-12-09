"""
Translation, Speech (TTS), and Speech-to-Text (STT) wrappers for SignBridge.

Backed by the Phase 7 agent (`ocr_and_translation_agent/final_project_phase7_local_piper/final_project`):
  • Translation : Groq `openai/gpt-oss-120b` via `app.api.compat.translate_to_arabic`
                  using `SPEECH_AND_TRANSLATION_API_KEY` from `.env`.
  • Speech TTS  : Local offline Piper ONNX voice models (`PiperTTSProvider`) + FFmpeg MP3,
                  with automatic fallback to `gTTS` only if Piper/FFmpeg is unconfigured.
  • Speech STT  : Local `faster-whisper` via `MasterOrchestrator` (`input_type="audio"`).
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

from app._agent_bridge import get_agent_settings, get_orchestrator
from app.api.compat import CompatError, speak as _agent_speak, translate_to_arabic as _agent_translate
from app.graph.state import ProcessRequest

logger = logging.getLogger(__name__)


def _fallback_gtts_bytes(text: str, lang: str) -> bytes:
    """Fallback to gTTS only when local Piper/FFmpeg is unavailable."""
    from gtts import gTTS

    last_error = None
    for attempt in range(1, 4):
        try:
            buf = io.BytesIO()
            gTTS(text=text, lang=lang, slow=False, timeout=10).write_to_fp(buf)
            audio = buf.getvalue()
            if audio:
                return audio
        except Exception as exc:
            last_error = exc
            logger.warning("gTTS fallback attempt %d failed: %s", attempt, exc)
            time.sleep(1)
    raise RuntimeError(f"TTS unavailable (local Piper unconfigured and gTTS failed: {last_error})")


def translate_to_arabic(text: str) -> str:
    """Translate an English sentence to Arabic using the Phase 7 translation service."""
    clean = (text or "").strip()
    if not clean:
        raise RuntimeError("No text provided for translation.")
    try:
        return _agent_translate(clean, settings=get_agent_settings())
    except CompatError as exc:
        raise RuntimeError(exc.detail) from exc


def _speak(text: str, lang: str) -> bytes:
    clean = (text or "").strip()
    if not clean:
        raise RuntimeError("No text provided for speech synthesis.")
    try:
        return _agent_speak(clean, lang, settings=get_agent_settings())
    except CompatError as exc:
        if exc.status_code == 503:
            logger.warning("Local Piper TTS unavailable (%s); falling back to gTTS.", exc.detail)
            return _fallback_gtts_bytes(clean, lang)
        raise RuntimeError(exc.detail) from exc


def text_to_speech_en(text: str) -> bytes:
    """Convert English text to MP3 bytes via local Piper TTS."""
    return _speak(text, "en")


def text_to_speech_ar(text: str) -> bytes:
    """Convert Arabic text to MP3 bytes via local Piper TTS."""
    return _speak(text, "ar")


def transcribe_audio(audio_path: str | Path, language: Optional[str] = None) -> Dict[str, Any]:
    """
    Transcribe an audio file (wav/mp3/m4a/ogg/opus/flac/webm/aac) via Phase 7 Whisper STT.

    Returns dict with keys: `text`, `language`, `confidence`, `duration_s`, `warnings`.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    lang_hint = (language or "").strip().lower()
    if lang_hint in ("", "auto"):
        lang_hint = None

    outcome = get_orchestrator().run(
        ProcessRequest(
            input_type="audio",
            audio_path=path,
            stt_language=lang_hint,
            output_mode="text_only",
        )
    )

    if outcome.get("status") == "failed":
        errs = outcome.get("errors") or []
        msg = errs[0].get("message") if errs else "Audio transcription failed."
        raise RuntimeError(msg)

    results = outcome.get("results") or {}
    trans = results.get("transcription") or {}
    text = (results.get("original_text") or "").strip()
    if not text:
        raise RuntimeError("No speech detected in audio.")

    return {
        "text": text,
        "language": trans.get("language") or (outcome.get("language") or {}).get("code", "unknown"),
        "confidence": trans.get("language_probability"),
        "duration_s": trans.get("duration_s"),
        "model": trans.get("model"),
        "device": trans.get("device"),
        "warnings": [w.get("message", w.get("code", "")) for w in outcome.get("warnings") or []],
    }
