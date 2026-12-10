"""Offline Piper TTS provider. Models are downloaded once and then run locally."""
from __future__ import annotations

import io
import logging
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any, Optional

from app.core.config import Settings
from app.core.errors import ConfigurationError, ExternalServiceError, UnsupportedLanguageError
from app.core.languages import normalize_language
from app.services.speech.audio import find_ffmpeg

logger = logging.getLogger(__name__)


class PiperTTSProvider:
    """Generate Arabic/English speech locally with Piper, returning MP3 bytes.

    Piper produces WAV; FFmpeg converts it to MP3 to preserve the project's existing
    audio contract and API response format.
    """
    name = "piper-local"

    def __init__(self, settings: Settings, voice_loader: Optional[Any] = None,
                 runner: Any = subprocess.run) -> None:
        self._settings = settings
        self._voice_loader = voice_loader
        self._runner = runner
        self._voices: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _model_path(self, language: str) -> Path:
        raw = self._settings.piper_model_ar if language == "ar" else self._settings.piper_model_en
        path = Path(raw).expanduser()
        if not path.is_absolute():
            from app.core.config import PROJECT_ROOT
            path = PROJECT_ROOT / path
        if not path.is_file():
            env_name = "PIPER_MODEL_AR" if language == "ar" else "PIPER_MODEL_EN"
            raise ConfigurationError(f"{env_name} model file is missing", code="tts_not_configured")
        return path

    def _get_voice(self, language: str) -> Any:
        with self._lock:
            if language in self._voices:
                return self._voices[language]
            model = self._model_path(language)
            try:
                if self._voice_loader is not None:
                    voice = self._voice_loader(model)
                else:
                    from piper_tts import PiperVoice
                    voice = PiperVoice.load(str(model))
            except ImportError:
                raise ConfigurationError("piper-tts is not installed", code="tts_not_configured") from None
            except Exception as exc:
                logger.warning("Piper model load failed: %s", type(exc).__name__)
                raise ConfigurationError("Piper voice model could not be loaded", code="tts_not_configured") from None
            self._voices[language] = voice
            return voice

    def synthesize(self, text: str, language: str) -> bytes:
        lang = normalize_language(language)
        if lang not in ("ar", "en"):
            raise UnsupportedLanguageError(str(language))
        if not (text or "").strip():
            raise ConfigurationError("speech text is empty", code="tts_invalid_request")
        voice = self._get_voice(lang)
        wav_buffer = io.BytesIO()
        try:
            with wave.open(wav_buffer, "wb") as wav_file:
                voice.synthesize_wav(text, wav_file)
        except Exception as exc:
            logger.warning("Piper synthesis failed: %s", type(exc).__name__)
            raise ExternalServiceError("local tts synthesis failed", code="tts_unavailable") from None

        ffmpeg = find_ffmpeg(self._settings)
        if not ffmpeg:
            raise ConfigurationError("FFmpeg is required for local Piper MP3 output; install FFmpeg or set FFMPEG_PATH",
                                     code="tts_not_configured")
        try:
            result = self._runner(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                 "-vn", "-codec:a", "libmp3lame", "-q:a", "4", "-f", "mp3", "pipe:1"],
                input=wav_buffer.getvalue(), capture_output=True,
                timeout=self._settings.ffmpeg_timeout_s, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExternalServiceError("local tts audio conversion failed", code="tts_unavailable") from exc
        if result.returncode != 0 or not result.stdout:
            logger.warning("Piper WAV-to-MP3 conversion failed (exit %s)", result.returncode)
            raise ExternalServiceError("local tts audio conversion failed", code="tts_unavailable")
        return bytes(result.stdout)
