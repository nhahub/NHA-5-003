from __future__ import annotations

from app.core.config import Settings
from app.services.stt.base import SpeechToTextProvider
from app.services.stt.faster_whisper_provider import FasterWhisperProvider


def make_stt_provider(settings: Settings) -> SpeechToTextProvider:
    """The one place that decides which STT backend is active (faster-whisper)."""
    return FasterWhisperProvider(settings)
