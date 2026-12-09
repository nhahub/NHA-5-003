from __future__ import annotations

from app.core.config import Settings
from app.services.speech.base import SpeechProvider
from app.services.speech.piper_tts_provider import PiperTTSProvider


def make_speech_provider(settings: Settings) -> SpeechProvider:
    """Create the local offline Piper TTS provider."""
    return PiperTTSProvider(settings)
