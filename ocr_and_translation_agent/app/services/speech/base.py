from __future__ import annotations

from typing import Protocol


class SpeechProvider(Protocol):
    """Replaceable TTS backend. Must return audio bytes (MP3) for one chunk of text."""

    name: str

    def synthesize(self, text: str, language: str) -> bytes: ...
