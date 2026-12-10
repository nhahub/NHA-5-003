"""Speech-to-text contract. Providers (faster-whisper today) plug in behind `SpeechToTextProvider`."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class SttSegment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    text: str
    language: Optional[str]
    language_probability: Optional[float]
    duration_s: Optional[float]
    segments: List[SttSegment]
    model: str
    device: str
    compute_type: str
    language_requested: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_public_dict(self) -> Dict[str, Any]:
        """Everything a client may see (no paths, no internals)."""
        return {
            "language": self.language,
            "language_probability": None if self.language_probability is None else round(self.language_probability, 4),
            "language_requested": self.language_requested,
            "duration_s": None if self.duration_s is None else round(self.duration_s, 2),
            "model": self.model, "device": self.device, "compute_type": self.compute_type,
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in self.segments],
        }


class SpeechToTextProvider(Protocol):
    name: str

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptionResult: ...
