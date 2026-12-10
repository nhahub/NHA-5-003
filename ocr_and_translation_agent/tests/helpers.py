from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

from app.core.config import Settings
from app.core.errors import ExternalServiceError
from app.services.llm import LLMResponse
from app.services.ocr.models import BBox, CropResult, Prediction


def make_settings(**kw) -> Settings:
    base = Settings(storage_dir=Path(tempfile.mkdtemp()), retry_backoff_s=0.0)
    return replace(base, **kw)


def make_crop(text, x=0, y=0, w=100, h=20, cid="c", review=False) -> CropResult:
    return CropResult(crop_id=cid, detector_index=0, bbox=BBox(x, y, x + w, y + h), polygon=(),
                      image_path=Path("x.png"), text=text, confidence=0.99, model="m", reason="",
                      needs_review=review, review_reasons=[], predicted_script="latin",
                      classifier_confidence=0.9, comparison_performed=False, fallback_used=False)


class FakeClassifier:
    def __init__(self, label, conf):
        self.label, self.conf = label, conf

    def classify(self, path):
        return self.label, self.conf


class FakeRecognizer:
    def __init__(self, text, conf):
        self.p, self.calls = Prediction(text, conf), 0

    def recognize(self, path):
        self.calls += 1
        return self.p


class ScriptedLLM:
    """Returns queued responses; an Exception instance in the queue is raised."""

    def __init__(self, *responses):
        self.queue, self.calls = list(responses), []

    def complete(self, **kw):
        self.calls.append(kw)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(item, "stop")


def synthetic_mp3(frames: int = 3, mpeg2: bool = False) -> bytes:
    """Structurally valid MP3 frames (silent payload) for tests that only need valid container structure."""
    if mpeg2:  # MPEG-2 Layer III, 24 kHz, 32 kbps, mono (what gTTS typically returns): 96-byte frames
        header, length = bytes([0xFF, 0xF3, 0x44, 0xC0]), 96
    else:  # MPEG-1 Layer III, 44.1 kHz, 128 kbps, stereo: 417-byte frames
        header, length = bytes([0xFF, 0xFB, 0x90, 0x00]), 417
    return (header + b"\x00" * (length - 4)) * frames


class FakeProvider:
    """Returns valid MP3 whose frame count identifies the call order (1, 2, 3, ...)."""
    name = "fake"

    def __init__(self, fail_times=0, payload=None):
        self.fail_times, self.calls, self.payload, self.ok = fail_times, [], payload, 0

    def synthesize(self, text, language):
        self.calls.append((text, language))
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("network")
        self.ok += 1
        return self.payload if self.payload is not None else synthetic_mp3(self.ok)


def llm_error():
    return ExternalServiceError("llm:Timeout", code="llm_unavailable")  # mirrors GroqLLMClient
