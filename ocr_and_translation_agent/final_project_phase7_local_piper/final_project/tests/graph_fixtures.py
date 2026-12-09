from __future__ import annotations

import cv2
import numpy as np

from app.core.errors import ConfigurationError
from app.core.storage import create_request, save_upload
from app.graph.deps import OrchestratorDeps
from app.graph.orchestrator import MasterOrchestrator
from app.graph.state import ProcessRequest
from tests.helpers import FakeProvider, ScriptedLLM, synthetic_mp3
from tests.test_integration_workflows import PNG, box, build as build_pipeline  # noqa: F401 (re-exported)

MP3 = synthetic_mp3(4, mpeg2=True)


def make_provider(**kw) -> FakeProvider:
    return FakeProvider(payload=MP3, **kw)


def make_deps(settings, *, pipeline=None, llm="none", provider=None, stt=None) -> OrchestratorDeps:
    def pipeline_factory():
        if pipeline is None:
            raise AssertionError("OCR pipeline must not be built for this request")
        return pipeline

    def llm_factory():
        if llm == "none":
            raise ConfigurationError("no key")
        return llm

    return OrchestratorDeps(settings=settings, pipeline_factory=pipeline_factory, llm_factory=llm_factory,
                            speech_provider=provider or make_provider(), sleep=lambda _: None,
                            stt_factory=(lambda: stt) if stt is not None else None)


def make_orchestrator(settings, backend=None, **kw) -> MasterOrchestrator:
    return MasterOrchestrator(make_deps(settings, **kw), backend=backend)


def image_request(settings, data: bytes = PNG, mode: str = "all", filename: str = "scan.png") -> ProcessRequest:
    rid = create_request(settings)
    path = save_upload(settings, rid, filename, data)
    return ProcessRequest(input_type="image", output_mode=mode, image_path=path, request_id=rid)


def text_request(text, input_type="text", mode="all", **kw) -> ProcessRequest:
    return ProcessRequest(input_type=input_type, output_mode=mode, text=text, **kw)


def llm(*responses) -> ScriptedLLM:
    return ScriptedLLM(*responses)


def png_with_corrupt_content(settings) -> ProcessRequest:
    rid = create_request(settings)
    path = settings.storage_dir / rid / "uploads" / "bad.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"this is not an image")
    return ProcessRequest(input_type="image", image_path=path, request_id=rid)


class FakeStt:
    """Stand-in speech-to-text provider (no Whisper). Returns a scripted result or raises a scripted error."""
    name = "fake-stt"

    def __init__(self, text="Hello, how are you?", language="en", probability=0.98, exc=None, warnings=None):
        self.text, self.language, self.probability, self.exc = text, language, probability, exc
        self.warnings, self.calls = list(warnings or []), []

    def transcribe(self, audio_path, language=None):
        from app.services.stt.base import SttSegment, TranscriptionResult
        self.calls.append((str(audio_path), language))
        if self.exc:
            raise self.exc
        return TranscriptionResult(
            text=self.text, language=self.language, language_probability=self.probability, duration_s=3.2,
            segments=[SttSegment(0.0, 1.6, self.text[: len(self.text) // 2].strip() or self.text),
                      SttSegment(1.6, 3.2, self.text[len(self.text) // 2:].strip() or self.text)],
            model="small", device="cpu", compute_type="int8", language_requested=bool(language),
            warnings=list(self.warnings))


def audio_request(settings, data=None, mode="all", filename="speech.wav", language=None) -> ProcessRequest:
    import io
    import wave
    from app.core.storage import save_audio_upload
    if data is None:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
            w.writeframes(b"\x00\x00" * 8000)
        data = buf.getvalue()
    rid = create_request(settings)
    path = save_audio_upload(settings, rid, filename, data)
    return ProcessRequest(input_type="audio", output_mode=mode, audio_path=path, stt_language=language, request_id=rid)
