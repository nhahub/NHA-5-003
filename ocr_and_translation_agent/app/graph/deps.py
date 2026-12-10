"""Dependencies injected into the graph nodes (so tests can swap every external service)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from app.core.config import Settings
from app.services.llm import LLMClient
from app.services.ocr.pipeline import OCRPipeline
from app.services.speech.base import SpeechProvider
from app.services.stt.base import SpeechToTextProvider


@dataclass
class OrchestratorDeps:
    settings: Settings
    pipeline_factory: Callable[[], OCRPipeline]  # called lazily, once (loads classifier / OCR models)
    llm_factory: Callable[[], LLMClient]         # raises ConfigurationError when no API key is configured
    speech_provider: SpeechProvider
    sleep: Callable[[float], None] = time.sleep
    stt_factory: Optional[Callable[[], SpeechToTextProvider]] = None  # speech-to-text provider (audio input)

    def __post_init__(self) -> None:
        self._stt: Optional[SpeechToTextProvider] = None
        self._lock = threading.Lock()
        self._pipeline: Optional[OCRPipeline] = None
        self._llm: Optional[LLMClient] = None

    def get_pipeline(self) -> OCRPipeline:
        with self._lock:
            if self._pipeline is None:
                self._pipeline = self.pipeline_factory()
            return self._pipeline

    def get_stt(self) -> SpeechToTextProvider:
        """One provider instance for the whole process, so the Whisper model is loaded once and reused."""
        with self._lock:
            if self._stt is None:
                if self.stt_factory is None:
                    from app.core.errors import SpeechToTextUnavailableError
                    raise SpeechToTextUnavailableError("no speech-to-text provider configured")
                self._stt = self.stt_factory()
            return self._stt

    def get_llm(self) -> LLMClient:
        with self._lock:
            if self._llm is None:
                self._llm = self.llm_factory()
            return self._llm


def default_deps(settings: Settings) -> OrchestratorDeps:
    """Real services. Nothing heavy is loaded until the first request that needs it."""
    from app.services.llm import make_llm_client
    from app.services.ocr.paddle_adapters import build_default_pipeline
    from app.services.speech.factory import make_speech_provider
    from app.services.stt.factory import make_stt_provider

    return OrchestratorDeps(
        settings=settings,
        pipeline_factory=lambda: build_default_pipeline(settings),
        llm_factory=lambda: make_llm_client(settings),
        speech_provider=make_speech_provider(settings),
        stt_factory=lambda: make_stt_provider(settings),
    )
