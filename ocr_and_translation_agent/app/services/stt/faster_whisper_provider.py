"""faster-whisper (CTranslate2) speech-to-text provider.

Lifecycle: the model is created lazily ONCE (thread-safe) and reused by every request; inference is serialized with a
lock (one model, one GPU). Audio is passed to faster-whisper as a FILE PATH, so we never read the upload into memory.

Hardware: device `auto` uses CUDA only when CTranslate2 reports a CUDA device, otherwise CPU. CUDA also needs the CUDA 12
runtime libraries (cuBLAS, cuDNN) on PATH; a missing library usually shows up at the first inference, so a CUDA failure
at load OR at inference falls back ONCE to CPU (int8) with the warning `stt_cuda_unavailable_fell_back_to_cpu`.
Nothing here assumes CUDA works; see README "Whisper speech-to-text" and `python -m scripts.stt_check`.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable, Collection, List, Optional, Tuple

from app.core.config import Settings
from app.core.errors import (ConfigurationError, InvalidAudioError, InvalidInputError, SpeechToTextUnavailableError,
                             TranscriptionError)
from app.core.languages import normalize_language
from app.services.stt.base import SttSegment, TranscriptionResult

logger = logging.getLogger(__name__)

SUPPORTED_SPOKEN = ("en", "ar")
CUDA_HINTS = ("cuda", "cublas", "cudnn", "cudart", "nvrtc", "gpu")
_DECODE_ERRORS = {"InvalidDataError", "FFmpegError", "AVError", "EOFError"}
_GPU_ONLY_COMPUTE = {"float16", "int8_float16", "bfloat16", "int8_bfloat16"}
CUDA_FALLBACK_WARNING = "stt_cuda_unavailable_fell_back_to_cpu"

CudaProbe = Callable[[], Tuple[int, Collection[str]]]
ModelFactory = Callable[[str, str, str, Settings], Any]
DurationProbe = Callable[[Path], Optional[float]]


def resolve_runtime(device_setting: str, compute_setting: str, cuda_devices: int,
                    cuda_compute_types: Collection[str]) -> Tuple[str, str, List[str]]:
    """Pure decision of (device, compute_type, warnings). Does not touch any library."""
    warnings: List[str] = []
    device = device_setting
    if device == "auto":
        device = "cuda" if cuda_devices > 0 else "cpu"
    elif device == "cuda" and cuda_devices <= 0:
        device = "cpu"
        warnings.append(CUDA_FALLBACK_WARNING)
    elif device not in ("cpu", "cuda"):
        raise ConfigurationError("STT_DEVICE must be auto, cpu or cuda", code="stt_unavailable")
    compute = compute_setting
    if compute == "auto":
        if device == "cuda":
            compute = next((c for c in ("int8_float16", "float16", "float32")
                            if not cuda_compute_types or c in cuda_compute_types), "float16")
        else:
            compute = "int8"
    elif device == "cpu" and compute in _GPU_ONLY_COMPUTE:
        compute = "int8"  # a GPU-only compute type requested while running on CPU
    return device, compute, warnings


def default_cuda_probe() -> Tuple[int, Collection[str]]:
    try:
        import ctranslate2
        count = int(ctranslate2.get_cuda_device_count())
        types = set(ctranslate2.get_supported_compute_types("cuda")) if count > 0 else set()
        return count, types
    except Exception:  # not installed, or the CUDA runtime is unusable
        return 0, set()


def default_model_factory(size: str, device: str, compute_type: str, settings: Settings) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise SpeechToTextUnavailableError("faster-whisper is not installed") from None
    return WhisperModel(size, device=device, compute_type=compute_type, download_root=settings.stt_model_dir,
                        local_files_only=settings.stt_local_files_only)


def default_duration_probe(path: Path) -> Optional[float]:
    """Duration from container metadata via PyAV (a dependency of faster-whisper). Also proves the file is readable audio."""
    try:
        import av
    except ImportError:
        return None  # cannot probe; decoding will still fail cleanly later
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise InvalidAudioError("no audio stream")
            return container.duration / 1_000_000 if container.duration else None
    except InvalidAudioError:
        raise
    except Exception:
        raise InvalidAudioError("unreadable or corrupted audio") from None


class FasterWhisperProvider:
    name = "faster-whisper"

    def __init__(self, settings: Settings, *, model_factory: ModelFactory = default_model_factory,
                 cuda_probe: CudaProbe = default_cuda_probe,
                 duration_probe: DurationProbe = default_duration_probe) -> None:
        self._settings = settings
        self._model_factory = model_factory
        self._cuda_probe = cuda_probe
        self._duration_probe = duration_probe
        self._model: Any = None
        self._runtime: Tuple[str, str] = ("cpu", "int8")
        self._runtime_warnings: List[str] = []
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    # ---- model lifecycle ---------------------------------------------------------------------
    def _ensure_model(self) -> Any:
        with self._load_lock:
            if self._model is not None:
                return self._model
            count, types = self._cuda_probe()
            device, compute, warnings = resolve_runtime(self._settings.stt_device, self._settings.stt_compute_type,
                                                        count, types)
            size = self._settings.stt_model_size
            try:
                self._model = self._model_factory(size, device, compute, self._settings)
            except SpeechToTextUnavailableError:
                raise
            except Exception as exc:
                logger.warning("Whisper model load failed on %s: %s", device, type(exc).__name__)
                if device != "cuda":
                    raise SpeechToTextUnavailableError("model could not be loaded") from None
                device, compute = "cpu", "int8"
                warnings.append(CUDA_FALLBACK_WARNING)
                try:
                    self._model = self._model_factory(size, device, compute, self._settings)
                except Exception as exc2:
                    logger.warning("Whisper CPU fallback failed: %s", type(exc2).__name__)
                    raise SpeechToTextUnavailableError("model could not be loaded") from None
            self._runtime, self._runtime_warnings = (device, compute), warnings
            logger.info("Whisper model '%s' ready (device=%s, compute_type=%s)", size, device, compute)
            return self._model

    def _fall_back_to_cpu(self) -> Any:
        with self._load_lock:
            try:
                self._model = self._model_factory(self._settings.stt_model_size, "cpu", "int8", self._settings)
            except Exception:
                raise SpeechToTextUnavailableError("model could not be loaded on the CPU") from None
            self._runtime = ("cpu", "int8")
            if CUDA_FALLBACK_WARNING not in self._runtime_warnings:
                self._runtime_warnings.append(CUDA_FALLBACK_WARNING)
            return self._model

    # ---- transcription -----------------------------------------------------------------------
    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptionResult:
        lang = None
        if language:
            lang = normalize_language(language)
            if lang is None:
                from app.core.errors import UnsupportedLanguageError
                raise UnsupportedLanguageError(str(language))
        path = Path(audio_path)
        duration = self._duration_probe(path)
        if duration is not None:
            if duration <= 0:
                raise InvalidAudioError("empty audio")
            if duration > self._settings.stt_max_duration_s:
                raise InvalidAudioError("audio too long", code="audio_too_long")

        model = self._ensure_model()
        with self._infer_lock:
            try:
                segments, info = self._run(model, path, lang)
            except Exception as exc:
                segments, info = self._handle_failure(exc, path, lang)

        parts = [SttSegment(round(float(s.start), 2), round(float(s.end), 2), s.text.strip())
                 for s in segments if s.text and s.text.strip()]
        if not parts:
            raise InvalidInputError("no speech detected", code="no_speech_detected")
        detected = getattr(info, "language", None)
        probability = getattr(info, "language_probability", None)
        warnings = list(self._runtime_warnings)
        if lang is None:
            if detected not in SUPPORTED_SPOKEN:
                warnings.append("stt_language_unsupported")
            if probability is not None and probability < 0.5:
                warnings.append("stt_language_low_confidence")
        device, compute = self._runtime
        return TranscriptionResult(
            text=" ".join(p.text for p in parts), language=detected,
            language_probability=None if probability is None else float(probability),
            duration_s=float(getattr(info, "duration", None) or duration or 0) or None, segments=parts,
            model=self._settings.stt_model_size, device=device, compute_type=compute,
            language_requested=lang is not None, warnings=warnings)

    def _run(self, model: Any, path: Path, lang: Optional[str]):
        segments, info = model.transcribe(str(path), language=lang, beam_size=self._settings.stt_beam_size,
                                          vad_filter=self._settings.stt_vad_filter, task="transcribe")
        return list(segments), info  # the generator is consumed here so inference errors surface here

    def _handle_failure(self, exc: Exception, path: Path, lang: Optional[str]):
        names = {cls.__name__ for cls in type(exc).__mro__}
        logger.warning("Whisper transcription failed: %s", type(exc).__name__)
        if names & _DECODE_ERRORS:
            raise InvalidAudioError("audio could not be decoded") from None
        if self._runtime[0] == "cuda" and any(h in str(exc).lower() for h in CUDA_HINTS):
            model = self._fall_back_to_cpu()
            try:
                return self._run(model, path, lang)
            except Exception as exc2:
                logger.warning("Whisper CPU retry failed: %s", type(exc2).__name__)
                raise TranscriptionError("transcription failed after CPU fallback") from None
        raise TranscriptionError(f"transcription failed ({type(exc).__name__})") from None
