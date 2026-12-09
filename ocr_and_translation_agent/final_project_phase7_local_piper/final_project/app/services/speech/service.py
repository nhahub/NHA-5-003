"""generate_speech(text, language, request_id): validated audio, ordered chunks, optional FFmpeg merge.

Behaviour
  * Text is split on sentence boundaries into chunks (settings.tts_max_chunk_chars); order is preserved.
  * Every provider result is verified to be a structurally valid MP3, otherwise it is retried.
  * One chunk  -> that audio is the output (no concatenation of any kind).
  * Many chunks -> merged with FFmpeg when available (re-encoded, never byte-joined). Without FFmpeg (or if
    merging fails) the ordered per-chunk files are returned instead and `single_file` is False.
  * Files live in storage/<request_id>/audio/<lang>/ with unique names; existing files are never overwritten.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from app.core.config import Settings
from app.core.errors import (AppError, ConfigurationError, ExternalServiceError, InvalidInputError,
                             UnsupportedLanguageError)
from app.core.languages import SUPPORTED_LANGUAGES, normalize_language
from app.core.storage import request_dir
from app.services.speech.audio import AudioInfo, concat_mp3_with_ffmpeg, find_ffmpeg, inspect_mp3
from app.services.speech.base import SpeechProvider
from app.services.text.text_utils import split_text

logger = logging.getLogger(__name__)

ConcatFn = Callable[[Sequence[Path], Path, str, float], None]


@dataclass
class SpeechResult:
    path: Path  # the full audio when single_file, otherwise the first part
    parts: List[Path]  # ordered; [path] when single_file
    single_file: bool
    language: str
    provider: str
    chunks: int
    attempts: int
    audio: List[AudioInfo]  # one entry per file in `parts`
    duration_s: float
    size_bytes: int
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = str(self.path)
        d["parts"] = [str(p) for p in self.parts]
        return d


def _write_new(directory: Path, stem: str, data: bytes) -> Path:
    for _ in range(5):
        path = directory / f"{stem}-{uuid.uuid4().hex[:12]}.mp3"
        try:
            with open(path, "xb") as fh:  # exclusive create: never overwrites
                fh.write(data)
            return path
        except FileExistsError:
            continue
    raise ExternalServiceError("could not allocate a unique audio filename", code="audio_storage_error")


def generate_speech(text: str, language: str, request_id: str, *, provider: SpeechProvider,
                    settings: Settings, sleep: Callable[[float], None] = time.sleep,
                    concat: ConcatFn = concat_mp3_with_ffmpeg) -> SpeechResult:
    lang = normalize_language(language)
    if lang is None or lang not in SUPPORTED_LANGUAGES:
        raise UnsupportedLanguageError(str(language))
    chunks = split_text(text or "", settings.tts_max_chunk_chars)
    if not chunks:
        raise InvalidInputError("empty text for speech")
    audio_dir = request_dir(settings, request_id, "audio", lang)  # validates request_id, separate dir per language

    blobs: List[bytes] = []
    attempts = 0
    for index, chunk in enumerate(chunks):
        for attempt in range(settings.max_retries):
            attempts += 1
            try:
                data = provider.synthesize(chunk, lang)
                info = inspect_mp3(data)
                if not info.valid:
                    raise ValueError(f"invalid audio from provider: {info.error}")
                blobs.append(data)
                break
            except (ConfigurationError, InvalidInputError):
                raise  # credentials / bad voice / oversize text: retrying cannot help; keep the specific code
            except Exception as exc:
                logger.warning("TTS chunk %d attempt %d failed: %s", index + 1, attempt + 1, type(exc).__name__)
                if attempt == settings.max_retries - 1:
                    if isinstance(exc, AppError):  # e.g. tts_quota_exceeded: keep the provider's specific code
                        raise
                    raise ExternalServiceError("tts_unavailable", code="tts_unavailable") from exc
                sleep(settings.retry_backoff_s * (2 ** attempt))

    warnings: List[str] = []
    if len(blobs) == 1:
        paths = [_write_new(audio_dir, lang, blobs[0])]
        single = True
    else:
        part_paths: List[Path] = []
        try:
            for i, blob in enumerate(blobs, 1):  # chunk order preserved in file names and list
                part_paths.append(_write_new(audio_dir, f"{lang}-part{i:03d}", blob))
            ffmpeg = find_ffmpeg(settings)
            if ffmpeg is None:
                raise ExternalServiceError("ffmpeg_unavailable")
            merged = _write_new(audio_dir, lang, b"")  # reserve a unique name
            try:
                concat(part_paths, merged, ffmpeg, settings.ffmpeg_timeout_s)
                if not inspect_mp3(merged).valid:
                    raise ExternalServiceError("merged_audio_invalid")
            except Exception:
                merged.unlink(missing_ok=True)
                raise
            for p in part_paths:
                p.unlink(missing_ok=True)
            paths, single = [merged], True
        except AppError as exc:
            warnings.append("ffmpeg_not_available_parts_not_merged" if exc.detail == "ffmpeg_unavailable"
                            else "ffmpeg_merge_failed_parts_not_merged")
            paths, single = part_paths, False

    infos = [inspect_mp3(p) for p in paths]
    return SpeechResult(path=paths[0], parts=paths, single_file=single, language=lang, provider=provider.name,
                        chunks=len(chunks), attempts=attempts, audio=infos,
                        duration_s=round(sum(i.duration_s for i in infos), 3),
                        size_bytes=sum(i.size_bytes for i in infos), warnings=warnings)
