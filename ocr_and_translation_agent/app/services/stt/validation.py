from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.core.errors import InvalidAudioError
from app.core.media import looks_like_audio


def validate_audio_file(path, settings: Settings) -> int:
    """Cheap pre-checks (extension, size, magic bytes). Returns the size in bytes. Decodability is checked later,
    when the provider probes the file."""
    path = Path(path)
    if path.suffix.lower() not in settings.allowed_audio_extensions:
        raise InvalidAudioError("unsupported extension", code="unsupported_audio_type")
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            head = fh.read(16)
    except OSError:
        raise InvalidAudioError("file missing or unreadable") from None
    if size == 0:
        raise InvalidAudioError("empty file")
    if size > settings.max_audio_upload_bytes:
        raise InvalidAudioError("file too large", code="file_too_large")
    if not looks_like_audio(head):
        raise InvalidAudioError("content is not a supported audio type")
    return size
