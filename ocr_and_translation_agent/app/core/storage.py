"""Per-request storage layout, safe uploads and explicit, conservative cleanup.

storage/<request_id>/
    uploads/            original uploaded image (never modified)
    crops/              derived crop images (temporary; safe to regenerate/clean)
    ocr/                ocr_results.json                  <- raw OCR, kept separate from final text
    text/               raw_ocr.txt, final_text.txt, reconstruction_report.json, ...
    audio/en/  audio/ar/  generated audio, one directory per language

Rules: request ids are validated (no path traversal); uploads get unique, sanitized names and are never
overwritten; nothing is deleted unless a cleanup function is called explicitly (and bulk deletion defaults
to a dry run).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO, List, Optional, Tuple, Union

from app.core.config import Settings
from app.core.errors import InvalidAudioError, InvalidImageError, InvalidInputError
from app.core.media import looks_like_audio

_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
TEMPORARY_DIRS = ("crops",)


def new_request_id() -> str:
    return uuid.uuid4().hex


def validate_request_id(request_id: str) -> str:
    if not isinstance(request_id, str) or not _REQUEST_ID.match(request_id):
        raise InvalidInputError("bad request id")
    return request_id


def _base(settings: Settings, request_id: str) -> Path:
    return (settings.storage_dir / validate_request_id(request_id)).resolve()


def request_dir(settings: Settings, request_id: str, *sub: str) -> Path:
    """Return (creating if needed) a directory inside the request's folder; refuses path escapes."""
    base = _base(settings, request_id)
    path = base.joinpath(*sub).resolve()
    if base != path and base not in path.parents:
        raise InvalidInputError("path escapes request directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_request(settings: Settings, request_id: Optional[str] = None) -> str:
    """Allocate a brand-new request folder. Fails (or regenerates the id) rather than reuse an existing one."""
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    if request_id is not None:
        _base(settings, request_id).mkdir(parents=True, exist_ok=False)
        return request_id
    for _ in range(5):
        rid = new_request_id()
        try:
            _base(settings, rid).mkdir(parents=True, exist_ok=False)
            return rid
        except FileExistsError:
            continue
    raise InvalidInputError("could not allocate a request id")


def safe_filename(name: str, default: str = "upload") -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name or "").name).strip("._")
    return stem[:100] or default


_SIGNATURES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"BM")


def _looks_like_image(head: bytes) -> bool:
    return head.startswith(_SIGNATURES) or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")


def _store_upload(settings: Settings, request_id: str, filename: str, data, *, allowed_extensions, max_bytes: int,
                  sniff, error_cls, bad_extension_code: str) -> Path:
    """Stream an upload to uploads/<unique>-<safe name> in 1 MB blocks (never the whole file in memory)."""
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed_extensions:
        raise error_cls("unsupported extension", code=bad_extension_code)
    folder = request_dir(settings, request_id, "uploads")
    name = safe_filename(filename)
    dest = folder / f"{uuid.uuid4().hex[:8]}-{name}"
    stream = __import__("io").BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
    written, head = 0, b""
    try:
        with open(dest, "xb") as out:  # exclusive create
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                if len(head) < 16:
                    head = (head + block)[:16]
                written += len(block)
                if written > max_bytes:
                    raise error_cls("file too large", code="file_too_large")
                out.write(block)
        if written == 0 or not sniff(head):
            raise error_cls("content does not match a supported type")
    except Exception:
        dest.unlink(missing_ok=True)  # only the partial file this call created
        raise
    return dest


def save_upload(settings: Settings, request_id: str, filename: str, data: Union[bytes, BinaryIO]) -> Path:
    """Store an uploaded image under uploads/ with a unique sanitized name. Never overwrites."""
    return _store_upload(settings, request_id, filename, data, allowed_extensions=settings.allowed_image_extensions,
                         max_bytes=settings.max_upload_bytes, sniff=_looks_like_image, error_cls=InvalidImageError,
                         bad_extension_code="unsupported_image_type")


def save_audio_upload(settings: Settings, request_id: str, filename: str, data: Union[bytes, BinaryIO]) -> Path:
    """Store an uploaded audio file under uploads/ (same rules as images: sanitized unique name, size limit, sniffing)."""
    return _store_upload(settings, request_id, filename, data, allowed_extensions=settings.allowed_audio_extensions,
                         max_bytes=settings.max_audio_upload_bytes, sniff=looks_like_audio, error_cls=InvalidAudioError,
                         bad_extension_code="unsupported_audio_type")


def _atomic_write(path: Path, payload: bytes) -> Path:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _target(settings: Settings, request_id: str, relpath: str) -> Path:
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise InvalidInputError("bad relative path")
    folder = request_dir(settings, request_id, *rel.parts[:-1])
    return folder / rel.parts[-1]


def write_json_atomic(settings: Settings, request_id: str, relpath: str, obj) -> Path:
    payload = json.dumps(obj, ensure_ascii=False, indent=2, default=str).encode("utf-8")
    return _atomic_write(_target(settings, request_id, relpath), payload)


def write_text_atomic(settings: Settings, request_id: str, relpath: str, text: str) -> Path:
    return _atomic_write(_target(settings, request_id, relpath), text.encode("utf-8"))


# ---- cleanup (explicit only) -----------------------------------------------------------------
def existing_request_path(settings: Settings, request_id: str) -> Optional[Path]:
    """Read-only lookup: the request folder if it exists (never creates anything), else None."""
    try:
        validate_request_id(request_id)
    except InvalidInputError:
        return None
    return _existing_request_dir(settings, request_id)


def read_json_if_exists(settings: Settings, request_id: str, relpath: str):
    base = existing_request_path(settings, request_id)
    if base is None:
        return None
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    target = (base / rel).resolve()
    if base not in target.parents or not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _existing_request_dir(settings: Settings, request_id: str) -> Optional[Path]:
    base = _base(settings, request_id)
    raw = settings.storage_dir / request_id
    if raw.is_symlink() or not base.is_dir():
        return None
    root = settings.storage_dir.resolve()
    return base if root in base.parents else None


def clean_temporary(settings: Settings, request_id: str) -> List[Path]:
    """Remove only derived/temporary data (crops, stray temp files). Uploads, OCR results, text and audio stay."""
    base = _existing_request_dir(settings, request_id)
    removed: List[Path] = []
    if base is None:
        return removed
    for name in TEMPORARY_DIRS:
        d = base / name
        if d.is_dir() and not d.is_symlink():
            shutil.rmtree(d)
            removed.append(d)
    for tmp in base.rglob("*.tmp"):
        tmp.unlink(missing_ok=True)
        removed.append(tmp)
    return removed


def delete_request(settings: Settings, request_id: str) -> bool:
    """Delete one request's entire folder. Call only on explicit user/operator intent."""
    base = _existing_request_dir(settings, request_id)
    if base is None:
        return False
    shutil.rmtree(base)
    return True


def _latest_mtime(path: Path) -> float:
    latest = path.stat().st_mtime
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                latest = max(latest, os.stat(os.path.join(root, f)).st_mtime)
            except OSError:
                pass
    return latest


def find_expired_requests(settings: Settings, max_age_s: float, now: Optional[float] = None) -> List[Tuple[str, float]]:
    """Request ids whose newest file is older than max_age_s. Read-only."""
    now = time.time() if now is None else now
    out: List[Tuple[str, float]] = []
    if not settings.storage_dir.is_dir():
        return out
    for child in sorted(settings.storage_dir.iterdir()):
        if child.is_dir() and not child.is_symlink() and _REQUEST_ID.match(child.name):
            age = now - _latest_mtime(child)
            if age > max_age_s:
                out.append((child.name, age))
    return out


def delete_expired(settings: Settings, max_age_s: float, *, dry_run: bool = True,
                   now: Optional[float] = None) -> List[str]:
    """List (dry_run=True, the default) or delete expired request folders. Returns affected request ids."""
    expired = [rid for rid, _ in find_expired_requests(settings, max_age_s, now)]
    if not dry_run:
        for rid in expired:
            delete_request(settings, rid)
    return expired
