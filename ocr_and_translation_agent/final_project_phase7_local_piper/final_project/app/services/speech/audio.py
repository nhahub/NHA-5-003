"""Audio helpers: dependency-free MP3 inspection and optional FFmpeg concatenation.

inspect_mp3() walks the MPEG frame headers (Layer III) to confirm a file is structurally valid and to
report duration / sample rate / bitrate. It proves the *container structure* is sound; it does not decode
audio, so it cannot prove the speech is intelligible.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

from app.core.config import Settings
from app.core.errors import ExternalServiceError

logger = logging.getLogger(__name__)

_BITRATES = {
    "1": [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    "2": [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
}
_SAMPLE_RATES = {"1": [44100, 48000, 32000], "2": [22050, 24000, 16000], "2.5": [11025, 12000, 8000]}
_VERSION_BITS = {3: "1", 2: "2", 0: "2.5"}


@dataclass
class AudioInfo:
    valid: bool
    format: str = "mp3"
    size_bytes: int = 0
    frames: int = 0
    duration_s: float = 0.0
    sample_rate: Optional[int] = None
    bitrate_kbps: Optional[int] = None
    channels: Optional[int] = None
    consistent: bool = True  # same sample rate / channel mode in every frame
    trailing_bytes: int = 0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Frame:
    length: int
    sample_rate: int
    bitrate: int
    channels: int
    samples: int
    xing: bool = False


def _parse_header(data: bytes, pos: int) -> Optional[_Frame]:
    if pos + 4 > len(data):
        return None
    b1, b2, b3 = data[pos + 1], data[pos + 2], data[pos + 3]
    if data[pos] != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    version = _VERSION_BITS.get((b1 >> 3) & 3)
    if version is None or ((b1 >> 1) & 3) != 1:  # reserved version / not Layer III
        return None
    br_idx, sr_idx = (b2 >> 4) & 0xF, (b2 >> 2) & 3
    if br_idx in (0, 15) or sr_idx == 3:
        return None
    bitrate = _BITRATES["1" if version == "1" else "2"][br_idx]
    sample_rate = _SAMPLE_RATES[version][sr_idx]
    padding = (b2 >> 1) & 1
    mono = ((b3 >> 6) & 3) == 3
    if version == "1":
        length, samples = 144000 * bitrate // sample_rate + padding, 1152
        side = 17 if mono else 32
    else:
        length, samples = 72000 * bitrate // sample_rate + padding, 576
        side = 9 if mono else 17
    tag_at = pos + 4 + side
    xing = data[tag_at:tag_at + 4] in (b"Xing", b"Info")
    return _Frame(length, sample_rate, bitrate, 1 if mono else 2, samples, xing)


def inspect_mp3(source: Union[bytes, str, Path]) -> AudioInfo:
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    data = bytes(data)
    info = AudioInfo(valid=False, size_bytes=len(data))
    if not data:
        info.error = "empty"
        return info
    pos = 0
    if data[:3] == b"ID3" and len(data) >= 10:  # ID3v2 tag: syncsafe size
        size = (data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F)
        pos = 10 + size + (10 if data[5] & 0x10 else 0)
    first = None
    for scan in range(pos, min(len(data), pos + 2048)):  # tolerate a little junk before the first frame
        frame = _parse_header(data, scan)
        if frame and _parse_header(data, scan + frame.length):  # confirm with the next frame header
            first, pos = frame, scan
            break
        if frame and scan + frame.length == len(data):  # single-frame file
            first, pos = frame, scan
            break
    if first is None:
        info.error = "no_mp3_frames"
        return info
    info.sample_rate, info.bitrate_kbps, info.channels = first.sample_rate, first.bitrate, first.channels
    duration = 0.0
    while True:
        frame = _parse_header(data, pos)
        if frame is None or pos + frame.length > len(data):
            break
        if (frame.sample_rate, frame.channels) != (first.sample_rate, first.channels):
            info.consistent = False
        info.frames += 1
        if not frame.xing:
            duration += frame.samples / frame.sample_rate
        pos += frame.length
    rest = len(data) - pos
    if rest == 128 and data[pos:pos + 3] == b"TAG":
        rest = 0  # ID3v1 footer
    info.trailing_bytes, info.duration_s = rest, round(duration, 4)
    if info.frames == 0:
        info.error = "no_mp3_frames"
    elif rest > 128:
        info.error = "trailing_or_truncated_data"
    else:
        info.valid = True
    return info


def find_ffmpeg(settings: Settings) -> Optional[str]:
    """Return an FFmpeg executable path, or None when unavailable/disabled (FFmpeg is optional)."""
    configured = settings.ffmpeg_path
    if configured and configured.strip().lower() in ("off", "none", "disabled"):
        return None
    if configured:
        return configured if shutil.which(configured) or Path(configured).is_file() else None
    return shutil.which("ffmpeg")


def concat_mp3_with_ffmpeg(parts: Sequence[Path], out_path: Path, ffmpeg: str, timeout_s: float = 60.0) -> None:
    """Concatenate MP3 files in the given order by decoding and re-encoding (never by joining bytes)."""
    list_file = out_path.with_suffix(".txt")
    try:
        lines: List[str] = []
        for p in parts:
            escaped = Path(p).resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
               "-i", str(list_file), "-vn", "-c:a", "libmp3lame", "-q:a", "4", str(out_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)  # no shell
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExternalServiceError(f"ffmpeg:{type(exc).__name__}") from exc
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            logger.warning("ffmpeg concat failed (exit %s)", proc.returncode)
            raise ExternalServiceError("ffmpeg:nonzero_exit")
    finally:
        list_file.unlink(missing_ok=True)
