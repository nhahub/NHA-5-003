"""Cheap content sniffing for uploads (first bytes only). It rejects renamed non-audio files early; it does NOT prove
the audio is decodable (the STT provider checks that when it probes the file)."""
from __future__ import annotations


def looks_like_audio(head: bytes) -> bool:
    if len(head) < 4:
        return False
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":        # WAV
        return True
    if head[:3] == b"ID3":                                      # MP3 with ID3 tag
        return True
    if head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:           # MPEG audio / AAC ADTS frame sync
        return True
    if head[:4] in (b"OggS", b"fLaC"):                          # Ogg (vorbis/opus), FLAC
        return True
    if head[4:8] == b"ftyp":                                    # MP4 / M4A
        return True
    if head[:4] == b"\x1aE\xdf\xa3":                            # WebM / Matroska (EBML)
        return True
    return False
