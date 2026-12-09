"""Centralized configuration. Single place that reads the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
_env_loaded = False


def _load_env_once() -> None:
    global _env_loaded
    if not _env_loaded:
        load_dotenv(PROJECT_ROOT / ".env")
        if (WORKSPACE_ROOT / ".env").is_file():
            load_dotenv(WORKSPACE_ROOT / ".env")
        _env_loaded = True


def _get_float(env: Mapping[str, str], key: str, default: float) -> float:
    try:
        return float(env[key]) if env.get(key) else default
    except ValueError:
        return default


def _get_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = (env.get(key) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _get_int(env: Mapping[str, str], key: str, default: int) -> int:
    try:
        return int(env[key]) if env.get(key) else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Groq / LLM (the key never appears in repr or logs)
    groq_api_key: Optional[str] = field(default=None, repr=False)
    format_model: str = "llama-3.3-70b-versatile"
    translation_model: str = "openai/gpt-oss-120b"
    llm_timeout_s: float = 30.0
    max_retries: int = 3
    retry_backoff_s: float = 1.0

    # OCR
    classifier_path: Path = PROJECT_ROOT / "models" / "script_classifier.joblib"
    detection_model: str = "PP-OCRv6_medium_det"
    arabic_rec_model: str = "arabic_PP-OCRv5_mobile_rec"
    english_rec_model: str = "PP-OCRv6_medium_rec"
    classifier_threshold: float = 0.65
    review_threshold: float = 0.85
    # Escape hatch: accept a scikit-learn major/minor mismatch with the saved classifier (warns only).
    allow_sklearn_mismatch: bool = False

    # Reconstruction / validation
    reconstruct_max_chars: int = 6000
    order_similarity_threshold: float = 1.0  # 1.0 = word order must match exactly

    # Translation / speech
    translate_max_chunk_chars: int = 3000
    tts_max_chunk_chars: int = 1500
    # FFmpeg is OPTIONAL: used only to merge multi-chunk speech. None = auto-detect on PATH; "off" disables.
    ffmpeg_path: Optional[str] = None
    ffmpeg_timeout_s: float = 60.0

    # Local Piper Text-to-Speech. Model files are downloaded once into models/tts.
    piper_model_ar: str = "models/tts/ar_JO-kareem-medium.onnx"
    piper_model_en: str = "models/tts/en_US-lessac-medium.onnx"

    # Speech-to-text (faster-whisper)
    stt_model_size: str = "small"       # tiny | base | small | medium | large-v3 ... (small suits a 4 GB GPU)
    stt_device: str = "auto"            # auto | cpu | cuda
    stt_compute_type: str = "auto"      # auto | int8 | int8_float16 | float16 | float32
    stt_beam_size: int = 5
    stt_vad_filter: bool = True
    stt_max_duration_s: int = 1800
    stt_model_dir: Optional[str] = None  # download/cache directory for the model (default: Hugging Face cache)
    stt_local_files_only: bool = False   # True = never download (offline)
    max_audio_upload_bytes: int = 25 * 1024 * 1024
    allowed_audio_extensions: Tuple[str, ...] = (".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm", ".aac")

    # Storage / uploads / API
    storage_dir: Path = PROJECT_ROOT / "storage"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    allowed_image_extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    max_text_chars: int = 20_000
    cors_origins: Tuple[str, ...] = ("http://localhost:3000",)


def load_settings(env: Optional[Mapping[str, str]] = None) -> Settings:
    """Build Settings from `env` (defaults to os.environ after loading <root>/.env)."""
    if env is None:
        _load_env_once()
        env = os.environ
    d = Settings()
    storage = Path(env["STORAGE_DIR"]) if env.get("STORAGE_DIR") else d.storage_dir
    if not storage.is_absolute():
        storage = PROJECT_ROOT / storage
    origins = tuple(o.strip() for o in env.get("CORS_ORIGINS", "").split(",") if o.strip() and o.strip() != "*")
    classifier = Path(env["CLASSIFIER_PATH"]) if env.get("CLASSIFIER_PATH") else d.classifier_path
    if not classifier.is_absolute():
        classifier = PROJECT_ROOT / classifier
    return Settings(
        groq_api_key=env.get("SPEECH_AND_TRANSLATION_API_KEY") or env.get("GROQ_API_KEY") or None,
        format_model=env.get("FORMAT_MODEL") or d.format_model,
        translation_model=env.get("TRANSLATION_MODEL") or env.get("GROQ_MODEL") or d.translation_model,
        llm_timeout_s=_get_float(env, "LLM_TIMEOUT_S", d.llm_timeout_s),
        max_retries=max(1, _get_int(env, "MAX_RETRIES", d.max_retries)),
        retry_backoff_s=_get_float(env, "RETRY_BACKOFF_S", d.retry_backoff_s),
        piper_model_ar=(env.get("PIPER_MODEL_AR") or d.piper_model_ar).strip(),
        piper_model_en=(env.get("PIPER_MODEL_EN") or d.piper_model_en).strip(),
        stt_model_size=(env.get("STT_MODEL_SIZE") or d.stt_model_size).strip(),
        stt_device=(env.get("STT_DEVICE") or d.stt_device).strip().lower(),
        stt_compute_type=(env.get("STT_COMPUTE_TYPE") or d.stt_compute_type).strip().lower(),
        stt_beam_size=max(1, _get_int(env, "STT_BEAM_SIZE", d.stt_beam_size)),
        stt_vad_filter=_get_bool(env, "STT_VAD_FILTER", d.stt_vad_filter),
        stt_max_duration_s=max(1, _get_int(env, "STT_MAX_DURATION_S", d.stt_max_duration_s)),
        stt_model_dir=env.get("STT_MODEL_DIR") or None,
        stt_local_files_only=_get_bool(env, "STT_LOCAL_FILES_ONLY", d.stt_local_files_only),
        max_audio_upload_bytes=_get_int(env, "MAX_AUDIO_UPLOAD_MB", 25) * 1024 * 1024,
        classifier_path=classifier,
        detection_model=env.get("DETECTION_MODEL") or d.detection_model,
        arabic_rec_model=env.get("ARABIC_REC_MODEL") or d.arabic_rec_model,
        english_rec_model=env.get("ENGLISH_REC_MODEL") or d.english_rec_model,
        reconstruct_max_chars=max(200, _get_int(env, "RECONSTRUCT_MAX_CHARS", d.reconstruct_max_chars)),
        translate_max_chunk_chars=max(200, _get_int(env, "TRANSLATE_CHUNK_CHARS", d.translate_max_chunk_chars)),
        tts_max_chunk_chars=max(50, _get_int(env, "TTS_CHUNK_CHARS", d.tts_max_chunk_chars)),
        ffmpeg_timeout_s=_get_float(env, "FFMPEG_TIMEOUT_S", d.ffmpeg_timeout_s),
        max_image_pixels=_get_int(env, "MAX_IMAGE_PIXELS", d.max_image_pixels),
        max_text_chars=_get_int(env, "MAX_TEXT_CHARS", d.max_text_chars),
        classifier_threshold=_get_float(env, "CLASSIFIER_THRESHOLD", d.classifier_threshold),
        review_threshold=_get_float(env, "REVIEW_THRESHOLD", d.review_threshold),
        ffmpeg_path=env.get("FFMPEG_PATH") or None,
        allow_sklearn_mismatch=env.get("ALLOW_SKLEARN_MISMATCH", "").strip().lower() in ("1", "true", "yes"),
        storage_dir=storage,
        max_upload_bytes=_get_int(env, "MAX_UPLOAD_MB", 10) * 1024 * 1024,
        cors_origins=origins or d.cors_origins,
    )
