"""Pydantic (v2) request/response schemas. They document the API (OpenAPI) and validate request bodies; the
response models are used for documentation and tests -- the service builds the actual response dicts."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

OutputMode = Literal["all", "text_only", "translation_only", "audio_only"]
MetadataValue = Union[str, int, float, bool]


class TextRequest(BaseModel):
    text: str = Field(..., description="Text to process (Arabic, English or mixed).")
    output_mode: OutputMode = "all"


class SignLanguageRequest(BaseModel):
    """Contract for text produced by the EXTERNAL sign-language recognition system."""
    text: str = Field(..., description="Recognized text (English expected).")
    language: Optional[str] = Field(None, description="Language supplied by the external system, e.g. 'en'.")
    source: Optional[Literal["sign_language"]] = None
    metadata: Optional[Dict[str, MetadataValue]] = Field(None, description="Small scalar values only; sensitive-looking keys are dropped.")
    output_mode: OutputMode = "all"


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class LanguageInfo(_Open):
    code: str
    confidence: Optional[float] = None
    reliable: Optional[bool] = None
    reasons: List[str] = []
    segments: Optional[List[Dict[str, Any]]] = None


class AudioUrls(_Open):
    original: Optional[str] = None
    translated: Optional[str] = None


class ResultBlock(_Open):
    original_text: Optional[str] = None
    raw_ocr_text: Optional[str] = None
    translated_text: Optional[str] = None
    segment_translations: Optional[List[Dict[str, Any]]] = None
    audio: AudioUrls = AudioUrls()
    audio_details: Dict[str, Any] = {}
    ocr: Optional[Dict[str, Any]] = None
    transcription: Optional[Dict[str, Any]] = None  # audio input: language, probability, segments, model, device


class Message(_Open):
    code: str
    message: str
    stage: Optional[str] = None


class ProcessResponse(_Open):
    request_id: Optional[str] = None
    status: Literal["completed", "partial", "failed", "processing"]
    input_type: Optional[str] = None
    output_mode: Optional[str] = None
    language: Optional[LanguageInfo] = None
    results: Optional[ResultBlock] = None
    validation: Optional[Dict[str, Any]] = None
    warnings: List[Message] = []
    errors: List[Message] = []
    metadata: Optional[Dict[str, Any]] = None
