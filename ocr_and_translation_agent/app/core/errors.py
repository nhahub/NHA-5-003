"""Application errors. `public_message` is safe to return to clients; internal detail is not."""
from __future__ import annotations


class AppError(Exception):
    code = "internal_error"
    public_message = "An internal error occurred."

    def __init__(self, detail: str = "", *, code: str = "") -> None:
        super().__init__(detail or self.public_message)
        self.detail = detail  # internal only; never serialize to clients
        if code:  # optional machine-readable code (safe to expose), e.g. "tts_unavailable"
            self.code = code

    def public(self) -> dict:
        return {"code": self.code, "message": self.public_message}


class InvalidImageError(AppError):
    code = "invalid_image"
    public_message = "The uploaded file is not a supported, readable image."


class InvalidInputError(AppError):
    code = "invalid_input"
    public_message = "The provided input is invalid."


class UnsupportedLanguageError(AppError):
    code = "unsupported_language"
    public_message = "The requested language or language pair is not supported."


class ConfigurationError(AppError):
    code = "configuration_error"
    public_message = "The service is not configured correctly."


class ExternalServiceError(AppError):
    code = "external_service_error"
    public_message = "An external service is temporarily unavailable."


class ClassifierMissingError(ConfigurationError):
    code = "classifier_missing"
    public_message = "The OCR script classifier is not available."


class ClassifierIncompatibleError(ConfigurationError):
    code = "classifier_incompatible"
    public_message = "The OCR script classifier is not compatible with this installation."


class InvalidAudioError(AppError):
    code = "invalid_audio"
    public_message = "The uploaded file is not a supported, readable audio file."


class SpeechToTextUnavailableError(ConfigurationError):
    code = "stt_unavailable"
    public_message = "Speech recognition is not available on this server."


class TranscriptionError(ExternalServiceError):
    code = "transcription_failed"
    public_message = "The audio could not be transcribed."
