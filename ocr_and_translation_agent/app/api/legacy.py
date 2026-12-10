"""The legacy translation endpoints (unchanged contract), as a router shared by translation/main.py and the
unified application. Logic lives in app/api/compat.py."""
from __future__ import annotations

from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app.api.compat import LEGACY_MAX_TEXT_CHARS, CompatError, speak, translate_to_arabic
from app.core.config import Settings


class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=LEGACY_MAX_TEXT_CHARS)


class TranslationResponse(BaseModel):
    arabic_text: str


AUDIO_RESPONSES = {
    200: {"description": "MP3 audio. The input text is returned in the X-Text header (URL-encoded).",
          "content": {"audio/mpeg": {}}}
}


def build_legacy_router(settings: Settings) -> APIRouter:
    router = APIRouter()

    def audio_response(text: str, language: str) -> Response:
        try:
            audio = speak(text, language, settings=settings)
        except CompatError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail)
        return Response(content=audio, media_type="audio/mpeg", headers={"X-Text": quote(text)})

    @router.post("/text-to-speech-en", response_class=Response, responses=AUDIO_RESPONSES,
                 summary="English text to English speech (MP3)")
    def text_to_speech_en(data: TextInput):
        return audio_response(data.text, "en")

    @router.post("/translate-to-ar", response_model=TranslationResponse,
                 summary="Translate English text to Arabic text only")
    def translate_to_ar(data: TextInput):
        try:
            return TranslationResponse(arabic_text=translate_to_arabic(data.text, settings=settings))
        except CompatError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    @router.post("/arabic-text-to-speech", response_class=Response, responses=AUDIO_RESPONSES,
                 summary="Arabic text to Arabic speech (MP3)")
    def arabic_text_to_speech(data: TextInput):
        return audio_response(data.text, "ar")

    return router
