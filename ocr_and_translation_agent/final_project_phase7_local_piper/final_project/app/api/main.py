"""Unified FastAPI application. Routes are thin: validate -> call ProcessingService -> serialize.

    POST /api/v1/process/image          multipart: file, output_mode (default "all")
    POST /api/v1/process/audio          multipart: file (wav/mp3/m4a/ogg/flac/webm...), output_mode, language (optional en|ar)
    POST /api/v1/process/text           JSON: {"text": "...", "output_mode": "all"}
    POST /api/v1/process/sign-language  JSON: {"text": "...", "language": "en", "metadata": {...}, "output_mode": "all"}
    GET  /api/v1/requests/{request_id}  stored status / result
    GET  /api/v1/files/{request_id}/audio/{lang}/{filename}   generated audio (safe route, no arbitrary paths)
    GET  /api/v1/health
plus the three legacy endpoints (/translate-to-ar, /text-to-speech-en, /arabic-text-to-speech), unchanged.

HTTP status: 200 for completed AND partial results (see the `status` field), 4xx for invalid requests,
503 when a required component (OCR engine, classifier, workflow engine) is unavailable.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.legacy import build_legacy_router
from app.api.schemas import ProcessResponse, SignLanguageRequest, TextRequest
from app.api.service import API_PREFIX, ProcessingService
from app.core.config import Settings, load_settings
from app.graph.messages import describe
from app.graph.orchestrator import MasterOrchestrator

RESPONSES = {200: {"model": ProcessResponse}, 413: {"model": ProcessResponse}, 415: {"model": ProcessResponse},
             422: {"model": ProcessResponse}, 503: {"model": ProcessResponse}}


def create_app(settings: Optional[Settings] = None, service: Optional[ProcessingService] = None) -> FastAPI:
    settings = settings or load_settings()
    if service is None:
        service = ProcessingService(MasterOrchestrator.from_settings(settings), settings)

    app = FastAPI(title="Agentic AI Accessibility System", version="1.0")
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["*"], expose_headers=["X-Text"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _exc):  # unified error shape; never echoes the invalid input back
        return JSONResponse(status_code=422, content={
            "request_id": None, "status": "failed",
            "errors": [{"code": "invalid_input", "stage": "request", "message": describe("invalid_input")}]})

    router = APIRouter(prefix=API_PREFIX)

    def reply(outcome) -> JSONResponse:
        return JSONResponse(status_code=outcome.status_code, content=outcome.body)

    # Plain `def` routes: FastAPI runs them in a worker thread, so slow OCR/LLM/TTS calls never block the event loop.
    @router.post("/process/image", responses=RESPONSES, summary="Process an image (OCR -> text -> translation -> audio)")
    def process_image(file: UploadFile = File(...), output_mode: str = Form("all")):
        data = file.file.read(settings.max_upload_bytes + 1)  # bounded read; the service re-checks size and type
        return reply(service.process_image(data, file.filename or "", output_mode))

    @router.post("/process/audio", responses=RESPONSES,
                 summary="Process an audio file (Whisper speech-to-text -> translation -> audio)")
    def process_audio(file: UploadFile = File(...), output_mode: str = Form("all"), language: Optional[str] = Form(None)):
        data = file.file.read(settings.max_audio_upload_bytes + 1)  # bounded read; the service re-checks size and type
        return reply(service.process_audio(data, file.filename or "", output_mode, language, file.content_type))

    @router.post("/process/text", responses=RESPONSES, summary="Process direct text")
    def process_text(body: TextRequest):
        return reply(service.process_text(body.text, body.output_mode))

    @router.post("/process/sign-language", responses=RESPONSES,
                 summary="Process text from the external sign-language recognition system")
    def process_sign_language(body: SignLanguageRequest):
        return reply(service.process_sign_language(body.text, body.language, body.source, body.metadata,
                                                   body.output_mode))

    @router.get("/requests/{request_id}", responses=RESPONSES, summary="Stored status and results of a request")
    def get_request(request_id: str):
        return reply(service.get_request(request_id))

    @router.get("/files/{request_id}/audio/{language}/{filename}", summary="Download a generated audio file")
    def get_audio(request_id: str, language: str, filename: str):
        path = service.resolve_audio_file(request_id, language, filename)
        if path is None:
            raise HTTPException(status_code=404, detail="File not found.")
        return FileResponse(path, media_type="audio/mpeg", headers={"X-Content-Type-Options": "nosniff"})

    @router.get("/health", summary="Liveness check")
    def health():
        return {"status": "ok"}

    app.include_router(router)
    app.include_router(build_legacy_router(settings))
    return app
