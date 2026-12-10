"""Legacy API (kept for backward compatibility): same three endpoints, request and response shapes as before.

    POST /text-to-speech-en     {"text": "..."} -> audio/mpeg (input text URL-encoded in the X-Text header)
    POST /translate-to-ar       {"text": "..."} -> {"arabic_text": "..."}
    POST /arabic-text-to-speech {"text": "..."} -> audio/mpeg

The routes are defined once in app/api/legacy.py and are ALSO mounted by the unified application
(`uvicorn main:app`). This file remains runnable on its own, from the PROJECT ROOT:
    uvicorn translation.main:app --reload
Configuration comes from <project root>/.env (the old translation/.env is no longer read).

Note: this module defines a variable named `app` (the FastAPI instance) while also importing the `app` package;
all package imports are done above it, so do not add `import app.xxx` statements below.
"""
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # allow `uvicorn main:app` from inside translation/ as well
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from app.api.legacy import TextInput, TranslationResponse, build_legacy_router  # noqa: E402,F401
from app.core.config import load_settings  # noqa: E402

logger = logging.getLogger("uvicorn.error")
settings = load_settings()
if not settings.groq_api_key:
    logger.warning("GROQ_API_KEY is not set: /translate-to-ar will return 503 until it is added to .env")

app = FastAPI(title="Text Processing, Translation & Audio Pipeline API", version="5.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),  # from CORS_ORIGINS (no wildcard)
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Text"],
)
app.include_router(build_legacy_router(settings))
