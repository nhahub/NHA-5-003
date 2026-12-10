"""Unified FastAPI app tests.

  * UnifiedApiWiringTests      - STUBBED fastapi/pydantic (tests/fake_fastapi.py): route table + handler behaviour.
  * RealFastApiTests           - real fastapi TestClient (skipped when fastapi / httpx / python-multipart are missing).
  * SchemaTests                - real pydantic validation of actual service output (skipped without pydantic).
The real-package tests were WRITTEN but NOT RUN in the offline development sandbox.
"""
import asyncio
import importlib
import io
import json
import unittest

from app.api.service import ProcessingService
from tests.fake_langgraph import BACKEND
from tests.graph_fixtures import PNG, box, build_pipeline, llm, make_orchestrator
from tests.helpers import make_settings


def make_service(settings, **kw):
    return ProcessingService(make_orchestrator(settings, backend=BACKEND, **kw), settings)


def english_pipeline(settings):
    return build_pipeline(settings, [box(20, 20), box(20, 100)], {"crop_001": "latin", "crop_002": "latin"},
                          en_texts={"crop_001": "Welcome to the clinic", "crop_002": "Please take a seat"})


class UnifiedApiWiringTests(unittest.TestCase):
    def setUp(self):
        from tests.fake_fastapi import StubbedFastApi
        self.stub = StubbedFastApi()
        self.stub.start()
        self.s = make_settings(retry_backoff_s=0.0)
        self.main = importlib.import_module("app.api.main")
        self.schemas = importlib.import_module("app.api.schemas")
        self.service = make_service(self.s, pipeline=english_pipeline(self.s), llm=llm(
            "Welcome to the clinic\n\nPlease take a seat", "مرحبا", "مرحبا", "مرحبا", "مرحبا"))
        self.app = self.main.create_app(self.s, self.service)
        self.fake = importlib.import_module("tests.fake_fastapi")

    def tearDown(self):
        self.stub.stop()

    def test_route_table(self):
        routes = self.app.routes
        self.assertEqual({p for p in routes if p.startswith("/api/v1")}, {
            "/api/v1/process/image", "/api/v1/process/audio", "/api/v1/process/text", "/api/v1/process/sign-language",
            "/api/v1/requests/{request_id}", "/api/v1/files/{request_id}/audio/{language}/{filename}",
            "/api/v1/health"})
        self.assertEqual({p for p in routes if not p.startswith("/api/v1")},
                         {"/text-to-speech-en", "/translate-to-ar", "/arabic-text-to-speech"})  # legacy kept
        self.assertEqual([self.app.methods[p] for p in ("/api/v1/process/image", "/api/v1/process/audio",
                                                        "/api/v1/process/text", "/api/v1/process/sign-language")],
                         ["POST"] * 4)
        self.assertEqual(self.app.methods["/api/v1/requests/{request_id}"], "GET")

    def test_cors_is_restricted(self):
        cfg = self.app.middleware[0]
        self.assertNotIn("*", cfg["allow_origins"])
        self.assertEqual(cfg["allow_methods"], ["GET", "POST"])

    def test_text_route_delegates_to_the_service(self):
        body = self.schemas.TextRequest(text="Hello, how are you?", output_mode="text_only")
        resp = self.app.routes["/api/v1/process/text"](body)
        self.assertEqual((resp.status_code, resp.content["status"], resp.content["input_type"]), (200, "completed", "text"))
        self.assertIsNone(resp.content["results"]["translated_text"])  # text_only honoured

    def test_image_route_reads_the_upload_and_uses_the_same_orchestrator(self):
        upload = self.fake.UploadFile(io.BytesIO(PNG), "scan.png")
        resp = self.app.routes["/api/v1/process/image"](upload, "all")
        self.assertEqual((resp.status_code, resp.content["status"], resp.content["input_type"]), (200, "completed", "image"))
        bad = self.app.routes["/api/v1/process/image"](self.fake.UploadFile(io.BytesIO(b"junk"), "a.png"), "all")
        self.assertEqual((bad.status_code, bad.content["errors"][0]["code"]), (422, "invalid_image"))

    def test_sign_language_route(self):
        body = self.schemas.SignLanguageRequest(text="Hello, how are you?", language="en", source=None,
                                                metadata={"model": "v2"}, output_mode="all")
        resp = self.app.routes["/api/v1/process/sign-language"](body)
        self.assertEqual((resp.status_code, resp.content["input_type"]), (200, "sign_language"))

    def test_request_status_and_audio_download_routes(self):
        created = self.app.routes["/api/v1/process/text"](self.schemas.TextRequest(text="Hello, how are you?")).content
        rid = created["request_id"]
        got = self.app.routes["/api/v1/requests/{request_id}"](rid)
        self.assertEqual((got.status_code, got.content["status"]), (200, "completed"))
        self.assertEqual(self.app.routes["/api/v1/requests/{request_id}"]("req-doesnotexist").status_code, 404)
        _, _, _, _, _, _, lang, name = created["results"]["audio"]["original"].split("/")
        file_resp = self.app.routes["/api/v1/files/{request_id}/audio/{language}/{filename}"](rid, lang, name)
        self.assertEqual((file_resp.media_type, file_resp.headers["X-Content-Type-Options"]), ("audio/mpeg", "nosniff"))
        for args in ((rid, lang, "../../result.json"), (rid, "fr", name), ("req-doesnotexist", lang, name)):
            with self.assertRaises(self.fake.HTTPException) as cm:
                self.app.routes["/api/v1/files/{request_id}/audio/{language}/{filename}"](*args)
            self.assertEqual(cm.exception.status_code, 404)

    def test_validation_errors_use_the_unified_shape_without_echoing_input(self):
        handler = self.app.handlers[self.fake.RequestValidationError]
        resp = asyncio.run(handler(None, self.fake.RequestValidationError("secret input value")))
        self.assertEqual((resp.status_code, resp.content["status"], resp.content["errors"][0]["code"]),
                         (422, "failed", "invalid_input"))
        self.assertNotIn("secret input value", json.dumps(resp.content))

    def test_health(self):
        self.assertEqual(self.app.routes["/api/v1/health"](), {"status": "ok"})

    def test_routes_contain_no_business_logic(self):
        from pathlib import Path
        source = Path("app/api/main.py").read_text(encoding="utf-8")
        for needle in ("translate_text", "generate_speech", "detect_language", "reconstruct_text", "validate_image"):
            self.assertNotIn(needle, source)


class AudioRouteWiringTests(unittest.TestCase):
    """/api/v1/process/audio wiring on STUBBED fastapi (not real FastAPI behaviour)."""

    def setUp(self):
        from tests.fake_fastapi import StubbedFastApi
        from tests.graph_fixtures import FakeStt
        from tests.test_stt import wav_bytes
        self.stub = StubbedFastApi()
        self.stub.start()
        self.s = make_settings(retry_backoff_s=0.0)
        self.wav = wav_bytes()
        self.stt = FakeStt()
        service = make_service(self.s, stt=self.stt, llm=llm("مرحبا"))
        self.app = importlib.import_module("app.api.main").create_app(self.s, service)
        self.fake = importlib.import_module("tests.fake_fastapi")

    def tearDown(self):
        self.stub.stop()

    def test_route_is_a_post_and_runs_the_shared_workflow(self):
        self.assertEqual(self.app.methods["/api/v1/process/audio"], "POST")
        upload = self.fake.UploadFile(io.BytesIO(self.wav), "speech.wav", "audio/wav")
        resp = self.app.routes["/api/v1/process/audio"](upload, "all", None)
        self.assertEqual((resp.status_code, resp.content["input_type"], resp.content["status"]), (200, "audio", "completed"))
        self.assertEqual(resp.content["results"]["transcription"]["language"], "en")

    def test_language_and_content_type_reach_the_service(self):
        upload = self.fake.UploadFile(io.BytesIO(self.wav), "speech.wav", "audio/wav")
        self.app.routes["/api/v1/process/audio"](upload, "text_only", "en")
        self.assertEqual(self.stt.calls[0][1], "en")
        bad = self.app.routes["/api/v1/process/audio"](self.fake.UploadFile(io.BytesIO(self.wav), "a.wav", "image/png"), "all", None)
        self.assertEqual((bad.status_code, bad.content["errors"][0]["code"]), (415, "unsupported_audio_type"))
        junk = self.app.routes["/api/v1/process/audio"](self.fake.UploadFile(io.BytesIO(b"junk"), "a.wav", "audio/wav"), "all", None)
        self.assertEqual((junk.status_code, junk.content["errors"][0]["code"]), (422, "invalid_audio"))

    def test_the_route_contains_no_stt_or_tts_logic(self):
        from pathlib import Path
        source = Path("app/api/main.py").read_text(encoding="utf-8")
        for needle in ("transcribe", "faster_whisper", "synthesize", "texttospeech"):
            self.assertNotIn(needle, source.replace("process_audio", "").replace("Whisper speech-to-text", ""))


def _has(*modules):
    for m in modules:
        try:
            importlib.import_module(m)
        except Exception:
            return False
    return True


@unittest.skipUnless(_has("fastapi", "fastapi.testclient", "httpx", "multipart"),
                     "fastapi + httpx + python-multipart not installed: real HTTP tests not run")
class RealFastApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        self.s = make_settings(retry_backoff_s=0.0)
        service = make_service(self.s, pipeline=english_pipeline(self.s),
                               llm=llm("Welcome to the clinic\n\nPlease take a seat", "مرحبا", "مرحبا", "مرحبا"))
        self.client = TestClient(importlib.import_module("app.api.main").create_app(self.s, service))

    def test_openapi_generation_works(self):
        r = self.client.get("/openapi.json")
        self.assertEqual(r.status_code, 200)
        self.assertIn("/api/v1/process/image", r.json()["paths"])

    def test_text_sign_language_status_and_audio(self):
        r = self.client.post("/api/v1/process/text", json={"text": "Hello, how are you?"})
        self.assertEqual((r.status_code, r.json()["status"]), (200, "completed"))
        r2 = self.client.post("/api/v1/process/sign-language", json={"text": "Hello, how are you?", "language": "en"})
        self.assertEqual(r2.json()["input_type"], "sign_language")
        rid = r.json()["request_id"]
        self.assertEqual(self.client.get(f"/api/v1/requests/{rid}").json()["status"], "completed")
        audio = self.client.get(r.json()["results"]["audio"]["original"])
        self.assertEqual((audio.status_code, audio.headers["content-type"]), (200, "audio/mpeg"))
        self.assertEqual(self.client.get(f"/api/v1/files/{rid}/audio/en/..%2f..%2fresult.json").status_code, 404)

    def test_image_upload(self):
        r = self.client.post("/api/v1/process/image", files={"file": ("scan.png", PNG, "image/png")},
                             data={"output_mode": "all"})
        self.assertEqual((r.status_code, r.json()["input_type"]), (200, "image"))
        bad = self.client.post("/api/v1/process/image", files={"file": ("a.exe", PNG, "application/octet-stream")})
        self.assertEqual(bad.status_code, 415)

    def test_audio_upload(self):
        from fastapi.testclient import TestClient
        from tests.graph_fixtures import FakeStt
        from tests.test_stt import wav_bytes
        service = make_service(self.s, stt=FakeStt(), llm=llm("مرحبا"))
        client = TestClient(importlib.import_module("app.api.main").create_app(self.s, service))
        r = client.post("/api/v1/process/audio", files={"file": ("speech.wav", wav_bytes(), "audio/wav")},
                        data={"output_mode": "all", "language": "en"})
        self.assertEqual((r.status_code, r.json()["input_type"], r.json()["status"]), (200, "audio", "completed"))
        self.assertEqual(r.json()["results"]["transcription"]["language"], "en")
        bad = client.post("/api/v1/process/audio", files={"file": ("notes.txt", b"hello", "text/plain")})
        self.assertEqual(bad.status_code, 415)

    def test_malformed_body_gets_the_unified_error_shape(self):
        r = self.client.post("/api/v1/process/text", json={"nope": 1})
        self.assertEqual((r.status_code, r.json()["errors"][0]["code"]), (422, "invalid_input"))
        r = self.client.post("/api/v1/process/text", json={"text": "Hello", "output_mode": "mp3"})
        self.assertEqual(r.status_code, 422)

    def test_legacy_endpoints_still_mounted(self):
        self.assertEqual(self.client.post("/translate-to-ar", json={"text": ""}).status_code, 422)


@unittest.skipUnless(_has("pydantic"), "pydantic not installed: schema validation not run")
class SchemaTests(unittest.TestCase):
    def test_actual_service_outputs_validate_against_the_response_schema(self):
        from app.api.schemas import ProcessResponse, SignLanguageRequest, TextRequest
        s = make_settings(retry_backoff_s=0.0)
        svc = make_service(s, pipeline=english_pipeline(s), llm=llm("مرحبا", "x", "y"))
        outcomes = [svc.process_text("Hello, how are you?"), svc.process_text(""), svc.process_image(b"junk", "a.png"),
                    svc.get_request("req-doesnotexist")]
        for out in outcomes:
            ProcessResponse(**out.body)
        TextRequest(text="hi", output_mode="all")
        SignLanguageRequest(text="hi", language="en", metadata={"a": 1})
        with self.assertRaises(Exception):
            TextRequest(text="hi", output_mode="mp3")


if __name__ == "__main__":
    unittest.main()
