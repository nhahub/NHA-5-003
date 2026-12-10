import json
import unittest

from app.api.service import API_PREFIX, ProcessingService
from app.core.storage import create_request, write_text_atomic
from tests.fake_langgraph import BACKEND
from tests.graph_fixtures import PNG, box, build_pipeline, llm, make_orchestrator, make_provider
from tests.helpers import make_settings, llm_error


class ServiceBase(unittest.TestCase):
    def setUp(self):
        self.s = make_settings(retry_backoff_s=0.0)

    def service(self, **kw):
        return ProcessingService(make_orchestrator(self.s, backend=BACKEND, **kw), self.s)

    def english_pipeline(self):
        return build_pipeline(self.s, [box(20, 20), box(20, 100)], {"crop_001": "latin", "crop_002": "latin"},
                              en_texts={"crop_001": "Welcome to the clinic", "crop_002": "Please take a seat"})


class ProcessEndpointsTests(ServiceBase):
    def test_text_completed_200_with_urls_instead_of_paths(self):
        out = self.service(llm=llm("مرحبا")).process_text("Hello, how are you?")
        self.assertEqual((out.status_code, out.body["status"]), (200, "completed"))
        audio = out.body["results"]["audio"]
        rid = out.body["request_id"]
        self.assertEqual(audio["original"].split("/")[:5], ["", "api", "v1", "files", rid])
        self.assertTrue(audio["translated"].endswith(".mp3") and "/audio/ar/" in audio["translated"])
        dumped = json.dumps(out.body, ensure_ascii=False)
        self.assertNotIn(str(self.s.storage_dir), dumped)
        self.assertNotIn("\\", dumped)

    def test_image_upload_flows_through_the_same_orchestrator(self):
        out = self.service(pipeline=self.english_pipeline(),
                           llm=llm("Welcome to the clinic\n\nPlease take a seat", "ترجمة")
                           ).process_image(PNG, "My Scan (1).png")
        self.assertEqual((out.status_code, out.body["status"], out.body["input_type"]), (200, "completed", "image"))
        self.assertEqual(len(out.body["results"]["ocr"]["crops"]), 2)
        self.assertNotIn("image_path", json.dumps(out.body))
        rid = out.body["request_id"]
        names = [p.name for p in (self.s.storage_dir / rid / "uploads").iterdir()]
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].endswith("-My_Scan__1_.png"))

    def test_sign_language_contract(self):
        out = self.service(llm=llm("مرحبا، كيف حالك؟")).process_sign_language(
            "Hello, how are you?", "en", "sign_language", {"model": "v2", "api_key": "SECRET", "frames": 3})
        self.assertEqual((out.status_code, out.body["status"], out.body["input_type"]), (200, "completed", "sign_language"))
        self.assertEqual(out.body["metadata"]["input_metadata"], {"model": "v2", "frames": 3})  # api_key dropped
        self.assertNotIn("SECRET", json.dumps(out.body))
        self.assertIn("metadata_keys_dropped", [w["code"] for w in out.body["warnings"]])

    def test_partial_result_is_200_with_status_partial(self):
        out = self.service(llm=llm(*[llm_error()] * 3)).process_text("Hello, how are you?")
        self.assertEqual((out.status_code, out.body["status"]), (200, "partial"))
        self.assertEqual(out.body["errors"][0]["code"], "translation_unavailable")
        self.assertTrue(out.body["errors"][0]["message"])

    def test_http_status_mapping_for_failures(self):
        svc = self.service(llm=llm())
        cases = [(lambda: svc.process_text(""), 422, "empty_text"),
                 (lambda: svc.process_text("Hello", "mp3"), 422, "invalid_output_mode"),
                 (lambda: svc.process_text(None), 422, "invalid_input"),
                 (lambda: svc.process_sign_language("Hello", "fr"), 422, "unsupported_language"),
                 (lambda: svc.process_sign_language(123), 422, "invalid_input"),
                 (lambda: svc.process_sign_language("Hello", source="camera"), 422, "invalid_input"),
                 (lambda: svc.process_image(PNG, "a.png", "mp3"), 422, "invalid_output_mode"),
                 (lambda: svc.process_image(b"not an image", "a.png"), 422, "invalid_image"),
                 (lambda: svc.process_image(PNG, "a.exe"), 415, "unsupported_image_type"),
                 (lambda: svc.process_image(PNG + b"x" * (self.s.max_upload_bytes + 1), "a.png"), 413, "file_too_large")]
        for call, status, code in cases:
            out = call()
            self.assertEqual((out.status_code, out.body["status"], out.body["errors"][0]["code"]),
                             (status, "failed", code), code)

    def test_invalid_upload_is_still_recorded_for_status_lookup(self):
        out = self.service(llm=llm()).process_image(b"junk", "a.png")
        stored = self.service(llm=llm()).get_request(out.body["request_id"])
        self.assertEqual((stored.status_code, stored.body["status"]), (200, "failed"))

    def test_missing_ocr_engine_is_503_and_not_leaked(self):
        from tests.test_graph_workflows import FlakyPipeline
        svc = self.service(pipeline=FlakyPipeline(exc=ImportError("No module named paddleocr"), failures=99), llm=llm())
        out = svc.process_image(PNG, "a.png")
        self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (503, "ocr_unavailable"))
        self.assertNotIn("paddleocr", json.dumps(out.body))

    def test_missing_classifier_is_503(self):
        from app.core.errors import ClassifierMissingError
        from tests.test_graph_workflows import FlakyPipeline
        svc = self.service(pipeline=FlakyPipeline(exc=ClassifierMissingError("/secret/models/x.joblib"), failures=99),
                           llm=llm())
        out = svc.process_image(PNG, "a.png")
        self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (503, "classifier_missing"))
        self.assertNotIn("/secret", json.dumps(out.body))

    def test_unexpected_internal_error_is_500_and_not_leaked(self):
        out = self.service(llm=llm()).process_image(PNG, "a.png")  # fixture pipeline factory raises AssertionError
        self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (500, "ocr_failed"))
        self.assertNotIn("must not be built", json.dumps(out.body))


class StatusAndFilesTests(ServiceBase):
    def test_get_request_returns_stored_result_with_urls(self):
        svc = self.service(llm=llm("مرحبا"))
        created = svc.process_text("Hello, how are you?")
        fetched = svc.get_request(created.body["request_id"])
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.body["results"]["audio"], created.body["results"]["audio"])
        self.assertEqual(fetched.body["status"], "completed")

    def test_unknown_and_malformed_request_ids_are_404_and_create_nothing(self):
        svc = self.service(llm=llm())
        before = set(self.s.storage_dir.iterdir()) if self.s.storage_dir.exists() else set()
        for rid in ("req-doesnotexist", "../../etc", "x", ""):
            out = svc.get_request(rid)
            self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (404, "request_not_found"), rid)
        after = set(self.s.storage_dir.iterdir()) if self.s.storage_dir.exists() else set()
        self.assertEqual(before, after)

    def test_request_in_progress_is_reported_as_processing(self):
        rid = create_request(self.s)
        out = self.service(llm=llm()).get_request(rid)
        self.assertEqual((out.status_code, out.body), (200, {"request_id": rid, "status": "processing"}))

    def test_audio_file_resolution_is_safe(self):
        svc = self.service(llm=llm("مرحبا", "صباح الخير"))
        out = svc.process_text("Hello, how are you?")
        rid = out.body["request_id"]
        url = out.body["results"]["audio"]["translated"]
        _, _, _, _, _, _, lang, name = url.split("/")
        path = svc.resolve_audio_file(rid, lang, name)
        self.assertTrue(path.is_file() and path.suffix == ".mp3")
        other = svc.process_text("Good morning, how are you?").body["request_id"]
        bad = [(rid, "fr", name), (rid, "en", name), (rid, lang, "../../result.json"), (rid, lang, "..%2Fx.mp3"),
               (rid, lang, "result.json"), (rid, lang, name + "/"), (other, lang, name), ("../x", lang, name),
               ("req-doesnotexist", lang, name), (rid, lang, ""), (rid, lang, "a" * 200 + ".mp3")]
        for args in bad:
            self.assertIsNone(svc.resolve_audio_file(*args), args)

    def test_symlinked_audio_file_is_not_served(self):
        import os
        if os.name == "nt":
            self.skipTest("symlinks need privileges on Windows")
        svc = self.service(llm=llm())
        rid = create_request(self.s)
        secret = self.s.storage_dir / "secret.mp3"
        secret.write_bytes(b"secret")
        folder = self.s.storage_dir / rid / "audio" / "en"
        folder.mkdir(parents=True)
        (folder / "link.mp3").symlink_to(secret)
        self.assertIsNone(svc.resolve_audio_file(rid, "en", "link.mp3"))

    def test_results_from_different_requests_never_mix(self):
        svc = self.service(llm=llm("أ", "ب"))
        a = svc.process_text("Hello, how are you?").body
        b = svc.process_text("Good morning, how are you?").body
        self.assertNotEqual(svc.get_request(a["request_id"]).body["results"]["translated_text"],
                            svc.get_request(b["request_id"]).body["results"]["translated_text"])


if __name__ == "__main__":
    unittest.main()


class AudioEndpointTests(ServiceBase):
    """POST /api/v1/process/audio logic. Whisper and Google TTS are FAKES here."""

    def audio_service(self, stt=None, **kw):
        from tests.graph_fixtures import FakeStt
        kw.setdefault("llm", llm("مرحبا"))
        return self.service(stt=stt if stt is not None else FakeStt(), **kw)

    def wav(self):
        from tests.test_stt import wav_bytes
        return wav_bytes()

    def test_audio_upload_completes_through_the_shared_workflow(self):
        out = self.audio_service().process_audio(self.wav(), "My Voice (1).wav", content_type="audio/wav")
        self.assertEqual((out.status_code, out.body["status"], out.body["input_type"]), (200, "completed", "audio"))
        results = out.body["results"]
        self.assertEqual((results["original_text"], results["translated_text"]), ("Hello, how are you?", "مرحبا"))
        self.assertEqual(results["transcription"]["language"], "en")
        self.assertTrue(results["audio"]["original"].startswith(f"{API_PREFIX}/files/{out.body['request_id']}/audio/en/"))
        dumped = json.dumps(out.body, ensure_ascii=False)
        self.assertNotIn(str(self.s.storage_dir), dumped)
        self.assertNotIn("My_Voice", dumped)
        names = [p.name for p in (self.s.storage_dir / out.body["request_id"] / "uploads").iterdir()]
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].endswith("-My_Voice__1_.wav"))

    def test_status_lookup_and_audio_download_work_for_audio_requests(self):
        svc = self.audio_service()
        created = svc.process_audio(self.wav(), "a.wav")
        fetched = svc.get_request(created.body["request_id"])
        self.assertEqual((fetched.status_code, fetched.body["results"]["transcription"]["language"]), (200, "en"))
        _, _, _, _, rid, _, lang, name = created.body["results"]["audio"]["translated"].split("/")
        self.assertTrue(svc.resolve_audio_file(rid, lang, name).is_file())

    def test_content_type_rules(self):
        ok_types = ("audio/wav", "audio/mpeg", "audio/webm;codecs=opus", "application/octet-stream", "video/webm", None)
        svc = self.audio_service(llm=llm(*["ترجمة"] * len(ok_types)))  # one translation per accepted request
        for ok in ok_types:
            self.assertEqual(svc.process_audio(self.wav(), "a.wav", content_type=ok).status_code, 200, ok)
        before = set(self.s.storage_dir.iterdir())
        for bad in ("image/png", "text/plain", "application/pdf"):
            out = svc.process_audio(self.wav(), "a.wav", content_type=bad)
            self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (415, "unsupported_audio_type"), bad)
        self.assertEqual(set(self.s.storage_dir.iterdir()), before)  # rejected before anything was stored

    def test_file_validation_failures_and_status_codes(self):
        svc = self.audio_service()
        cases = [(lambda: svc.process_audio(self.wav(), "a.exe"), 415, "unsupported_audio_type"),
                 (lambda: svc.process_audio(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "a.wav"), 422, "invalid_audio"),
                 (lambda: svc.process_audio(b"", "a.wav"), 422, "invalid_audio"),
                 (lambda: svc.process_audio(self.wav(), "a.wav", output_mode="mp3"), 422, "invalid_output_mode"),
                 (lambda: svc.process_audio(self.wav(), "a.wav", language="fr"), 422, "unsupported_language")]
        for call, status, code in cases:
            out = call()
            self.assertEqual((out.status_code, out.body["status"], out.body["errors"][0]["code"]), (status, "failed", code), code)
        from dataclasses import replace
        tiny = ProcessingService(make_orchestrator(replace(self.s, max_audio_upload_bytes=100), backend=BACKEND, llm=llm()),
                                 replace(self.s, max_audio_upload_bytes=100))
        out = tiny.process_audio(self.wav(), "a.wav")
        self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (413, "file_too_large"))

    def test_rejected_upload_is_recorded_for_status_lookup(self):
        svc = self.audio_service()
        out = svc.process_audio(b"%PDF-1.7" + b"0" * 64, "a.wav")
        stored = svc.get_request(out.body["request_id"])
        self.assertEqual((stored.status_code, stored.body["status"], stored.body["errors"][0]["code"]),
                         (200, "failed", "invalid_audio"))

    def test_stt_failures_map_to_http_statuses_without_leaking(self):
        from app.core.errors import InvalidAudioError, InvalidInputError, SpeechToTextUnavailableError
        from tests.graph_fixtures import FakeStt
        cases = [(SpeechToTextUnavailableError("model /secret/dir"), 503, "stt_unavailable"),
                 (InvalidInputError("none", code="no_speech_detected"), 422, "no_speech_detected"),
                 (InvalidAudioError("long", code="audio_too_long"), 422, "audio_too_long"),
                 (InvalidAudioError("corrupt"), 422, "invalid_audio"),
                 (RuntimeError("secret internal"), 500, "transcription_failed")]
        for exc, status, code in cases:
            out = self.audio_service(stt=FakeStt(exc=exc)).process_audio(self.wav(), "a.wav")
            self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (status, code), code)
            self.assertNotIn("secret", json.dumps(out.body))

    def test_no_stt_configured_is_503(self):
        out = self.service(llm=llm()).process_audio(self.wav(), "a.wav")
        self.assertEqual((out.status_code, out.body["errors"][0]["code"]), (503, "stt_unavailable"))

    def test_partial_result_after_a_translation_outage_is_still_200(self):
        out = self.audio_service(llm=llm(*[llm_error()] * 3)).process_audio(self.wav(), "a.wav")
        self.assertEqual((out.status_code, out.body["status"], out.body["results"]["original_text"]),
                         (200, "partial", "Hello, how are you?"))

    def test_spoken_language_hint_is_forwarded(self):
        from tests.graph_fixtures import FakeStt
        stt = FakeStt("مرحبا بكم في خدمة إمكانية الوصول", "ar")
        self.audio_service(stt=stt, llm=llm()).process_audio(self.wav(), "a.wav", language="ar")
        self.assertEqual(stt.calls[0][1], "ar")


