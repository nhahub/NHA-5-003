"""End-to-end tests of the Master Orchestrator.

The SAME suite runs twice:
  * FakeBackendWorkflowTests      - against tests/fake_langgraph.py (always runs; offline)
  * RealLangGraphWorkflowTests    - against the real `langgraph` package (skipped when it is not installed)
External services (Groq, gTTS) and OCR models are fakes in both cases: these tests do not prove real-service behaviour.
"""
import json
import unittest

from app.core.errors import ClassifierMissingError
from tests.fake_langgraph import BACKEND
from tests.graph_fixtures import (build_pipeline, box, image_request, llm, make_orchestrator, make_provider,
                                  png_with_corrupt_content, text_request)
from tests.helpers import FakeProvider, llm_error, make_settings

try:
    import langgraph  # noqa: F401
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


def step_names(result):
    return [s["name"] for s in result["metadata"]["processing_steps"]]


class FlakyPipeline:
    def __init__(self, inner=None, exc=None, failures=0):
        self.inner, self.exc, self.failures, self.calls = inner, exc, failures, 0

    def run(self, image_path, request_id):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return self.inner.run(image_path, request_id)


class WorkflowSuite:
    backend = None

    def setUp(self):
        self.s = make_settings(retry_backoff_s=0.0)

    def orch(self, **kw):
        return make_orchestrator(self.s, backend=self.backend, **kw)

    def english_pipeline(self):
        return build_pipeline(self.s, [box(20, 20), box(20, 100)], {"crop_001": "latin", "crop_002": "latin"},
                              en_texts={"crop_001": "Welcome to the clinic", "crop_002": "Please take a seat"})

    # ---------------------------------------------------------------- integration: image
    def test_english_image_full_workflow_all_outputs(self):
        model = llm("Welcome to the clinic\n\nPlease take a seat", "مرحبا بكم في العيادة")
        provider = make_provider()
        r = self.orch(pipeline=self.english_pipeline(), llm=model, provider=provider).run(image_request(self.s))
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["input_type"], "image")
        self.assertEqual((r["language"]["code"], r["language"]["reliable"]), ("en", True))
        self.assertEqual(r["results"]["original_text"], "Welcome to the clinic\n\nPlease take a seat")
        self.assertEqual(r["results"]["raw_ocr_text"], "Welcome to the clinic\n\nPlease take a seat")
        self.assertEqual(r["results"]["translated_text"], "مرحبا بكم في العيادة")
        audio = r["results"]["audio"]
        self.assertTrue(audio["original"].startswith("audio/en/") and audio["translated"].startswith("audio/ar/"))
        self.assertEqual(r["errors"], [])
        self.assertEqual(step_names(r), ["validate_input", "run_ocr", "reconstruct", "validate_text",
                                         "detect_language", "plan_tasks", "translate", "speak"])  # assemble_output builds this list
        base = self.s.storage_dir / r["request_id"]
        for rel in ("uploads", "ocr/ocr_results.json", "text/raw_ocr.txt", "text/final_text.txt",
                    "text/translation.json", "result.json", audio["original"], audio["translated"]):
            self.assertTrue((base / rel).exists(), rel)
        self.assertEqual(json.loads((base / "result.json").read_text(encoding="utf-8"))["status"], "completed")

    def test_arabic_image_original_text_and_arabic_audio_only(self):
        pipe = build_pipeline(self.s, [box(300, 20), box(300, 100)], {"crop_001": "arabic", "crop_002": "arabic"},
                              ar_texts={"crop_001": "مرحبا بكم", "crop_002": "في خدمة الوصول"})
        model = llm("مرحبا بكم\n\nفي خدمة الوصول")
        r = self.orch(pipeline=pipe, llm=model).run(image_request(self.s))
        self.assertEqual((r["status"], r["language"]["code"]), ("completed", "ar"))
        self.assertIsNone(r["results"]["translated_text"])
        self.assertTrue(r["results"]["audio"]["original"].startswith("audio/ar/"))
        self.assertIsNone(r["results"]["audio"]["translated"])
        self.assertEqual(len(model.calls), 1)  # only reconstruction: Arabic is never translated

    def test_mixed_image_translates_only_english_segment(self):
        pipe = build_pipeline(self.s, [box(20, 20, 300), box(340, 20, 200)], {"crop_001": "latin", "crop_002": "arabic"},
                              en_texts={"crop_001": "Welcome to the clinic"}, ar_texts={"crop_002": "مرحبا بكم"})
        model = llm("Welcome to the clinic مرحبا بكم", "مرحبا بالعيادة")
        r = self.orch(pipeline=pipe, llm=model).run(image_request(self.s))
        self.assertEqual((r["status"], r["language"]["code"]), ("completed", "mixed"))
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[1]["user"], "Welcome to the clinic")
        self.assertEqual(r["results"]["translated_text"], "مرحبا بالعيادة مرحبا بكم")
        self.assertEqual(r["results"]["original_text"], "Welcome to the clinic مرحبا بكم")
        self.assertEqual([s["language"] for s in r["language"]["segments"]], ["en", "ar"])
        self.assertIn("mixed_original_audio_not_generated", [w["code"] for w in r["warnings"]])
        self.assertIsNone(r["results"]["audio"]["original"])
        self.assertTrue(r["results"]["audio"]["translated"])

    def test_numeric_only_image_has_unknown_language_and_no_translation_or_audio(self):
        pipe = build_pipeline(self.s, [box(20, 20)], {"crop_001": "numeric"},
                              ar_texts={"crop_001": "12345"}, en_texts={"crop_001": "12345"})
        model, provider = llm("12345"), make_provider()
        r = self.orch(pipeline=pipe, llm=model, provider=provider).run(image_request(self.s))
        self.assertEqual((r["status"], r["language"]["code"]), ("completed", "unknown"))
        self.assertEqual(r["results"]["original_text"], "12345")
        self.assertIsNone(r["results"]["translated_text"])
        self.assertEqual((len(model.calls), provider.calls), (1, []))
        self.assertIn("language_unknown", [w["code"] for w in r["warnings"]])
        self.assertTrue(r["results"]["ocr"]["crops"][0]["comparison_performed"])  # numeric: both models compared

    # ---------------------------------------------------------------- integration: text / sign language
    def test_direct_english_text_skips_ocr(self):
        r = self.orch(llm=llm("مرحبا، كيف حالك؟")).run(text_request("Hello, how are you?"))
        self.assertEqual((r["status"], r["input_type"]), ("completed", "text"))
        self.assertNotIn("run_ocr", step_names(r))
        self.assertEqual(r["metadata"]["skipped_steps"], ["run_ocr", "reconstruct", "validate_text", "transcribe_audio"])
        self.assertEqual(r["results"]["translated_text"], "مرحبا، كيف حالك؟")
        self.assertTrue(r["results"]["audio"]["original"].startswith("audio/en/"))
        self.assertTrue(r["results"]["audio"]["translated"].startswith("audio/ar/"))
        self.assertIsNone(r["results"]["raw_ocr_text"])
        self.assertIsNone(r["results"]["ocr"])

    def test_sign_language_text_uses_same_pipeline_without_ocr(self):
        req = text_request("Hello, how are you?", input_type="sign_language", language_hint="en",
                           metadata={"model": "signnet-v2", "frames": 48})
        r = self.orch(llm=llm("مرحبا، كيف حالك؟")).run(req)
        self.assertEqual((r["status"], r["input_type"]), ("completed", "sign_language"))
        self.assertNotIn("run_ocr", step_names(r))
        self.assertEqual(r["results"]["original_text"], "Hello, how are you?")
        self.assertEqual(r["results"]["translated_text"], "مرحبا، كيف حالك؟")
        self.assertEqual(r["metadata"]["input_metadata"], {"model": "signnet-v2", "frames": 48})

    def test_direct_arabic_text_no_translation(self):
        model = llm()
        r = self.orch(llm=model).run(text_request("مرحبا بكم في خدمة إمكانية الوصول"))
        self.assertEqual((r["status"], r["language"]["code"], model.calls), ("completed", "ar", []))
        self.assertTrue(r["results"]["audio"]["original"].startswith("audio/ar/"))

    def test_direct_mixed_text_avoids_duplicate_arabic_translation(self):
        model = llm("مرحبا بالعيادة")
        r = self.orch(llm=model).run(text_request("Welcome to the clinic مرحبا بكم"))
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0]["user"], "Welcome to the clinic")
        self.assertEqual(r["results"]["translated_text"], "مرحبا بالعيادة مرحبا بكم")
        self.assertEqual(r["results"]["segment_translations"][0]["source"], "Welcome to the clinic")

    # ---------------------------------------------------------------- output modes
    def test_output_modes(self):
        cases = {"text_only": (False, False), "translation_only": (True, False), "audio_only": (False, True),
                 "all": (True, True)}
        for mode, (has_translation, has_audio) in cases.items():
            provider = make_provider()
            r = self.orch(llm=llm("مرحبا"), provider=provider).run(text_request("Hello, how are you?", mode=mode))
            self.assertEqual(r["status"], "completed", mode)
            self.assertEqual(bool(r["results"]["translated_text"]), has_translation, mode)
            self.assertEqual(bool(r["results"]["audio"]["original"]), has_audio, mode)
            self.assertEqual(bool(r["results"]["audio"]["translated"]), has_audio, mode)
            self.assertEqual(r["results"]["original_text"], "Hello, how are you?", mode)
            self.assertEqual(bool(provider.calls), has_audio, mode)

    def test_audio_only_translates_internally_but_does_not_expose_text(self):
        model = llm("مرحبا")
        r = self.orch(llm=model).run(text_request("Hello, how are you?", mode="audio_only"))
        self.assertEqual(len(model.calls), 1)
        self.assertIsNone(r["results"]["translated_text"])
        self.assertTrue(r["results"]["audio"]["translated"])

    def test_arabic_translation_only_is_a_noop_with_warning(self):
        model = llm()
        r = self.orch(llm=model).run(text_request("مرحبا بكم في خدمة إمكانية الوصول", mode="translation_only"))
        self.assertEqual((r["status"], model.calls), ("completed", []))
        self.assertIn("translation_not_applicable", [w["code"] for w in r["warnings"]])

    # ---------------------------------------------------------------- failures
    def test_ocr_dependency_missing_is_a_clean_failure(self):
        r = self.orch(pipeline=FlakyPipeline(exc=ImportError("No module named paddleocr"), failures=99),
                      llm=llm()).run(image_request(self.s))
        self.assertEqual((r["status"], r["errors"][0]["code"]), ("failed", "ocr_unavailable"))
        self.assertNotIn("paddleocr", json.dumps(r))

    def test_ocr_unexpected_error_is_not_retried_and_not_leaked(self):
        flaky = FlakyPipeline(exc=ValueError("secret internal detail /tmp/x"), failures=99)
        r = self.orch(pipeline=flaky, llm=llm()).run(image_request(self.s))
        self.assertEqual((r["status"], r["errors"][0]["code"], flaky.calls), ("failed", "ocr_failed", 1))
        self.assertNotIn("secret internal detail", json.dumps(r))

    def test_ocr_transient_error_is_retried_then_succeeds(self):
        flaky = FlakyPipeline(self.english_pipeline(), TimeoutError(), failures=2)
        r = self.orch(pipeline=flaky, llm=llm("Welcome to the clinic\n\nPlease take a seat", "ترجمة")
                      ).run(image_request(self.s))
        self.assertEqual((r["status"], flaky.calls), ("completed", 3))

    def test_ocr_persistent_transient_error_fails_after_bounded_retries(self):
        flaky = FlakyPipeline(exc=ConnectionError("down"), failures=99)
        r = self.orch(pipeline=flaky, llm=llm()).run(image_request(self.s))
        self.assertEqual((r["status"], flaky.calls), ("failed", self.s.max_retries))

    def test_missing_classifier_is_reported_with_its_code(self):
        flaky = FlakyPipeline(exc=ClassifierMissingError("path"), failures=99)
        r = self.orch(pipeline=flaky, llm=llm()).run(image_request(self.s))
        self.assertEqual((r["status"], r["errors"][0]["code"]), ("failed", "classifier_missing"))
        self.assertNotIn("path", r["errors"][0]["message"].lower().replace("classifier", ""))

    def test_image_without_readable_text_fails_with_no_text_found(self):
        pipe = build_pipeline(self.s, [box(20, 20)], {"crop_001": "latin"})
        model = llm()
        r = self.orch(pipeline=pipe, llm=model).run(image_request(self.s))
        self.assertEqual((r["status"], r["errors"][0]["code"], model.calls), ("failed", "no_text_found", []))
        self.assertNotIn("translate", step_names(r))

    def test_invalid_image_content(self):
        r = self.orch(llm=llm()).run(png_with_corrupt_content(self.s))
        self.assertEqual((r["status"], r["errors"][0]["code"]), ("failed", "invalid_image"))
        self.assertNotIn("run_ocr", step_names(r))

    def test_groq_failure_during_reconstruction_falls_back_to_raw_ocr(self):
        model = llm(*[llm_error()] * 2, "ترجمة")
        r = self.orch(pipeline=self.english_pipeline(), llm=model).run(image_request(self.s))
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["metadata"]["reconstruction_method"], "fallback")
        self.assertEqual(r["results"]["original_text"], "Welcome to the clinic\n\nPlease take a seat")
        self.assertIn("reconstruction_fell_back_to_raw_ocr", [w["code"] for w in r["warnings"]])

    def test_no_api_key_reconstruction_falls_back_and_translation_is_reported(self):
        r = self.orch(pipeline=self.english_pipeline(), llm="none").run(image_request(self.s))
        self.assertEqual(r["status"], "partial")
        codes = [w["code"] for w in r["warnings"]]
        self.assertIn("llm_unavailable", codes)
        self.assertEqual(r["errors"][0]["code"], "translation_not_configured")
        self.assertTrue(r["results"]["original_text"])
        self.assertTrue(r["results"]["audio"]["original"])  # English audio still produced
        self.assertIsNone(r["results"]["audio"]["translated"])

    def test_invalid_llm_reconstruction_never_reaches_translation(self):
        bad = "Welcome to the hospital\n\nPlease take a seat"
        model = llm(bad, bad, "ترجمة")
        r = self.orch(pipeline=self.english_pipeline(), llm=model).run(image_request(self.s))
        self.assertEqual(r["results"]["original_text"], "Welcome to the clinic\n\nPlease take a seat")
        self.assertEqual(model.calls[2]["user"], "Welcome to the clinic\n\nPlease take a seat")

    def test_translation_failure_is_partial_and_keeps_text_and_english_audio(self):
        r = self.orch(llm=llm(*[llm_error()] * 3)).run(text_request("Hello, how are you?"))
        self.assertEqual((r["status"], r["errors"][0]["code"]), ("partial", "translation_unavailable"))
        self.assertEqual(r["results"]["original_text"], "Hello, how are you?")
        self.assertIsNone(r["results"]["translated_text"])
        self.assertTrue(r["results"]["audio"]["original"])
        self.assertIsNone(r["results"]["audio"]["translated"])
        self.assertIn("arabic_audio_skipped_translation_failed", [w["code"] for w in r["warnings"]])

    def test_tts_failure_is_partial_and_keeps_text_and_translation(self):
        r = self.orch(llm=llm("مرحبا"), provider=make_provider(fail_times=99)).run(text_request("Hello, how are you?"))
        self.assertEqual(r["status"], "partial")
        self.assertEqual([e["code"] for e in r["errors"]], ["tts_unavailable", "tts_unavailable"])
        self.assertEqual(r["results"]["translated_text"], "مرحبا")
        self.assertEqual(r["results"]["audio"], {"original": None, "translated": None})

    def test_partial_mixed_translation_failure_leaves_segments_and_skips_arabic_audio(self):
        provider = make_provider()
        model = llm("مرحبا بالفريق", llm_error(), llm_error(), llm_error())
        r = self.orch(llm=model, provider=provider).run(text_request("Hello team مرحبا بكم Thank you all"))
        self.assertEqual(r["status"], "partial")
        self.assertEqual(r["results"]["translated_text"], "مرحبا بالفريق مرحبا بكم Thank you all")
        self.assertEqual(len(r["results"]["segment_translations"]), 1)
        codes = [w["code"] for w in r["warnings"]]
        self.assertIn("translation_incomplete", codes)
        self.assertIn("arabic_audio_skipped_translation_failed", codes)
        self.assertEqual(provider.calls, [])

    def test_unknown_language_text_preserved_with_warning(self):
        for text in ("12345", "Bonjour, ça va très bien"):
            model, provider = llm(), make_provider()
            r = self.orch(llm=model, provider=provider).run(text_request(text))
            self.assertEqual((r["status"], r["language"]["code"]), ("completed", "unknown"), text)
            self.assertEqual((r["results"]["original_text"], model.calls, provider.calls), (text, [], []), text)
            self.assertIn("language_unknown", [w["code"] for w in r["warnings"]])

    # ---------------------------------------------------------------- invalid input
    def test_empty_and_invalid_inputs(self):
        orch = self.orch(llm=llm())
        for req, code in [(text_request(""), "empty_text"), (text_request("  \n "), "empty_text"),
                          (text_request("x" * (self.s.max_text_chars + 1)), "text_too_long"),
                          (text_request("Hello", mode="mp3"), "invalid_output_mode"),
                          (text_request("Hello", input_type="video"), "invalid_input_type"),
                          (text_request("Hello", input_type="sign_language", language_hint="fr"), "unsupported_language"),
                          (text_request(None), "invalid_input")]:
            r = orch.run(req)
            self.assertEqual((r["status"], r["errors"][0]["code"]), ("failed", code), code)
            self.assertEqual(step_names(r), ["validate_input"], code)  # failed validation short-circuits

    # ---------------------------------------------------------------- isolation / safety
    def test_requests_are_isolated_and_results_contain_no_filesystem_paths(self):
        orch = self.orch(llm=llm("أ", "ب"))
        a, b = orch.run(text_request("Hello, how are you?")), orch.run(text_request("Good morning, how are you?"))
        self.assertNotEqual(a["request_id"], b["request_id"])
        self.assertNotEqual(a["results"]["audio"]["translated"], b["results"]["audio"]["translated"])
        self.assertTrue((self.s.storage_dir / a["request_id"] / "result.json").is_file())
        for r in (a, b):
            dumped = json.dumps(r, ensure_ascii=False)
            self.assertNotIn(str(self.s.storage_dir), dumped)
            self.assertNotIn(".tmp", dumped)

    def test_supplied_request_id_is_validated(self):
        r = self.orch(llm=llm()).run(text_request("Hello", request_id="../../etc"))
        self.assertEqual((r["status"], r["errors"][0]["code"]), ("failed", "invalid_input"))


class FakeBackendWorkflowTests(WorkflowSuite, unittest.TestCase):
    backend = BACKEND


@unittest.skipUnless(HAS_LANGGRAPH, "langgraph is not installed: real-LangGraph run of this suite skipped")
class RealLangGraphWorkflowTests(WorkflowSuite, unittest.TestCase):
    backend = None  # build_graph() loads the real langgraph package


if __name__ == "__main__":
    unittest.main()
