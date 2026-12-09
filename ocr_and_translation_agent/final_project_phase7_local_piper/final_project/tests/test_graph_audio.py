"""Audio as a first-class input of the Master Orchestrator. The SAME suite runs on the fake LangGraph backend (always)
and on the real `langgraph` package (skipped when it is not installed). Whisper is a FAKE provider here: these tests
prove routing, state flow and error propagation, not transcription quality."""
import json
import unittest

from app.core.errors import (InvalidAudioError, InvalidInputError, SpeechToTextUnavailableError,
                             TranscriptionError)
from app.graph.nodes import route_after_transcribe, route_after_validate
from app.graph.state import ProcessRequest
from tests.fake_langgraph import BACKEND
from tests.graph_fixtures import (FakeStt, audio_request, image_request, llm, make_orchestrator, make_provider,
                                  text_request, build_pipeline, box)
from tests.helpers import llm_error, make_settings

try:
    import langgraph  # noqa: F401
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


def steps(result):
    return [s["name"] for s in result["metadata"]["processing_steps"]]


def codes(items):
    return [i["code"] for i in items]


class AudioWorkflowSuite:
    backend = None

    def setUp(self):
        self.s = make_settings(retry_backoff_s=0.0)

    def orch(self, **kw):
        return make_orchestrator(self.s, backend=self.backend, **kw)

    # ---------------------------------------------------------------- routing
    def test_audio_is_routed_to_whisper_and_the_transcript_enters_the_shared_text_pipeline(self):
        stt, model = FakeStt("Hello, how are you?", "en", 0.98), llm("مرحبا، كيف حالك؟")
        r = self.orch(stt=stt, llm=model).run(audio_request(self.s))
        self.assertEqual((r["status"], r["input_type"]), ("completed", "audio"))
        self.assertEqual(steps(r), ["validate_input", "transcribe_audio", "detect_language", "plan_tasks", "translate", "speak"])
        self.assertEqual(r["metadata"]["skipped_steps"], ["run_ocr", "reconstruct", "validate_text"])  # OCR path untouched
        self.assertEqual(len(stt.calls), 1)
        self.assertEqual(r["results"]["original_text"], "Hello, how are you?")
        self.assertIsNone(r["results"]["raw_ocr_text"])
        self.assertIsNone(r["results"]["ocr"])
        tr = r["results"]["transcription"]
        self.assertEqual((tr["language"], tr["language_probability"], tr["model"], tr["device"]), ("en", 0.98, "small", "cpu"))
        self.assertEqual(len(tr["segments"]), 2)
        self.assertEqual((tr["segments"][0]["start"], tr["segments"][1]["end"]), (0.0, 3.2))

    def test_english_audio_follows_the_english_workflow(self):
        r = self.orch(stt=FakeStt("Hello, how are you?"), llm=llm("مرحبا، كيف حالك؟")).run(audio_request(self.s))
        self.assertEqual((r["language"]["code"], r["results"]["translated_text"]), ("en", "مرحبا، كيف حالك؟"))
        self.assertTrue(r["results"]["audio"]["original"].startswith("audio/en/"))
        self.assertTrue(r["results"]["audio"]["translated"].startswith("audio/ar/"))

    def test_arabic_audio_follows_the_arabic_workflow_without_translation(self):
        model = llm()
        r = self.orch(stt=FakeStt("مرحبا بكم في خدمة إمكانية الوصول", "ar", 0.99), llm=model).run(audio_request(self.s))
        self.assertEqual((r["status"], r["language"]["code"], model.calls), ("completed", "ar", []))
        self.assertIsNone(r["results"]["translated_text"])
        self.assertTrue(r["results"]["audio"]["original"].startswith("audio/ar/"))
        self.assertIsNone(r["results"]["audio"]["translated"])
        self.assertEqual(r["results"]["transcription"]["language"], "ar")

    def test_mixed_transcription_follows_the_existing_mixed_logic(self):
        model = llm("مرحبا بالعيادة")
        r = self.orch(stt=FakeStt("Welcome to the clinic مرحبا بكم", "en", 0.7), llm=model).run(audio_request(self.s))
        self.assertEqual((r["status"], r["language"]["code"]), ("completed", "mixed"))
        self.assertEqual([c["user"] for c in model.calls], ["Welcome to the clinic"])  # only the English segment is translated
        self.assertEqual(r["results"]["translated_text"], "مرحبا بالعيادة مرحبا بكم")
        self.assertEqual(r["results"]["original_text"], "Welcome to the clinic مرحبا بكم")
        self.assertIn("mixed_original_audio_not_generated", codes(r["warnings"]))
        self.assertIsNone(r["results"]["audio"]["original"])
        self.assertTrue(r["results"]["audio"]["translated"])

    def test_unknown_language_is_preserved_with_warnings_and_nothing_is_guessed(self):
        model, provider = llm(), make_provider()
        stt = FakeStt("Bonjour, ça va très bien", "fr", 0.93, warnings=["stt_language_unsupported"])
        r = self.orch(stt=stt, llm=model, provider=provider).run(audio_request(self.s))
        self.assertEqual((r["status"], r["language"]["code"]), ("completed", "unknown"))
        self.assertEqual(r["results"]["original_text"], "Bonjour, ça va très bien")
        self.assertEqual((model.calls, provider.calls), ([], []))
        self.assertIn("language_unknown", codes(r["warnings"]))
        self.assertIn("stt_language_unsupported", codes(r["warnings"]))

    def test_output_modes_apply_to_audio_like_any_other_input(self):
        for mode, translated, audio in (("text_only", False, False), ("translation_only", True, False),
                                        ("audio_only", False, True), ("all", True, True)):
            provider = make_provider()
            r = self.orch(stt=FakeStt(), llm=llm("مرحبا"), provider=provider).run(audio_request(self.s, mode=mode))
            self.assertEqual((r["status"], bool(r["results"]["translated_text"]), bool(r["results"]["audio"]["original"])),
                             ("completed", translated, audio), mode)
            self.assertEqual(r["results"]["original_text"], "Hello, how are you?", mode)

    def test_spoken_language_hint_is_forwarded_and_normalised(self):
        stt = FakeStt("مرحبا بكم في خدمة إمكانية الوصول", "ar")
        self.orch(stt=stt, llm=llm()).run(audio_request(self.s, language="Arabic"))
        self.assertEqual(stt.calls[0][1], "ar")
        stt = FakeStt()
        self.orch(stt=stt, llm=llm("x")).run(audio_request(self.s))
        self.assertIsNone(stt.calls[0][1])  # automatic language detection by default

    def test_stt_warnings_reach_the_response(self):
        stt = FakeStt(warnings=["stt_cuda_unavailable_fell_back_to_cpu"])
        r = self.orch(stt=stt, llm=llm("x")).run(audio_request(self.s))
        self.assertIn("stt_cuda_unavailable_fell_back_to_cpu", codes(r["warnings"]))
        self.assertEqual(r["status"], "completed")

    # ---------------------------------------------------------------- errors
    def test_stt_errors_propagate_as_failed_results_and_stop_the_workflow(self):
        cases = [(SpeechToTextUnavailableError("x"), "stt_unavailable"), (ImportError("faster_whisper"), "stt_unavailable"),
                 (InvalidInputError("none", code="no_speech_detected"), "no_speech_detected"),
                 (InvalidAudioError("bad"), "invalid_audio"),
                 (InvalidAudioError("long", code="audio_too_long"), "audio_too_long"),
                 (TranscriptionError("boom /secret/path"), "transcription_failed"),
                 (RuntimeError("secret internal /tmp/x"), "transcription_failed")]
        for exc, code in cases:
            model, provider = llm(), make_provider()
            r = self.orch(stt=FakeStt(exc=exc), llm=model, provider=provider).run(audio_request(self.s))
            self.assertEqual((r["status"], r["errors"][0]["code"], r["errors"][0]["stage"]), ("failed", code, "transcribe_audio"), code)
            self.assertEqual(steps(r), ["validate_input", "transcribe_audio"], code)
            self.assertEqual((model.calls, provider.calls), ([], []), code)
            self.assertNotIn("secret", json.dumps(r), code)

    def test_invalid_audio_is_rejected_before_whisper_is_called(self):
        stt = FakeStt()
        rid_req = audio_request(self.s)
        rid_req.audio_path.write_bytes(b"this is not audio at all")
        r = self.orch(stt=stt, llm=llm()).run(rid_req)
        self.assertEqual((r["status"], r["errors"][0]["code"], steps(r), stt.calls), ("failed", "invalid_audio", ["validate_input"], []))

    def test_missing_audio_path_and_bad_language_hint(self):
        stt = FakeStt()
        r = self.orch(stt=stt, llm=llm()).run(ProcessRequest(input_type="audio"))
        self.assertEqual((r["status"], r["errors"][0]["code"]), ("failed", "invalid_audio"))
        r = self.orch(stt=stt, llm=llm()).run(audio_request(self.s, language="fr"))
        self.assertEqual((r["status"], r["errors"][0]["code"], stt.calls), ("failed", "unsupported_language", []))

    def test_no_stt_provider_configured_is_a_clean_unavailable_error(self):
        r = self.orch(llm=llm()).run(audio_request(self.s))
        self.assertEqual((r["status"], r["errors"][0]["code"]), ("failed", "stt_unavailable"))

    def test_translation_and_tts_failures_after_transcription_are_partial_not_failed(self):
        r = self.orch(stt=FakeStt(), llm=llm(*[llm_error()] * 3)).run(audio_request(self.s))
        self.assertEqual((r["status"], r["errors"][0]["code"], r["results"]["original_text"]),
                         ("partial", "translation_unavailable", "Hello, how are you?"))
        r = self.orch(stt=FakeStt(), llm=llm("مرحبا"), provider=make_provider(fail_times=99)).run(audio_request(self.s))
        self.assertEqual(r["status"], "partial")
        self.assertEqual(codes(r["errors"]), ["tts_unavailable", "tts_unavailable"])
        self.assertEqual(r["results"]["translated_text"], "مرحبا")

    # ---------------------------------------------------------------- storage / reuse / other inputs unaffected
    def test_request_storage_layout_and_no_paths_in_the_response(self):
        r = self.orch(stt=FakeStt(), llm=llm("مرحبا")).run(audio_request(self.s))
        base = self.s.storage_dir / r["request_id"]
        for rel in ("uploads", "stt/transcription.json", "text/transcript.txt", "result.json", "text/translation.json"):
            self.assertTrue((base / rel).exists(), rel)
        self.assertEqual((base / "text" / "transcript.txt").read_text(encoding="utf-8"), "Hello, how are you?")
        dumped = json.dumps(r, ensure_ascii=False)
        self.assertNotIn(str(self.s.storage_dir), dumped)
        self.assertNotIn("speech.wav", dumped)  # the stored upload name is not exposed

    def test_one_provider_instance_is_reused_across_requests(self):
        created = []

        def factory():
            created.append(1)
            return FakeStt()

        from app.graph.deps import OrchestratorDeps
        from app.graph.orchestrator import MasterOrchestrator
        from tests.graph_fixtures import make_deps
        deps = make_deps(self.s, llm=llm("a", "b", "c"))
        deps.stt_factory = factory
        orch = MasterOrchestrator(deps, backend=self.backend)
        for _ in range(3):
            orch.run(audio_request(self.s))
        self.assertEqual(len(created), 1)  # the (expensive) Whisper model/provider is created once

    def test_other_input_types_never_touch_the_stt_provider(self):
        def boom():
            raise AssertionError("STT must not be created for non-audio input")

        from app.graph.orchestrator import MasterOrchestrator
        from tests.graph_fixtures import make_deps
        deps = make_deps(self.s, llm=llm("مرحبا", "مرحبا"))  # one translation per request below
        deps.stt_factory = boom
        orch = MasterOrchestrator(deps, backend=self.backend)
        self.assertEqual(orch.run(text_request("Hello, how are you?"))["status"], "completed")
        self.assertEqual(orch.run(text_request("Hello, how are you?", input_type="sign_language"))["status"], "completed")

    def test_image_workflow_is_unchanged_and_skips_transcription(self):
        pipe = build_pipeline(self.s, [box(20, 20)], {"crop_001": "latin"}, en_texts={"crop_001": "Please take a seat"})
        r = self.orch(pipeline=pipe, llm=llm("Please take a seat", "تفضل بالجلوس")).run(image_request(self.s))
        self.assertEqual(r["status"], "completed")
        self.assertNotIn("transcribe_audio", steps(r))
        self.assertIn("transcribe_audio", r["metadata"]["skipped_steps"])
        self.assertIsNone(r["results"]["transcription"])


class RoutingTests(unittest.TestCase):
    def test_routers(self):
        self.assertEqual(route_after_validate({"input_type": "audio"}), "transcribe_audio")
        self.assertEqual(route_after_validate({"input_type": "audio", "fatal": True}), "assemble_output")
        self.assertEqual(route_after_validate({"input_type": "image"}), "run_ocr")
        self.assertEqual(route_after_validate({"input_type": "text"}), "detect_language")
        self.assertEqual(route_after_validate({"input_type": "sign_language"}), "detect_language")
        self.assertEqual(route_after_transcribe({"fatal": True}), "assemble_output")
        self.assertEqual(route_after_transcribe({}), "detect_language")


class FakeBackendAudioTests(AudioWorkflowSuite, unittest.TestCase):
    backend = BACKEND


@unittest.skipUnless(HAS_LANGGRAPH, "langgraph is not installed: real-LangGraph run of the audio suite skipped")
class RealLangGraphAudioTests(AudioWorkflowSuite, unittest.TestCase):
    backend = None


if __name__ == "__main__":
    unittest.main()
