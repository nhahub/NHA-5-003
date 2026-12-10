import unittest

from app.core.errors import ConfigurationError
from app.graph.messages import describe
from app.graph.nodes import (GraphNodes, normalize_input_text, retry_transient, route_after_ocr, route_after_plan,
                             route_after_translate, route_after_validate)
from app.graph.planner import TaskPlan, plan_tasks
from app.graph.result import build_result, compute_status
from app.graph.state import OUTPUT_MODES
from tests.graph_fixtures import make_deps
from tests.helpers import make_settings


class PlannerTests(unittest.TestCase):
    def check(self, lang, mode, **expected):
        plan = plan_tasks(lang, mode)
        for key, value in expected.items():
            self.assertEqual(getattr(plan, key), value, f"{lang}/{mode}: {key}")
        return plan

    def test_english(self):
        self.check("en", "all", translate="full", speak_original=True, speak_arabic=True,
                   expose_translation=True, expose_audio=True)
        self.check("en", "text_only", translate="none", speak_original=False, speak_arabic=False,
                   expose_translation=False, expose_audio=False)
        self.check("en", "translation_only", translate="full", speak_original=False, speak_arabic=False,
                   expose_translation=True, expose_audio=False)
        self.check("en", "audio_only", translate="full", speak_original=True, speak_arabic=True,
                   expose_translation=False, expose_audio=True)  # translation runs internally, not exposed

    def test_arabic_never_translated(self):
        for mode in OUTPUT_MODES:
            self.assertEqual(plan_tasks("ar", mode).translate, "none", mode)
            self.assertFalse(plan_tasks("ar", mode).speak_arabic, mode)
        self.check("ar", "all", speak_original=True, expose_audio=True)
        self.check("ar", "text_only", speak_original=False)
        self.assertIn("translation_not_applicable", plan_tasks("ar", "translation_only").warnings)

    def test_mixed(self):
        p = self.check("mixed", "all", translate="segments", speak_original=False, speak_arabic=True,
                       expose_translation=True)
        self.assertIn("mixed_original_audio_not_generated", p.warnings)
        self.check("mixed", "translation_only", translate="segments", speak_arabic=False)
        self.check("mixed", "text_only", translate="none", speak_arabic=False)

    def test_unknown_language_plans_nothing_and_warns(self):
        for mode in OUTPUT_MODES:
            p = plan_tasks("unknown", mode)
            self.assertEqual((p.translate, p.needs_audio, p.warnings), ("none", False, ["language_unknown"]))
        self.assertEqual(plan_tasks("fr", "all").translate, "none")

    def test_plan_roundtrips_through_dict(self):
        self.assertEqual(TaskPlan(**plan_tasks("en", "all").to_dict()), plan_tasks("en", "all"))


class HelperTests(unittest.TestCase):
    def test_normalize_input_text(self):
        self.assertEqual(normalize_input_text("  hi\x00 there\x07\r\n"), ("hi there", True))
        self.assertEqual(normalize_input_text("مرحبا\nبكم"), ("مرحبا\nبكم", False))
        self.assertEqual(normalize_input_text(" \n "), ("", False))

    def test_retry_only_for_transient_errors(self):
        calls = []

        def flaky(n, exc):
            def fn():
                calls.append(1)
                if len(calls) <= n:
                    raise exc
                return "ok"
            return fn

        self.assertEqual(retry_transient(flaky(2, TimeoutError()), attempts=3, sleep=lambda _: None), "ok")
        self.assertEqual(len(calls), 3)
        calls.clear()
        with self.assertRaises(ConnectionError):
            retry_transient(flaky(9, ConnectionError()), attempts=3, sleep=lambda _: None)
        self.assertEqual(len(calls), 3)
        calls.clear()
        with self.assertRaises(ValueError):  # not transient: exactly one attempt
            retry_transient(flaky(9, ValueError()), attempts=3, sleep=lambda _: None)
        self.assertEqual(len(calls), 1)

    def test_messages_have_a_fallback_for_unknown_codes(self):
        self.assertTrue(describe("tts_unavailable"))
        self.assertEqual(describe("some_new_code"), "Some new code.")


class RoutingTests(unittest.TestCase):
    def test_route_after_validate(self):
        self.assertEqual(route_after_validate({"fatal": True, "input_type": "image"}), "assemble_output")
        self.assertEqual(route_after_validate({"input_type": "image"}), "run_ocr")
        self.assertEqual(route_after_validate({"input_type": "text"}), "detect_language")
        self.assertEqual(route_after_validate({"input_type": "sign_language"}), "detect_language")

    def test_route_after_ocr(self):
        self.assertEqual(route_after_ocr({"fatal": True}), "assemble_output")
        self.assertEqual(route_after_ocr({}), "reconstruct")

    def test_route_after_plan_and_translate(self):
        self.assertEqual(route_after_plan({"plan": plan_tasks("en", "all").to_dict()}), "translate")
        self.assertEqual(route_after_plan({"plan": plan_tasks("ar", "all").to_dict()}), "speak")
        self.assertEqual(route_after_plan({"plan": plan_tasks("ar", "text_only").to_dict()}), "assemble_output")
        self.assertEqual(route_after_plan({"plan": plan_tasks("unknown", "all").to_dict()}), "assemble_output")
        self.assertEqual(route_after_translate({"plan": plan_tasks("en", "translation_only").to_dict()}),
                         "assemble_output")
        self.assertEqual(route_after_translate({"plan": plan_tasks("en", "all").to_dict()}), "speak")


class NodeUnitTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settings()
        self.nodes = GraphNodes(make_deps(self.s))

    def test_every_node_adds_a_step_record(self):
        update = self.nodes.registry()["validate_input"]({"request_id": "req-aaaaaaaa", "input_type": "text",
                                                          "original_input": "Hello there"})
        self.assertEqual([(s["name"], s["status"]) for s in update["steps"]], [("validate_input", "ok")])

    def test_unexpected_exception_becomes_a_safe_fatal_error(self):
        update = self.nodes.registry()["plan_tasks"]({})  # missing keys -> KeyError inside the node
        self.assertTrue(update["fatal"])
        self.assertEqual(update["errors"][0]["code"], "internal_error")
        self.assertNotIn("KeyError", str(update))

    def test_validate_input_variants(self):
        v = self.nodes.validate_input
        base = {"request_id": "req-aaaaaaaa", "input_type": "text"}
        self.assertEqual(v({**base, "original_input": "  Hello  "})["validated_text"], "Hello")
        self.assertEqual(v({**base, "original_input": "   "})["errors"][0]["code"], "empty_text")
        self.assertEqual(v({**base, "original_input": 5})["errors"][0]["code"], "invalid_input")
        self.assertEqual(v({**base, "original_input": "x" * (self.s.max_text_chars + 1)})["errors"][0]["code"],
                         "text_too_long")
        self.assertEqual(v({**base, "original_input": "hi", "language_hint": "fr"})["errors"][0]["code"],
                         "unsupported_language")
        self.assertEqual(v({**base, "original_input": "hi", "language_hint": "English"})["language_hint"], "en")
        self.assertEqual(v({**base, "input_type": "video"})["errors"][0]["code"], "invalid_input_type")
        self.assertEqual(v({**base, "original_input": "hi", "output_mode": "mp3"})["errors"][0]["code"],
                         "invalid_output_mode")
        self.assertEqual(v({**base, "original_input": "a\x00b"})["warnings"], ["input_normalized"])

    def test_detect_language_hint_rules(self):
        d = self.nodes.detect_language
        r = d({"validated_text": "Ça va très bien", "language_hint": "en"})
        self.assertEqual((r["language"], r["language_reliable"]), ("en", False))
        self.assertIn("language_from_supplied_hint", r["warnings"])
        r = d({"validated_text": "Ça va très bien"})
        self.assertEqual(r["language"], "unknown")
        self.assertIn("language_unknown", r["warnings"])
        r = d({"validated_text": "مرحبا بكم في خدمة إمكانية الوصول", "language_hint": "en"})
        self.assertEqual(r["language"], "ar")
        self.assertIn("language_hint_mismatch", r["warnings"])
        r = d({"validated_text": "12345", "language_hint": "en"})
        self.assertEqual(r["language"], "unknown")  # no letters: the hint cannot invent a language

    def test_translate_node_without_api_key_reports_configuration_error(self):
        plan = plan_tasks("en", "all").to_dict()
        r = self.nodes.translate({"request_id": "req-aaaaaaaa", "plan": plan, "validated_text": "Hello"})
        self.assertEqual(r["errors"][0]["code"], "translation_not_configured")


class ResultStatusTests(unittest.TestCase):
    def test_status_rules(self):
        self.assertEqual(compute_status({"errors": [], "fatal": False}), "completed")
        self.assertEqual(compute_status({"errors": [{"code": "x"}]}), "partial")
        self.assertEqual(compute_status({"errors": [{"code": "x"}], "fatal": True}), "failed")

    def test_result_never_contains_internal_fields(self):
        state = {"request_id": "r", "input_type": "image", "output_mode": "all", "image_path": "/secret/path.png",
                 "validated_text": "Hello", "raw_ocr_text": "Hello", "language": "en", "language_confidence": 0.9,
                 "language_reliable": True, "plan": plan_tasks("en", "all").to_dict(), "warnings": ["language_low_confidence"],
                 "raw_ocr_results": [{"crop_id": "c1", "bbox": {"x_min": 0}, "text": "Hello", "image_path": "/secret/c1.png",
                                      "polygon": [[0, 0]]}], "steps": [{"name": "validate_input", "status": "ok", "duration_ms": 1}]}
        text = str(build_result(state))
        self.assertNotIn("/secret", text)
        self.assertNotIn("polygon", text)


if __name__ == "__main__":
    unittest.main()
