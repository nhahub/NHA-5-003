import unittest

from app.core.errors import InvalidInputError, UnsupportedLanguageError
from app.services.llm import LLMResponse
from app.services.speech.service import generate_speech
from app.services.text.layout import lines_to_text, order_lines
from app.services.text.reconstruction import reconstruct_text
from app.services.text.text_utils import split_text
from app.services.text.validation import validate_preservation
from app.services.translation.service import translate_text
from tests.helpers import FakeProvider, ScriptedLLM, llm_error, make_crop, make_settings


class LayoutTests(unittest.TestCase):
    def test_ltr_lines_top_to_bottom_left_to_right(self):
        frags = [make_crop("world", x=120, y=0, cid="b"), make_crop("Second line", x=0, y=40, cid="c"),
                 make_crop("Hello", x=0, y=2, cid="a")]
        self.assertEqual(lines_to_text(order_lines(frags)), "Hello world\nSecond line")
        self.assertEqual([f.reading_order for f in frags], [1, 2, 0])

    def test_rtl_line_orders_right_to_left(self):
        frags = [make_crop("مرحبا", x=0, cid="left"), make_crop("بكم", x=200, cid="right")]
        self.assertEqual(lines_to_text(order_lines(frags)), "بكم مرحبا")

    def test_empty_fragments_dropped(self):
        self.assertEqual(order_lines([make_crop("  ")]), [])


class ValidationTests(unittest.TestCase):
    def test_identical_passes(self):
        self.assertTrue(validate_preservation("Total: 1,250 USD", "Total: 1,250 USD").passed)

    def test_formatting_only_changes_pass(self):
        self.assertTrue(validate_preservation("Hello\nworld", "Hello world").passed)

    def test_missing_and_added(self):
        r = validate_preservation("a b c d", "a b x d")
        self.assertIn("missing_tokens", r.reasons)
        self.assertIn("added_tokens", r.reasons)

    def test_number_change_detected(self):
        r = validate_preservation("Invoice 1250 due", "Invoice 1520 due")
        self.assertIn("numbers_changed", r.reasons)
        self.assertEqual(r.numbers_missing, {"1250": 1})

    def test_thousands_separator_change_detected(self):
        self.assertIn("numbers_changed", validate_preservation("1,000", "1000").reasons)

    def test_name_case_change_detected(self):
        self.assertIn("important_tokens_changed",
                      validate_preservation("Contact Smith today", "Contact smith today").reasons)

    def test_reordering_detected(self):
        r = validate_preservation("one two three four five six", "six five four three two one")
        self.assertEqual(r.reasons, ["reordered"])

    def test_arabic_diacritics_ignored_but_words_checked(self):
        self.assertTrue(validate_preservation("مرحبا بكم", "مَرْحَبًا بكم").passed)
        self.assertFalse(validate_preservation("مرحبا بكم", "مرحبا").passed)

    def test_completeness_reported(self):
        self.assertEqual(validate_preservation("a b c d", "a b").completeness, 0.5)

    def test_empty_input(self):
        self.assertTrue(validate_preservation("", "").passed)
        self.assertFalse(validate_preservation("", "invented").passed)


FRAGS = lambda: [make_crop("Hello  world", y=0, cid="a"), make_crop("Total 1,250", y=40, cid="b", review=True)]
RAW = "Hello  world\n\nTotal 1,250"  # 20px vertical gap = paragraph break


class ReconstructionTests(unittest.TestCase):
    def test_good_llm_output_accepted(self):
        llm = ScriptedLLM("Hello world\n\nTotal 1,250")
        r = reconstruct_text(FRAGS(), llm, make_settings())
        self.assertEqual((r.method, r.text), ("llm", "Hello world\n\nTotal 1,250"))
        self.assertEqual(r.review_crop_ids, ["b"])
        self.assertNotIn("REVIEW", llm.calls[0]["user"])  # no inline markers
        self.assertEqual(r.raw_text, RAW)  # raw OCR kept separately

    def test_bad_first_then_good_strict_retry_with_feedback(self):
        llm = ScriptedLLM("Hello world\nTotal 1,520", "Hello world\nTotal 1,250")
        r = reconstruct_text(FRAGS(), llm, make_settings())
        self.assertEqual(r.method, "llm_strict")
        self.assertIn("STRICT MODE", llm.calls[1]["system"])
        self.assertIn("Problems found", llm.calls[1]["user"])
        self.assertEqual([a.ok for a in r.attempts[0]], [False, True])

    def test_both_bad_falls_back_to_raw_never_unverified(self):
        llm = ScriptedLLM("Hello planet\nTotal 9", "Summary: greetings")
        r = reconstruct_text(FRAGS(), llm, make_settings())
        self.assertEqual((r.method, r.text), ("fallback", RAW))
        self.assertIn("reconstruction_fell_back_to_raw_ocr", r.warnings)
        self.assertTrue(r.validation.passed)

    def test_api_failure_and_truncation_fall_back(self):
        llm = ScriptedLLM(llm_error(), LLMResponse("Hello wor", "length"))
        r = reconstruct_text(FRAGS(), llm, make_settings())
        self.assertEqual(r.method, "fallback")
        self.assertEqual([a.error for a in r.attempts[0]], ["llm_unavailable", "truncated"])

    def test_no_client_uses_fallback(self):
        self.assertEqual(reconstruct_text(FRAGS(), None, make_settings()).method, "fallback")

    def test_empty_ocr(self):
        r = reconstruct_text([make_crop("")], ScriptedLLM(), make_settings())
        self.assertEqual((r.method, r.text, r.warnings), ("empty", "", ["no_text_to_reconstruct"]))

    def test_code_fence_stripped(self):
        r = reconstruct_text(FRAGS(), ScriptedLLM("```\nHello world\nTotal 1,250\n```"), make_settings())
        self.assertEqual(r.method, "llm")

    def test_long_text_is_chunked(self):
        frags = [make_crop(f"line{i} word", y=i * 40, cid=f"c{i}") for i in range(6)]
        llm = ScriptedLLM(*[f"line{i} word\nline{i + 1} word" for i in (0, 2, 4)])
        r = reconstruct_text(frags, llm, make_settings(reconstruct_max_chars=30))
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(r.method, "llm")
        self.assertTrue(r.validation.passed)


class TranslationTests(unittest.TestCase):
    def test_en_to_ar_ok(self):
        r = translate_text("Hello 5", "en", "ar", client=ScriptedLLM("مرحبا 5"), settings=make_settings())
        self.assertEqual((r.status, r.text, r.attempts), ("ok", "مرحبا 5", 1))
        self.assertEqual(r.warnings, [])

    def test_language_aliases(self):
        r = translate_text("Hi", "English", "ar", client=ScriptedLLM("مرحبا"), settings=make_settings())
        self.assertEqual(r.status, "ok")

    def test_retry_on_empty_then_success(self):
        llm = ScriptedLLM("", llm_error(), "مرحبا")
        r = translate_text("Hi", "en", "ar", client=llm, settings=make_settings())
        self.assertEqual((r.status, r.attempts), ("ok", 3))

    def test_failure_is_structured_and_hides_details(self):
        r = translate_text("Hi", "en", "ar", client=ScriptedLLM(*[llm_error()] * 3), settings=make_settings())
        self.assertEqual((r.status, r.text, r.error_code), ("failed", "", "translation_unavailable"))
        self.assertNotIn("Timeout", str(r.to_dict()))

    def test_empty_response_error_code(self):
        r = translate_text("Hi", "en", "ar", client=ScriptedLLM("", "", ""), settings=make_settings())
        self.assertEqual(r.error_code, "empty_translation")

    def test_same_language_not_duplicated(self):
        llm = ScriptedLLM()
        r = translate_text("مرحبا", "ar", "ar", client=llm, settings=make_settings())
        self.assertEqual((r.status, r.text, llm.calls), ("skipped_same_language", "مرحبا", []))

    def test_unsupported_pair_and_language(self):
        for src, tgt in (("ar", "en"), ("fr", "ar")):
            with self.assertRaises(UnsupportedLanguageError):
                translate_text("x", src, tgt, client=ScriptedLLM(), settings=make_settings())

    def test_empty_text_skipped(self):
        r = translate_text("  ", "en", "ar", client=ScriptedLLM(), settings=make_settings())
        self.assertEqual(r.status, "skipped_empty")

    def test_warnings_for_non_arabic_output_and_lost_numbers(self):
        r = translate_text("Pay 500", "en", "ar", client=ScriptedLLM("Pay now"), settings=make_settings())
        self.assertIn("translation_has_no_arabic_script", r.warnings)
        self.assertIn("some_numbers_not_preserved", r.warnings)

    def test_long_text_chunked(self):
        llm = ScriptedLLM("أ", "ب")
        r = translate_text("First sentence. Second sentence.", "en", "ar", client=llm,
                           settings=make_settings(translate_max_chunk_chars=20))
        self.assertEqual((r.text, len(llm.calls)), ("أ\n\nب", 2))


class SpeechTests(unittest.TestCase):
    """Basic contract tests; detailed audio/FFmpeg tests live in tests/test_speech.py."""

    def test_english_and_arabic_audio_separate_dirs_and_unique_paths(self):
        s, prov = make_settings(), FakeProvider()
        a = generate_speech("Hello", "en", "req-11111111", provider=prov, settings=s)
        b = generate_speech("مرحبا", "ar", "req-11111111", provider=prov, settings=s)
        c = generate_speech("Hello", "en", "req-22222222", provider=prov, settings=s)
        self.assertEqual(len({a.path, b.path, c.path}), 3)
        self.assertEqual((a.path.parent.name, b.path.parent.name), ("en", "ar"))
        self.assertTrue(a.audio[0].valid and b.audio[0].valid)
        self.assertIn("req-11111111", str(a.path))
        self.assertNotIn("req-11111111", str(c.path))

    def test_retries_then_succeeds_without_partial_files(self):
        s, prov = make_settings(), FakeProvider(fail_times=2)
        r = generate_speech("Hello", "en", "req-11111111", provider=prov, settings=s, sleep=lambda _: None)
        self.assertEqual(r.attempts, 3)
        self.assertEqual([p.suffix for p in r.path.parent.iterdir()], [".mp3"])

    def test_persistent_failure_raises_safe_error(self):
        from app.core.errors import ExternalServiceError
        with self.assertRaises(ExternalServiceError) as cm:
            generate_speech("Hello", "en", "req-11111111", provider=FakeProvider(fail_times=99),
                            settings=make_settings(), sleep=lambda _: None)
        self.assertNotIn("network", str(cm.exception.public()))

    def test_long_text_chunked_in_order(self):
        s, prov = make_settings(tts_max_chunk_chars=25, ffmpeg_path="off"), FakeProvider()
        r = generate_speech("One sentence here. Another sentence here.", "en", "req-11111111",
                            provider=prov, settings=s)
        self.assertEqual((r.chunks, len(prov.calls)), (2, 2))
        self.assertEqual([c[0] for c in prov.calls], ["One sentence here.", "Another sentence here."])

    def test_invalid_inputs(self):
        s, prov = make_settings(), FakeProvider()
        with self.assertRaises(UnsupportedLanguageError):
            generate_speech("x", "fr", "req-11111111", provider=prov, settings=s)
        with self.assertRaises(InvalidInputError):
            generate_speech("   ", "en", "req-11111111", provider=prov, settings=s)
        with self.assertRaises(InvalidInputError):
            generate_speech("hi", "en", "../evil", provider=prov, settings=s)


class SplitTests(unittest.TestCase):
    def test_split_respects_limit(self):
        for c in split_text("A. " * 50 + "x" * 100, 30):
            self.assertLessEqual(len(c), 30)
        self.assertEqual(split_text("", 10), [])
        self.assertEqual(split_text("short", 10), ["short"])


if __name__ == "__main__":
    unittest.main()
