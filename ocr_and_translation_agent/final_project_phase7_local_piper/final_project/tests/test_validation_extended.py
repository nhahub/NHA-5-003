import json
import unittest

from app.services.text.validation import validate_preservation as v
from tests.helpers import ScriptedLLM, make_crop, make_settings
from app.services.text.reconstruction import reconstruct_text


class HarmlessFormattingTests(unittest.TestCase):
    def test_line_breaks_spacing_and_punctuation_spacing(self):
        self.assertTrue(v("Dear Sir ,\nthank you  for\nyour order .", "Dear Sir, thank you for your order.").passed)

    def test_markdown_decoration_and_case_of_plain_words(self):
        self.assertTrue(v("TOTAL due\nfor march", "**Total** due for March").passed is False)  # TOTAL is ALL-CAPS
        self.assertTrue(v("total due for march", "**Total** due for March").passed)

    def test_arabic_diacritics_tatweel_and_presentation_forms(self):
        self.assertTrue(v("مرحبا بكم", "مَرْحَبًا بكـم").passed)

    def test_hyphenation_at_line_break_joined(self):
        r = v("The infor-\nmation is vital", "The information is vital")
        self.assertTrue(r.passed)
        self.assertEqual(r.formatting_normalizations, ["hyphenation_joined"])
        self.assertFalse(v("The infor-\nmation is vital", "The informal is vital").passed)

    def test_phone_spacing_is_formatting_but_digits_are_not(self):
        self.assertTrue(v("Call +20 100 123 4567 now", "Call +201001234567 now").passed)
        r = v("Call +20 100 123 4567 now", "Call +20 100 123 4576 now")
        self.assertIn("phones_changed", r.reasons)

    def test_identical_text_passes_with_clean_report(self):
        r = v("Invoice A12B-77 total 1,250.50 USD due 12/03/2024", "Invoice A12B-77 total 1,250.50 USD due 12/03/2024")
        self.assertTrue(r.passed)
        self.assertEqual((r.coverage, r.completeness, r.order_similarity), (1.0, 1.0, 1.0))


class ContentChangeTests(unittest.TestCase):
    def test_changed_word_reported_with_kind(self):
        r = v("Please send the invoice today", "Please send the receipt today")
        self.assertIn("changed_words", r.reasons)
        self.assertEqual(r.changed_words[0]["original"], "invoice")
        self.assertEqual(r.changed_words[0]["kind"], "different_word")
        self.assertIn("dissimilar_substitution", r.suspicious)

    def test_spelling_correction_is_still_a_change(self):
        r = v("Recieve the package", "Receive the package")
        self.assertFalse(r.passed)
        self.assertEqual(r.changed_words[0]["kind"], "spelling_like")
        self.assertNotIn("dissimilar_substitution", r.suspicious)

    def test_missing_and_added_words(self):
        r = v("alpha beta gamma delta", "alpha beta delta epsilon")
        self.assertEqual((list(r.missing_tokens), list(r.added_tokens)), (["gamma"], ["epsilon"]))
        self.assertLess(r.coverage, 1.0)

    def test_repeated_tokens_collapsed_or_duplicated(self):
        r = v("very very important", "very important")
        self.assertEqual((r.reasons, r.repeat_changes), (["repeat_count_changed"], {"very": [2, 1]}))
        self.assertIn("repeat_count_changed", v("go now", "go now now").reasons)

    def test_numbers_exact_including_digit_script_and_separators(self):
        self.assertIn("numbers_changed", v("Total 1250", "Total 1520").reasons)
        self.assertIn("numbers_changed", v("Total 1,250.50", "Total 1250.50").reasons)
        self.assertIn("numbers_changed", v("Room 12", "Room ١٢").reasons)

    def test_dates(self):
        cases = [("Due 12/03/2024", "Due 13/03/2024", "dates_changed"),
                 ("Due 12 March 2024", "Due 12 May 2024", "dates_changed"),
                 ("Due 2024-03-12", "Due 2024-03-21", "dates_changed"),
                 ("Due March 12, 2024", "Due March 12, 2025", "dates_changed")]
        for src, bad, reason in cases:
            r = v(src, bad)
            self.assertFalse(r.passed, (src, bad))
            self.assertIn(reason, r.reasons, (src, bad))
        self.assertTrue(v("Due 12 March 2024", "Due 12 March 2024").passed)

    def test_date_reorder_detected(self):
        r = v("Due 12 March 2024 sharp", "Due March 12 2024 sharp")
        self.assertFalse(r.passed)
        self.assertIn("dates_changed", r.reasons)

    def test_names_and_identifiers_case_sensitive(self):
        self.assertIn("important_tokens_changed", v("Contact Smith today", "Contact smith today").reasons)
        self.assertIn("important_tokens_changed", v("Code AB12 valid", "Code ab12 valid").reasons)
        self.assertFalse(v("Mail john@x.com now", "Mail john@y.com now").passed)

    def test_swapped_adjacent_words_detected_even_in_long_text(self):
        words = [f"word{i}" for i in range(400)]
        swapped = words[:]
        swapped[200], swapped[201] = swapped[201], swapped[200]
        r = v(" ".join(words), " ".join(swapped))
        self.assertEqual(r.reasons, ["reordered"])
        self.assertEqual(r.first_order_difference, 200)
        self.assertTrue(v(" ".join(words), "\n".join(words)).passed)

    def test_truncated_output_reports_completeness(self):
        r = v("one two three four five six seven eight nine ten", "one two three four five")
        self.assertEqual((r.completeness, r.coverage), (0.5, 0.5))
        self.assertIn("missing_tokens", r.reasons)

    def test_llm_commentary_flagged_only_when_not_in_source(self):
        r = v("Total 5", "Here is the cleaned text:\nTotal 5")
        self.assertIn("llm_commentary", r.suspicious)
        self.assertFalse(r.passed)
        self.assertTrue(v("Note: Total 5", "Note: Total 5").passed)

    def test_arabic_changes(self):
        self.assertFalse(v("مرحبا بكم في المكتب", "مرحبا بكم في البيت").passed)
        self.assertFalse(v("مرحبا مرحبا بكم", "مرحبا بكم").passed)

    def test_report_is_structured_and_json_serializable(self):
        d = v("a b c", "a x c").to_dict()
        json.dumps(d)
        for key in ("passed", "reasons", "missing_tokens", "added_tokens", "changed_words", "repeat_changes",
                    "numbers_missing", "dates_missing", "phones_missing", "important_missing", "coverage",
                    "completeness", "order_similarity", "suspicious", "formatting_normalizations"):
            self.assertIn(key, d)


class ValidationDrivesFallbackTests(unittest.TestCase):
    """The reconstruction service must never return a candidate that fails these checks."""

    def frags(self):
        return [make_crop("Call +20 100 123 4567", y=0, cid="a"), make_crop("Due 12 March 2024", y=26, cid="b")]

    def test_phone_digit_change_triggers_strict_retry_then_fallback(self):
        bad = "Call +20 100 123 4576\nDue 12 March 2024"
        llm = ScriptedLLM(bad, bad)
        r = reconstruct_text(self.frags(), llm, make_settings())
        self.assertEqual(r.method, "fallback")
        self.assertIn("4567", r.text)
        self.assertNotIn("4576", r.text)
        self.assertIn("phones_changed", r.attempts[0][0].reasons)
        self.assertIn("numbers/dates/phones must be copied exactly", llm.calls[1]["user"])
        self.assertTrue(r.validation.passed)
        self.assertEqual(r.raw_text, "Call +20 100 123 4567\nDue 12 March 2024")

    def test_phone_spacing_change_is_accepted(self):
        good = "Call +201001234567\nDue 12 March 2024"
        r = reconstruct_text(self.frags(), ScriptedLLM(good), make_settings())
        self.assertEqual(r.method, "llm")

    def test_commentary_wrapped_output_rejected(self):
        llm = ScriptedLLM("Here is the text:\nCall +20 100 123 4567\nDue 12 March 2024",
                          "Call +20 100 123 4567\nDue 12 March 2024")
        r = reconstruct_text(self.frags(), llm, make_settings())
        self.assertEqual(r.method, "llm_strict")
        self.assertIn("remove any introductory", llm.calls[1]["user"])

    def test_settings_default_requires_exact_order(self):
        self.assertEqual(make_settings().order_similarity_threshold, 1.0)


if __name__ == "__main__":
    unittest.main()
