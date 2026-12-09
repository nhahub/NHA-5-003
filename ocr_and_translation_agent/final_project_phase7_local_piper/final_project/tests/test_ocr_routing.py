import unittest

from app.services.ocr.models import Prediction
from app.services.ocr.routing import choose_prediction, recognize_crop, script_info
from tests.helpers import FakeClassifier, FakeRecognizer, make_settings


def run(label, conf, ar, en):
    s = make_settings()
    recs = {"arabic": FakeRecognizer(*ar), "english": FakeRecognizer(*en)}
    return recognize_crop("p.png", FakeClassifier(label, conf), recs, s), recs, s


class ScriptInfoTests(unittest.TestCase):
    def test_scripts(self):
        self.assertEqual(script_info("مرحبا"), "arabic")
        self.assertEqual(script_info("Hello"), "latin")
        self.assertEqual(script_info("12345"), "numeric")
        self.assertEqual(script_info("١٢٣"), "numeric")  # Arabic-Indic digits are not Arabic text
        self.assertEqual(script_info("Room ١٢"), "latin")
        self.assertEqual(script_info("مرحبا Hello"), "mixed")
        self.assertEqual(script_info("---"), "unknown")


class RoutingTests(unittest.TestCase):
    def test_arabic_ocr_high_confidence_uses_only_arabic_model(self):
        out, recs, s = run("arabic", 0.95, ("مرحبا بالعالم", 0.97), ("", 0.0))
        self.assertEqual(out.model, s.arabic_rec_model)
        self.assertFalse(out.needs_review)
        self.assertEqual(recs["english"].calls, 0)

    def test_english_ocr_high_confidence(self):
        out, recs, s = run("latin", 0.9, ("", 0.0), ("Hello world", 0.98))
        self.assertEqual((out.text, out.model), ("Hello world", s.english_rec_model))
        self.assertEqual(recs["arabic"].calls, 0)

    def test_mixed_language_crop_is_flagged(self):
        out, _, _ = run("latin", 0.9, ("", 0.0), ("Room غرفة 12", 0.97))
        self.assertTrue(out.needs_review)
        self.assertIn("Mixed-script output", out.review_reasons)

    def test_numeric_crop_compares_both_models_and_is_not_biased_to_arabic(self):
        out, recs, s = run("numeric", 0.99, ("12345", 0.90), ("12345", 0.95))
        self.assertTrue(out.comparison_performed)
        self.assertEqual(out.model, s.english_rec_model)  # higher confidence wins the tie
        self.assertEqual((recs["arabic"].calls, recs["english"].calls), (1, 1))

    def test_numeric_disagreement_flagged(self):
        out, _, _ = run("numeric", 0.99, ("12345", 0.95), ("12846", 0.95))
        self.assertTrue(out.needs_review)
        self.assertIn("OCR models disagreed", out.review_reasons)

    def test_low_classifier_confidence_compares_both(self):
        out, recs, _ = run("arabic", 0.4, ("مرحبا", 0.9), ("mrhba", 0.5))
        self.assertTrue(out.comparison_performed)

    def test_fallback_when_first_model_low_confidence(self):
        out, recs, s = run("arabic", 0.95, ("???", 0.40), ("Hello", 0.95))
        self.assertTrue(out.fallback_used)
        self.assertEqual(out.model, s.english_rec_model)
        self.assertIn("Fallback OCR was required", out.review_reasons)

    def test_fallback_when_first_model_empty(self):
        out, _, s = run("latin", 0.95, ("مرحبا", 0.92), ("", 0.0))
        self.assertTrue(out.fallback_used)
        self.assertEqual(out.model, s.arabic_rec_model)

    def test_empty_results_flagged_not_invented(self):
        out, _, _ = run("latin", 0.95, ("", 0.0), ("", 0.0))
        self.assertEqual((out.text, out.model), ("", "none"))
        self.assertTrue(out.needs_review)
        self.assertIn("OCR returned empty text", out.review_reasons)

    def test_low_confidence_flagged(self):
        out, _, _ = run("latin", 0.95, ("", 0.0), ("Helo", 0.60))
        self.assertTrue(out.needs_review)
        self.assertIn("OCR confidence below review threshold", out.review_reasons)

    def test_choose_prediction_tie_prefers_higher_raw_confidence(self):
        s = make_settings()
        r = choose_prediction(Prediction("123", 0.9), Prediction("123", 0.8), s)
        self.assertEqual(r["model"], s.arabic_rec_model)


if __name__ == "__main__":
    unittest.main()
