import unittest
from pathlib import Path

from app.services.text.language import detect_language


class LanguageDetectionTests(unittest.TestCase):
    def test_english(self):
        r = detect_language("Hello, how are you? Please read this notice carefully.")
        self.assertEqual((r.language, r.reliable, r.dominant_script), ("en", True, "latin"))
        self.assertGreaterEqual(r.confidence, 0.8)

    def test_arabic(self):
        r = detect_language("مرحبا بكم في خدمة إمكانية الوصول")
        self.assertEqual((r.language, r.reliable, r.dominant_script), ("ar", True, "arabic"))

    def test_mixed_with_segments_in_order(self):
        r = detect_language("Welcome to the clinic مرحبا بكم في العيادة")
        self.assertEqual(r.language, "mixed")
        self.assertEqual([s.language for s in r.segments], ["en", "ar"])
        self.assertTrue(r.segments[0].text.startswith("Welcome"))
        self.assertTrue(r.segments[1].text.startswith("مرحبا"))

    def test_segments_always_reconstruct_input_exactly(self):
        for text in ["Room 12 غرفة (VIP) تذكرة: 5\nSecond line هنا", "  \n", "مرحبا", "123 456", "", "«Hello» مرحبا"]:
            r = detect_language(text)
            self.assertEqual("".join(s.text for s in r.segments), text)
            for s in r.segments:
                self.assertEqual(text[s.start:s.end], s.text)

    def test_numbers_and_punctuation_stay_with_previous_run(self):
        r = detect_language("Room 12 غرفة")
        self.assertEqual([s.text for s in r.segments], ["Room 12 ", "غرفة"])

    def test_opening_quote_moves_to_next_run(self):
        r = detect_language("Hello «مرحبا»")
        self.assertEqual([s.text for s in r.segments], ["Hello ", "«مرحبا»"])

    def test_unknown_for_no_letters(self):
        for text in ["", "   ", "12345", "!!! ???", "١٢٣"]:
            r = detect_language(text)
            self.assertEqual((r.language, r.confidence, r.reliable), ("unknown", 0.0, False), text)
            self.assertIn("no_letters", r.reasons)

    def test_very_short_text_is_not_reliable(self):
        r = detect_language("Hello")
        self.assertEqual(r.language, "en")
        self.assertFalse(r.reliable)
        self.assertEqual(detect_language("A").language, "unknown")
        self.assertEqual(detect_language("م").language, "unknown")
        self.assertFalse(detect_language("نعم").reliable and detect_language("نعم").confidence > 0.8)

    def test_accented_latin_not_assumed_english(self):
        r = detect_language("Bonjour, ça va très bien")
        self.assertEqual(r.language, "unknown")
        self.assertIn("accented_latin_not_assumed_english", r.reasons)

    def test_persian_style_arabic_script_not_called_arabic(self):
        r = detect_language("این یک پیام است برای چگونه")
        self.assertEqual(r.language, "unknown")
        self.assertIn("arabic_script_other_language_markers", r.reasons)

    def test_arabic_ocr_yeh_kaf_variants_do_not_trigger_other_language(self):
        self.assertEqual(detect_language("مكتب الكتاب").language, "ar")
        self.assertEqual(detect_language("عربی کتاب").language, "ar")  # Farsi yeh/kaf from OCR

    def test_presentation_forms_are_arabic(self):
        self.assertEqual(detect_language("\uFEE3\uFEAE\uFEA3\uFE8E\uFE91\uFE8E").language, "ar")

    def test_acronym_in_arabic_text_does_not_create_false_mixed(self):
        r = detect_language("يرجى مراجعة قسم الاستقبال في المبنى الرئيسي OK")
        self.assertEqual(r.language, "ar")

    def test_unaccented_unmarked_english_has_lower_confidence(self):
        r = detect_language("Acme Industries Cairo")
        self.assertEqual(r.language, "en")
        self.assertLess(r.confidence, 0.7)
        self.assertFalse(r.reliable)

    def test_confidence_discounted_when_much_text_is_unknown(self):
        pure = detect_language("This is the final notice for you")
        diluted = detect_language("This is the final notice for you déjà très élégant çà là où")
        self.assertLess(diluted.confidence, pure.confidence)

    def test_result_is_structured_and_serializable(self):
        d = detect_language("Hello مرحبا").to_dict()
        self.assertEqual(set(d), {"language", "confidence", "reliable", "segments", "dominant_script",
                                  "letter_counts", "reasons", "text_length"})
        self.assertEqual(set(d["segments"][0]), {"text", "language", "confidence", "start", "end", "script"})

    def test_none_input(self):
        self.assertEqual(detect_language(None).language, "unknown")

    def test_independent_from_ocr_model_selection(self):
        source = Path("app/services/text/language.py").read_text(encoding="utf-8")
        self.assertNotIn("services.ocr", source)
        self.assertNotIn("import cv2", source)


if __name__ == "__main__":
    unittest.main()
