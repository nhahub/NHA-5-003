import unittest
from pathlib import Path

from app.core.config import load_settings
from app.core.errors import InvalidInputError
from app.core.storage import request_dir, safe_filename, validate_request_id
from tests.helpers import make_settings


class ConfigTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        s = load_settings({})
        self.assertIsNone(s.groq_api_key)
        self.assertEqual(s.translation_model, "openai/gpt-oss-120b")
        s = load_settings({"GROQ_API_KEY": "k", "FORMAT_MODEL": "f", "GROQ_MODEL": "legacy"})
        self.assertEqual((s.format_model, s.translation_model), ("f", "legacy"))
        s = load_settings({"TRANSLATION_MODEL": "t", "GROQ_MODEL": "legacy"})
        self.assertEqual(s.translation_model, "t")

    def test_key_not_in_repr(self):
        self.assertNotIn("secret123", repr(load_settings({"GROQ_API_KEY": "secret123"})))

    def test_cors_wildcard_rejected_and_bad_numbers_fall_back(self):
        s = load_settings({"CORS_ORIGINS": "*", "REVIEW_THRESHOLD": "abc"})
        self.assertNotIn("*", s.cors_origins)
        self.assertEqual(s.review_threshold, 0.85)


class ConfigOverrideTests(unittest.TestCase):
    def test_defaults_keep_the_existing_ocr_models_and_classifier_path(self):
        s = load_settings({})
        self.assertEqual((s.detection_model, s.arabic_rec_model, s.english_rec_model),
                         ("PP-OCRv6_medium_det", "arabic_PP-OCRv5_mobile_rec", "PP-OCRv6_medium_rec"))
        self.assertEqual(s.classifier_path.name, "script_classifier.joblib")
        self.assertEqual(s.classifier_path.parent.name, "models")

    def test_env_overrides(self):
        s = load_settings({"ARABIC_REC_MODEL": "ar-x", "ENGLISH_REC_MODEL": "en-x", "DETECTION_MODEL": "det-x",
                           "CLASSIFIER_PATH": "models/other.joblib", "TTS_CHUNK_CHARS": "900",
                           "FFMPEG_PATH": "C:/ffmpeg/bin/ffmpeg.exe", "ALLOW_SKLEARN_MISMATCH": "true",
                           "MAX_UPLOAD_MB": "3", "STORAGE_DIR": "data"})
        self.assertEqual((s.arabic_rec_model, s.english_rec_model, s.detection_model), ("ar-x", "en-x", "det-x"))
        self.assertTrue(s.classifier_path.is_absolute() and s.classifier_path.name == "other.joblib")
        self.assertEqual((s.tts_max_chunk_chars, s.max_upload_bytes, s.ffmpeg_path), (900, 3 * 1024 * 1024, "C:/ffmpeg/bin/ffmpeg.exe"))
        self.assertTrue(s.allow_sklearn_mismatch)
        self.assertTrue(s.storage_dir.is_absolute() and s.storage_dir.name == "data")

    def test_invalid_numbers_fall_back_to_defaults(self):
        s = load_settings({"TTS_CHUNK_CHARS": "abc", "MAX_RETRIES": "0", "LLM_TIMEOUT_S": "x"})
        self.assertEqual((s.tts_max_chunk_chars, s.max_retries, s.llm_timeout_s), (1500, 1, 30.0))


class StorageTests(unittest.TestCase):
    def test_request_id_validation(self):
        validate_request_id("a" * 12)
        for bad in ["../x", "short", "a/b" * 5, "", "a b c d e f g h"]:
            with self.assertRaises(InvalidInputError):
                validate_request_id(bad)

    def test_request_dir_created_inside_storage(self):
        s = make_settings()
        d = request_dir(s, "req-12345678", "audio")
        self.assertTrue(d.is_dir())
        self.assertIn(s.storage_dir.resolve(), d.parents)

    def test_safe_filename(self):
        self.assertEqual(safe_filename("../../etc/passwd"), "passwd")
        self.assertEqual(safe_filename(""), "upload")


if __name__ == "__main__":
    unittest.main()
