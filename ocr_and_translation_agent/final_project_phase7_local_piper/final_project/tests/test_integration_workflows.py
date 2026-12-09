"""Integration tests: services working together. External services (Groq, gTTS) and the OCR *models* are
mocked/faked, so these do NOT prove real PaddleOCR recognition quality. Real-model/real-API tests are in
tests/live/ and run only when explicitly enabled."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.core.config import Settings
from app.core.storage import create_request
from app.services.ocr.classifier import HogScriptClassifier
from app.services.ocr.pipeline import OCRPipeline
from app.services.speech.audio import inspect_mp3
from tests.helpers import FakeProvider, FakeRecognizer, ScriptedLLM, llm_error, make_settings, synthetic_mp3
from tests.workflow import run_image_workflow, run_text_workflow

PNG = cv2.imencode(".png", np.full((200, 700, 3), 255, np.uint8))[1].tobytes()


def box(x, y, w=250, h=30):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


class MappedDetector:
    def __init__(self, polys):
        self.polys = polys

    def detect(self, path):
        return self.polys


class MappedClassifier:
    def __init__(self, labels, conf=0.95):
        self.labels, self.conf = labels, conf

    def classify(self, path):
        return self.labels[Path(path).stem], self.conf


class MappedRecognizer:
    def __init__(self, texts, conf=0.97):
        self.texts, self.conf = texts, conf

    def recognize(self, path):
        from app.services.ocr.models import Prediction
        text = self.texts.get(Path(path).stem, "")
        return Prediction(text, self.conf if text else 0.0)


def build(settings, polys, labels, ar_texts=None, en_texts=None, ar_conf=0.97, en_conf=0.97, conf=0.95):
    return OCRPipeline(settings, MappedDetector(polys), MappedClassifier(labels, conf),
                       {"arabic": MappedRecognizer(ar_texts or {}, ar_conf),
                        "english": MappedRecognizer(en_texts or {}, en_conf)})


def run_image(settings, pipeline, format_responses=(), translate_responses=(), provider=None):
    fmt, tr = ScriptedLLM(*format_responses), ScriptedLLM(*translate_responses)
    provider = provider or FakeProvider(payload=synthetic_mp3(4, mpeg2=True))
    return run_image_workflow(PNG, settings=settings, pipeline=pipeline, format_llm=fmt, translate_llm=tr,
                              provider=provider), fmt, tr, provider


class OcrToSpeechWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settings(retry_backoff_s=0.0)

    def test_arabic_image_original_text_and_arabic_audio_only(self):
        pipe = build(self.s, [box(300, 20), box(300, 100)], {"crop_001": "arabic", "crop_002": "arabic"},
                     ar_texts={"crop_001": "مرحبا بكم", "crop_002": "في خدمة الوصول"})
        r, fmt, tr, _ = run_image(self.s, pipe, ["مرحبا بكم\n\nفي خدمة الوصول"])
        self.assertEqual(r.detection.language, "ar")
        self.assertEqual(r.reconstruction.method, "llm")
        self.assertEqual(r.text, "مرحبا بكم\n\nفي خدمة الوصول")
        self.assertIsNone(r.translation)
        self.assertEqual(tr.calls, [])  # nothing translated: already Arabic
        self.assertTrue(inspect_mp3(r.audio["arabic"].path).valid)
        self.assertEqual(r.audio["arabic"].path.parent.name, "ar")
        self.assertIsNone(r.audio["original"])
        self.assertEqual(r.errors, [])

    def test_english_image_all_outputs(self):
        pipe = build(self.s, [box(20, 20), box(20, 100)], {"crop_001": "latin", "crop_002": "latin"},
                     en_texts={"crop_001": "Welcome to the clinic", "crop_002": "Please take a seat"})
        r, fmt, tr, prov = run_image(self.s, pipe, ["Welcome to the clinic\n\nPlease take a seat"], ["مرحبا بكم في العيادة"])
        self.assertEqual(r.detection.language, "en")
        self.assertEqual(r.translation, "مرحبا بكم في العيادة")
        en, ar = r.audio["original"], r.audio["arabic"]
        self.assertEqual((en.language, ar.language, en.path.parent.name, ar.path.parent.name), ("en", "ar", "en", "ar"))
        self.assertTrue(inspect_mp3(en.path).valid and inspect_mp3(ar.path).valid)
        self.assertNotEqual(en.path, ar.path)
        self.assertEqual([c[1] for c in prov.calls], ["ar", "en"])
        base = self.s.storage_dir / r.request_id
        self.assertTrue((base / "uploads").is_dir() and (base / "ocr" / "ocr_results.json").is_file())
        self.assertEqual((base / "text" / "final_text.txt").read_text(encoding="utf-8"), r.text)
        self.assertEqual((base / "text" / "raw_ocr.txt").read_text(encoding="utf-8"), r.raw_text)

    def test_mixed_image_translates_only_english_segments_and_keeps_arabic(self):
        pipe = build(self.s, [box(20, 20, 300), box(340, 20, 200)], {"crop_001": "latin", "crop_002": "arabic"},
                     en_texts={"crop_001": "Welcome to the clinic"}, ar_texts={"crop_002": "مرحبا بكم"})
        r, fmt, tr, _ = run_image(self.s, pipe, ["Welcome to the clinic مرحبا بكم"], ["مرحبا بالعيادة"])
        self.assertEqual(r.detection.language, "mixed")
        self.assertEqual(len(tr.calls), 1)
        self.assertEqual(tr.calls[0]["user"], "Welcome to the clinic")
        self.assertEqual(r.translation, "مرحبا بالعيادة مرحبا بكم")  # Arabic part copied, not re-translated
        self.assertEqual(r.segment_translations[0]["source"], "Welcome to the clinic ")
        self.assertIn("مرحبا بكم", r.text)  # original mixed text preserved
        self.assertIn("mixed_original_audio_not_generated", r.warnings)
        self.assertTrue(inspect_mp3(r.audio["arabic"].path).valid)

    def test_numeric_crop_compares_models_and_does_not_translate_or_speak(self):
        pipe = build(self.s, [box(20, 20)], {"crop_001": "numeric"},
                     ar_texts={"crop_001": "12345"}, en_texts={"crop_001": "12345"})
        r, fmt, tr, prov = run_image(self.s, pipe, ["12345"])
        crop = r.ocr_run.crops[0]
        self.assertTrue(crop.comparison_performed)
        self.assertEqual((crop.text, crop.predicted_script), ("12345", "numeric"))
        self.assertEqual(r.detection.language, "unknown")
        self.assertIn("language_unreliable", r.warnings)
        self.assertEqual((tr.calls, prov.calls), ([], []))

    def test_low_confidence_ocr_is_never_silently_corrected(self):
        pipe = build(self.s, [box(20, 20)], {"crop_001": "latin"}, en_texts={"crop_001": "Helo wrld"}, en_conf=0.55)
        r, fmt, tr, _ = run_image(self.s, pipe, ["Hello world", "Hello world"], ["x"])
        crop = r.ocr_run.crops[0]
        self.assertTrue(crop.needs_review)
        self.assertIn("OCR confidence below review threshold", crop.review_reasons)
        self.assertEqual(r.text, "Helo wrld")  # original (uncertain) OCR preserved, "fixed" LLM text rejected
        self.assertEqual(r.reconstruction.method, "fallback")
        self.assertIn("some_fragments_flagged_for_review", r.warnings)
        self.assertEqual(r.reconstruction.review_crop_ids, ["crop_001"])

    def test_empty_ocr_result_stops_cleanly(self):
        pipe = build(self.s, [box(20, 20)], {"crop_001": "latin"})  # both recognizers return ""
        r, fmt, tr, prov = run_image(self.s, pipe)
        self.assertEqual((r.text, r.reconstruction.method), ("", "empty"))
        self.assertIn("ocr_returned_no_text", r.warnings)
        self.assertIn("no_text", r.warnings)
        self.assertEqual((fmt.calls, tr.calls, prov.calls), ([], [], []))

    def test_no_text_detected_stops_cleanly(self):
        pipe = build(self.s, [], {})
        r, fmt, tr, prov = run_image(self.s, pipe)
        self.assertIn("no_text_detected", r.warnings)
        self.assertEqual((fmt.calls, tr.calls, prov.calls), ([], [], []))

    def test_fallback_model_execution_flows_through(self):
        pipe = build(self.s, [box(20, 20)], {"crop_001": "arabic"}, ar_texts={"crop_001": "???"},
                     en_texts={"crop_001": "Opening hours"}, ar_conf=0.3, en_conf=0.96)
        r, *_ = run_image(self.s, pipe, ["Opening hours"], ["ساعات العمل"])
        crop = r.ocr_run.crops[0]
        self.assertTrue(crop.fallback_used)
        self.assertEqual(crop.model, self.s.english_rec_model)
        self.assertEqual(r.translation, "ساعات العمل")

    def test_validation_failure_uses_raw_ocr_downstream(self):
        pipe = build(self.s, [box(20, 20), box(20, 100)], {"crop_001": "latin", "crop_002": "latin"},
                     en_texts={"crop_001": "Total due 1250", "crop_002": "Pay before March"})
        bad = "Total due 1520\n\nPay before May"
        r, fmt, tr, _ = run_image(self.s, pipe, [bad, bad], ["ترجمة"])
        self.assertEqual(r.reconstruction.method, "fallback")
        self.assertFalse(any(a.ok for a in r.reconstruction.attempts[0]))
        self.assertEqual(tr.calls[0]["user"], "Total due 1250\n\nPay before March")  # raw OCR, not the LLM's version

    def test_translation_failure_keeps_other_outputs(self):
        pipe = build(self.s, [box(20, 20)], {"crop_001": "latin"}, en_texts={"crop_001": "Please take a seat"})
        r, *_ = run_image(self.s, pipe, ["Please take a seat"], [llm_error()] * 3)
        self.assertIn("translation_unavailable", r.errors)
        self.assertIsNone(r.translation)
        self.assertIsNone(r.audio["arabic"])
        self.assertEqual(r.audio["original"].language, "en")

    def test_tts_failure_keeps_text_and_translation(self):
        pipe = build(self.s, [box(20, 20)], {"crop_001": "latin"}, en_texts={"crop_001": "Please take a seat"})
        r, *_ = run_image(self.s, pipe, ["Please take a seat"], ["تفضل بالجلوس"], provider=FakeProvider(fail_times=99))
        self.assertEqual(r.translation, "تفضل بالجلوس")
        self.assertEqual(r.errors.count("tts_unavailable"), 2)
        self.assertEqual((r.audio["original"], r.audio["arabic"]), (None, None))

    def test_requests_do_not_share_or_overwrite_files(self):
        pipe = build(self.s, [box(20, 20)], {"crop_001": "latin"}, en_texts={"crop_001": "Please take a seat"})
        a, *_ = run_image(self.s, pipe, ["Please take a seat"], ["أ"])
        b, *_ = run_image(self.s, pipe, ["Please take a seat"], ["ب"])
        self.assertNotEqual(a.request_id, b.request_id)
        self.assertNotEqual(a.audio["arabic"].path, b.audio["arabic"].path)
        self.assertTrue(a.audio["arabic"].path.exists() and b.audio["arabic"].path.exists())


class DirectTextWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settings(retry_backoff_s=0.0)
        self.prov = FakeProvider(payload=synthetic_mp3(3, mpeg2=True))

    def test_direct_english_text_skips_ocr_and_reconstruction(self):
        tr = ScriptedLLM("مرحبا، كيف حالك؟")
        r = run_text_workflow("Hello, how are you?", settings=self.s, translate_llm=tr, provider=self.prov)
        self.assertEqual((r.input_type, r.ocr_run, r.reconstruction), ("text", None, None))
        self.assertTrue(r.detection.reliable)
        self.assertEqual(r.translation, "مرحبا، كيف حالك؟")
        self.assertEqual((r.audio["original"].language, r.audio["arabic"].language), ("en", "ar"))

    def test_sign_language_source_uses_the_same_downstream_services(self):
        tr = ScriptedLLM("مرحبا، كيف حالك؟")
        r = run_text_workflow("Hello, how are you?", settings=self.s, translate_llm=tr, provider=self.prov,
                              input_type="sign_language")
        self.assertEqual((r.input_type, r.ocr_run), ("sign_language", None))
        self.assertEqual(r.translation, "مرحبا، كيف حالك؟")

    def test_direct_arabic_text(self):
        tr = ScriptedLLM()
        r = run_text_workflow("مرحبا بكم في خدمة إمكانية الوصول", settings=self.s, translate_llm=tr, provider=self.prov)
        self.assertEqual((r.detection.language, tr.calls, r.audio["original"]), ("ar", [], None))
        self.assertEqual(r.audio["arabic"].language, "ar")

    def test_direct_mixed_text(self):
        tr = ScriptedLLM("مرحبا بالعيادة")
        r = run_text_workflow("Welcome to the clinic مرحبا بكم", settings=self.s, translate_llm=tr, provider=self.prov)
        self.assertEqual((r.detection.language, len(tr.calls)), ("mixed", 1))
        self.assertEqual(r.translation, "مرحبا بالعيادة مرحبا بكم")

    def test_unknown_and_empty_text_produce_no_outputs(self):
        for text in ("12345", "   ", ""):
            tr = ScriptedLLM()
            r = run_text_workflow(text, settings=self.s, translate_llm=tr, provider=self.prov)
            self.assertEqual((tr.calls, r.audio), ([], {"original": None, "arabic": None}), text)
        self.assertEqual(self.prov.calls, [])


class RealClassifierPipelineTests(unittest.TestCase):
    REAL = Settings().classifier_path

    @unittest.skipUnless(REAL.exists(), "original classifier not present")
    def test_pipeline_runs_with_the_real_classifier_and_fake_recognizers(self):
        s = make_settings()
        pipe = OCRPipeline(s, MappedDetector([box(20, 20), box(20, 100)]), HogScriptClassifier(Settings()),
                           {"arabic": FakeRecognizer("مرحبا", 0.97), "english": FakeRecognizer("Hello", 0.97)})
        rid = create_request(s)
        img = s.storage_dir / "scan.png"
        img.write_bytes(PNG)
        run = pipe.run(img, rid)
        self.assertEqual(len(run.crops), 2)
        for crop in run.crops:
            self.assertIn(crop.predicted_script, {"arabic", "latin", "numeric"})
            self.assertTrue(0.0 <= crop.classifier_confidence <= 1.0)


if __name__ == "__main__":
    unittest.main()
