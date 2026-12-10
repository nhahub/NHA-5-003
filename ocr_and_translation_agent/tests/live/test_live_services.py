"""LIVE integration tests: need real credentials / network / model files. SKIPPED unless explicitly enabled.

    $env:RUN_LIVE_TESTS = "1"           # PowerShell
    python -m unittest tests.live.test_live_services -v

They were NOT run in the development sandbox (no network, no Groq key, no PaddleOCR models).
Optional OCR images: set OCR_TEST_IMAGE_EN / OCR_TEST_IMAGE_AR / OCR_TEST_IMAGE_MIXED to image paths.
Optional recordings for Whisper: set STT_TEST_AUDIO_EN / STT_TEST_AUDIO_AR to audio file paths.
Local Piper TTS needs the two downloaded ONNX voice models and FFmpeg.
"""
import os
import unittest
from pathlib import Path

from app.core.config import load_settings
from app.core.storage import create_request
from app.services.llm import make_llm_client
from app.services.speech.audio import inspect_mp3
from app.services.speech.factory import make_speech_provider
from app.services.speech.service import generate_speech
from app.services.translation.service import translate_text

LIVE = os.environ.get("RUN_LIVE_TESTS") == "1"


@unittest.skipUnless(LIVE, "set RUN_LIVE_TESTS=1 to run live tests")
class LiveServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings()

    def test_live_translation_en_to_ar(self):
        if not self.settings.groq_api_key:
            self.skipTest("GROQ_API_KEY not set")
        r = translate_text("Please take a seat. Room 12.", "en", "ar", client=make_llm_client(self.settings),
                           settings=self.settings)
        self.assertEqual(r.status, "ok", r.error_code)
        self.assertRegex(r.text, "[\u0600-\u06FF]")

    def test_live_local_piper_tts_english_and_arabic_are_valid_mp3(self):
        for model in (self.settings.piper_model_ar, self.settings.piper_model_en):
            model_path = Path(model)
            if not model_path.is_absolute():
                model_path = Path(__file__).resolve().parents[2] / model_path
            if not model_path.is_file():
                self.skipTest("Piper voice models missing; run python -m scripts.download_piper_voices")
        from app.services.speech.audio import find_ffmpeg
        if not find_ffmpeg(self.settings):
            self.skipTest("FFmpeg not installed")
        rid = create_request(self.settings)
        for text, lang in (("Hello, how are you?", "en"), ("مرحبا بكم", "ar")):
            r = generate_speech(text, lang, rid, provider=make_speech_provider(self.settings), settings=self.settings)
            self.assertTrue(inspect_mp3(r.path).valid, lang)


@unittest.skipUnless(LIVE, "set RUN_LIVE_TESTS=1 to run live tests")
class LiveSttTests(unittest.TestCase):
    """Real faster-whisper inference on YOUR sample recordings (first run downloads the model; CPU or CUDA)."""

    def _transcribe(self, env_name):
        path = os.environ.get(env_name)
        if not path or not Path(path).is_file():
            self.skipTest(f"{env_name} not set to an existing audio file")
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            self.skipTest("faster-whisper not installed")
        from app.services.stt.factory import make_stt_provider
        return make_stt_provider(load_settings()).transcribe(Path(path))

    def test_english_speech(self):
        result = self._transcribe("STT_TEST_AUDIO_EN")
        self.assertTrue(result.text.strip())
        self.assertEqual(result.language, "en")

    def test_arabic_speech(self):
        result = self._transcribe("STT_TEST_AUDIO_AR")
        self.assertTrue(result.text.strip())
        self.assertEqual(result.language, "ar")


@unittest.skipUnless(LIVE, "set RUN_LIVE_TESTS=1 to run live tests")
class LiveOcrTests(unittest.TestCase):
    def _run(self, env_name):
        path = os.environ.get(env_name)
        if not path or not Path(path).is_file():
            self.skipTest(f"{env_name} not set to an existing image")
        try:
            import paddleocr  # noqa: F401
        except ImportError:
            self.skipTest("paddleocr not installed")
        from app.services.ocr.paddle_adapters import build_default_pipeline
        settings = load_settings()
        return build_default_pipeline(settings).run(path, create_request(settings))

    def test_english_image(self):
        run = self._run("OCR_TEST_IMAGE_EN")
        self.assertTrue(any(c.text for c in run.crops))

    def test_arabic_image(self):
        run = self._run("OCR_TEST_IMAGE_AR")
        self.assertTrue(any(c.text for c in run.crops))

    def test_mixed_image(self):
        run = self._run("OCR_TEST_IMAGE_MIXED")
        self.assertTrue(any(c.text for c in run.crops))


if __name__ == "__main__":
    unittest.main()
