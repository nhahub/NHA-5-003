import io
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app.core.errors import ConfigurationError, ExternalServiceError, UnsupportedLanguageError
from app.services.speech.factory import make_speech_provider
from app.services.speech.piper_tts_provider import PiperTTSProvider
from tests.helpers import make_settings, synthetic_mp3


class FakeVoice:
    def __init__(self):
        self.texts = []

    def synthesize(self, text, wav_file):
        self.texts.append(text)
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 2205)


class PiperProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ar = self.root / "ar.onnx"
        self.en = self.root / "en.onnx"
        self.ar.touch()
        self.en.touch()
        self.voice_ar, self.voice_en = FakeVoice(), FakeVoice()
        self.loaded = []

        def loader(path):
            self.loaded.append(path)
            return self.voice_ar if path == self.ar else self.voice_en

        self.mp3 = synthetic_mp3(4, mpeg2=True)
        self.runner_calls = []

        def runner(args, **kwargs):
            self.runner_calls.append((args, kwargs))
            return SimpleNamespace(returncode=0, stdout=self.mp3, stderr=b"")

        self.settings = make_settings(piper_model_ar=str(self.ar), piper_model_en=str(self.en),
                                      ffmpeg_path="ffmpeg", ffmpeg_timeout_s=12)
        self.provider = PiperTTSProvider(self.settings, voice_loader=loader, runner=runner)

    def tearDown(self):
        self.temp.cleanup()

    def test_arabic_and_english_use_local_voice_models_and_return_mp3(self):
        self.assertEqual(self.provider.synthesize("مرحبا", "ar"), self.mp3)
        self.assertEqual(self.provider.synthesize("Hello", "en"), self.mp3)
        self.assertEqual(self.voice_ar.texts, ["مرحبا"])
        self.assertEqual(self.voice_en.texts, ["Hello"])
        self.assertEqual(len(self.loaded), 2)
        self.assertEqual(len(self.runner_calls), 2)
        self.assertEqual(self.runner_calls[0][0][-1], "pipe:1")
        self.assertEqual(self.runner_calls[0][1]["input"][:4], b"RIFF")

    def test_models_are_loaded_once_and_reused(self):
        self.provider.synthesize("One", "en")
        self.provider.synthesize("Two", "en")
        self.assertEqual(self.loaded, [self.en])
        self.assertEqual(self.voice_en.texts, ["One", "Two"])

    def test_missing_model_is_configuration_error_without_exposing_path(self):
        missing = self.root / "secret-location" / "missing.onnx"
        p = PiperTTSProvider(make_settings(piper_model_en=str(missing)),
                             voice_loader=lambda _: self.voice_en, runner=lambda *a, **k: None)
        with self.assertRaises(ConfigurationError) as cm:
            p.synthesize("Hello", "en")
        self.assertEqual(cm.exception.code, "tts_not_configured")
        self.assertNotIn(str(missing), cm.exception.detail)

    def test_missing_ffmpeg_is_configuration_error(self):
        p = PiperTTSProvider(self.settings, voice_loader=lambda _: self.voice_en,
                             runner=self.provider._runner)
        with mock.patch("app.services.speech.piper_tts_provider.find_ffmpeg", return_value=None):
            with self.assertRaises(ConfigurationError) as cm:
                p.synthesize("Hello", "en")
        self.assertEqual(cm.exception.code, "tts_not_configured")

    def test_ffmpeg_failure_is_sanitized(self):
        def failed(*args, **kwargs):
            return SimpleNamespace(returncode=1, stdout=b"", stderr=b"private details")
        p = PiperTTSProvider(self.settings, voice_loader=lambda _: self.voice_en, runner=failed)
        with self.assertRaises(ExternalServiceError) as cm:
            p.synthesize("Hello", "en")
        self.assertEqual(cm.exception.code, "tts_unavailable")
        self.assertNotIn("private details", cm.exception.detail)

    def test_unsupported_language(self):
        with self.assertRaises(UnsupportedLanguageError):
            self.provider.synthesize("Bonjour", "fr")

    def test_factory_selects_local_piper(self):
        self.assertIsInstance(make_speech_provider(self.settings), PiperTTSProvider)


if __name__ == "__main__":
    unittest.main()
