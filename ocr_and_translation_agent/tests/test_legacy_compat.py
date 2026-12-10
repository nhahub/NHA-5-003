import importlib
import sys
from pathlib import Path
import types
import unittest
from unittest import mock
from urllib.parse import quote

from app.api.compat import CompatError, speak, translate_to_arabic
from app.core.errors import ConfigurationError, ExternalServiceError
from app.services.llm import GroqLLMClient, make_llm_client
from tests.helpers import FakeProvider, ScriptedLLM, llm_error, make_settings, synthetic_mp3


def patched_llm(*responses):
    return mock.patch("app.api.compat.make_llm_client", return_value=ScriptedLLM(*responses))


def patched_tts(provider):
    return mock.patch("app.api.compat.make_speech_provider", lambda settings: provider)


class TranslateCompatTests(unittest.TestCase):
    def test_success_returns_arabic_text(self):
        with patched_llm("مرحبا بالعالم"):
            self.assertEqual(translate_to_arabic("Hello world", settings=make_settings()), "مرحبا بالعالم")

    def test_uses_configured_translation_model_not_a_hardcoded_one(self):
        llm = ScriptedLLM("مرحبا")
        s = make_settings(translation_model="my/configured-model")
        with mock.patch("app.api.compat.make_llm_client", return_value=llm):
            translate_to_arabic("Hello", settings=s)
        self.assertEqual(llm.calls[0]["model"], "my/configured-model")

    def test_missing_key_is_503_not_an_import_crash(self):
        with self.assertRaises(CompatError) as cm:
            translate_to_arabic("Hello", settings=make_settings(groq_api_key=None))
        self.assertEqual(cm.exception.status_code, 503)

    def test_api_failure_is_502_with_generic_message(self):
        with patched_llm(*[llm_error()] * 3), self.assertRaises(CompatError) as cm:
            translate_to_arabic("Hello", settings=make_settings())
        self.assertEqual(cm.exception.status_code, 502)
        self.assertNotIn("Timeout", cm.exception.detail)

    def test_empty_result_is_502_with_legacy_message(self):
        with patched_llm("", "", ""), self.assertRaises(CompatError) as cm:
            translate_to_arabic("Hello", settings=make_settings())
        self.assertEqual((cm.exception.status_code, cm.exception.detail), (502, "Translation returned an empty result"))

    def test_blank_text_is_422(self):
        with patched_llm(), self.assertRaises(CompatError) as cm:
            translate_to_arabic("   ", settings=make_settings())
        self.assertEqual(cm.exception.status_code, 422)


class SpeakCompatTests(unittest.TestCase):
    def test_returns_valid_mp3_bytes_and_leaves_no_files_behind(self):
        s, mp3 = make_settings(), synthetic_mp3(5, mpeg2=True)
        with patched_tts(FakeProvider(payload=mp3)):
            audio = speak("Hello", "en", settings=s)
        self.assertEqual(audio, mp3)
        self.assertEqual(list(s.storage_dir.iterdir()), [])  # stateless like the old endpoint

    def test_full_legacy_length_text_is_one_chunk_and_one_file(self):
        s, prov = make_settings(), FakeProvider()
        text = ("This is a sentence. " * 100)[:2000]
        with patched_tts(prov):
            speak(text, "en", settings=s)
        self.assertEqual(len(prov.calls), 1)

    def test_provider_failure_is_502_generic(self):
        s = make_settings(retry_backoff_s=0.0)
        with patched_tts(FakeProvider(fail_times=99)), mock.patch("time.sleep"), self.assertRaises(CompatError) as cm:
            speak("Hello", "en", settings=s)
        self.assertEqual(cm.exception.status_code, 502)
        self.assertNotIn("network", cm.exception.detail)
        self.assertEqual(list(s.storage_dir.iterdir()), [])

    def test_blank_text_is_422(self):
        with patched_tts(FakeProvider()), self.assertRaises(CompatError) as cm:
            speak("  ", "ar", settings=make_settings())
        self.assertEqual(cm.exception.status_code, 422)


class SecretHandlingTests(unittest.TestCase):
    def test_key_never_reaches_logs_or_public_errors(self):
        secret = "gsk_SUPERSECRET123"

        class FakeGroq:
            def __init__(self, **kw):
                def boom(**_):
                    raise RuntimeError(f"401 invalid api key {secret}")
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=boom))

        module = types.ModuleType("groq")
        module.Groq = FakeGroq
        client = GroqLLMClient(secret, 5)
        with mock.patch.dict(sys.modules, {"groq": module}), self.assertLogs("app.services.llm", "WARNING") as logs:
            with self.assertRaises(ExternalServiceError) as cm:
                client.complete(system="s", user="u", model="m", max_tokens=10)
        self.assertNotIn(secret, "\n".join(logs.output))
        self.assertNotIn(secret, str(cm.exception.public()))
        self.assertNotIn(secret, cm.exception.detail)

    def test_missing_key_raises_configuration_error(self):
        with self.assertRaises(ConfigurationError):
            make_llm_client(make_settings(groq_api_key=None))


class LegacyRouteWiringTests(unittest.TestCase):
    """Verifies the legacy routes' WIRING with STUBBED fastapi/pydantic (not real FastAPI behaviour).
    The legacy routes now live in app/api/legacy.py (shared with the unified app); translation/main.py mounts them."""

    def setUp(self):
        from tests.fake_fastapi import StubbedFastApi
        self.stub = StubbedFastApi()
        self.stub.start()
        self.legacy = importlib.import_module("app.api.legacy")
        self.router = self.legacy.build_legacy_router(make_settings())
        self.routes = self.router.routes

    def tearDown(self):
        self.stub.stop()

    def test_same_three_endpoints_are_registered(self):
        self.assertEqual(set(self.routes), {"/text-to-speech-en", "/translate-to-ar", "/arabic-text-to-speech"})
        mod = importlib.import_module("translation.main")  # the standalone legacy app mounts the same routes
        self.assertEqual(set(mod.app.routes), set(self.routes))

    def test_cors_is_restricted_and_exposes_x_text(self):
        cfg = importlib.import_module("translation.main").app.middleware[0]
        self.assertNotIn("*", cfg["allow_origins"])
        self.assertEqual(cfg["expose_headers"], ["X-Text"])

    def test_translate_route(self):
        with patched_llm("مرحبا"):
            out = self.routes["/translate-to-ar"](self.legacy.TextInput(text="Hello"))
        self.assertEqual(out.arabic_text, "مرحبا")

    def test_audio_routes_return_mp3_with_x_text_header(self):
        mp3 = synthetic_mp3(3, mpeg2=True)
        for path, text in (("/text-to-speech-en", "Hello there"), ("/arabic-text-to-speech", "مرحبا بكم")):
            with patched_tts(FakeProvider(payload=mp3)):
                resp = self.routes[path](self.legacy.TextInput(text=text))
            self.assertEqual((resp.content, resp.media_type, resp.headers["X-Text"]), (mp3, "audio/mpeg", quote(text)))

    def test_errors_become_http_exceptions_with_legacy_status_codes(self):
        with mock.patch("app.api.compat.make_llm_client", side_effect=ConfigurationError("no key")):
            with self.assertRaises(self.legacy.HTTPException) as cm:
                self.routes["/translate-to-ar"](self.legacy.TextInput(text="Hello"))
        self.assertEqual(cm.exception.status_code, 503)
        with patched_tts(FakeProvider(fail_times=99)), mock.patch("time.sleep"):
            with self.assertRaises(self.legacy.HTTPException) as cm:
                self.routes["/text-to-speech-en"](self.legacy.TextInput(text="Hello"))
        self.assertEqual(cm.exception.status_code, 502)

    def test_no_duplicated_groq_or_gtts_setup_in_legacy_modules(self):
        for path in ("translation/main.py", "app/api/legacy.py"):
            source = Path(path).read_text(encoding="utf-8")
            for needle in ("from groq", "from gtts", "Groq(", "gTTS(", "gpt-oss", "load_dotenv", 'allow_origins=["*"]'):
                self.assertNotIn(needle, source, path)


try:
    import fastapi.testclient  # noqa: F401
    HAS_FASTAPI = True
except Exception:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed here: real HTTP-level test not run")
class LegacyRealFastApiTests(unittest.TestCase):
    def test_http_contract(self):
        from fastapi.testclient import TestClient
        sys.modules.pop("translation.main", None)
        mod = importlib.import_module("translation.main")
        from app.api.legacy import build_legacy_router
        from fastapi import FastAPI
        legacy_app = FastAPI()
        legacy_app.include_router(build_legacy_router(make_settings()))
        client = TestClient(legacy_app)
        with patched_llm("مرحبا"):
            r = client.post("/translate-to-ar", json={"text": "Hello"})
        self.assertEqual((r.status_code, r.json()), (200, {"arabic_text": "مرحبا"}))
        with patched_tts(FakeProvider(payload=synthetic_mp3(3, mpeg2=True))):
            r = client.post("/text-to-speech-en", json={"text": "Hello"})
        self.assertEqual((r.status_code, r.headers["content-type"], r.headers["x-text"]), (200, "audio/mpeg", "Hello"))
        self.assertEqual(client.post("/translate-to-ar", json={"text": ""}).status_code, 422)
        self.assertEqual(client.post("/translate-to-ar", json={"text": "x" * 2001}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
