"""Speech-to-text. Whisper INFERENCE IS MOCKED (fake model objects): these tests prove our handling of results, errors,
lifecycle, validation, storage and GPU fallback logic, NOT transcription quality or that CUDA works on any machine.
Real-model checks: tests/live (needs faster-whisper, a downloaded model and sample audio)."""
import io
import sys
import tempfile
import threading
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app.core.config import load_settings
from app.core.errors import (ConfigurationError, InvalidAudioError, InvalidInputError, SpeechToTextUnavailableError,
                             TranscriptionError, UnsupportedLanguageError)
from app.core.media import looks_like_audio
from app.core.storage import create_request, save_audio_upload, save_upload
from app.services.stt.faster_whisper_provider import (CUDA_FALLBACK_WARNING, FasterWhisperProvider,
                                                      default_cuda_probe, resolve_runtime)
from app.services.stt.service import transcribe_audio
from app.services.stt.validation import validate_audio_file
from tests.helpers import make_settings


def wav_bytes(seconds=1.0, rate=8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def seg(start, end, text):
    return SimpleNamespace(start=start, end=end, text=text)


def info(language="en", probability=0.98, duration=3.2):
    return SimpleNamespace(language=language, language_probability=probability, duration=duration)


class FakeModel:
    def __init__(self, segments=None, model_info=None, exc=None):
        self.segments = segments if segments is not None else [seg(0.0, 1.5, " Hello there."), seg(1.5, 3.2, " How are you?")]
        self.info, self.exc, self.calls = model_info or info(), exc, []

    def transcribe(self, path, **kwargs):
        self.calls.append((path, kwargs))
        if self.exc:
            raise self.exc
        return iter(self.segments), self.info


class Factory:
    """Counts model creations and records the (device, compute_type) requested."""

    def __init__(self, *models, fail_on=()):
        self.models, self.created, self.fail_on = list(models), [], set(fail_on)

    def __call__(self, size, device, compute, settings):
        self.created.append((size, device, compute))
        if device in self.fail_on:
            raise RuntimeError("Library cublas64_12.dll is not found")
        return self.models.pop(0) if self.models else FakeModel()


def make_provider(factory=None, *, cuda=(0, ()), duration=5.0, **settings_kw):
    s = make_settings(**settings_kw)
    probe = (lambda p: duration) if not callable(duration) else duration
    return s, FasterWhisperProvider(s, model_factory=factory or Factory(FakeModel()), cuda_probe=lambda: cuda,
                                    duration_probe=probe)


def stored_audio(settings, data=None, name="speech.wav"):
    rid = create_request(settings)
    return rid, save_audio_upload(settings, rid, name, data if data is not None else wav_bytes())


class ResolveRuntimeTests(unittest.TestCase):
    def test_decision_table(self):
        types = {"float32", "float16", "int8", "int8_float16"}
        self.assertEqual(resolve_runtime("auto", "auto", 1, types), ("cuda", "int8_float16", []))
        self.assertEqual(resolve_runtime("auto", "auto", 1, {"float32", "float16"}), ("cuda", "float16", []))
        self.assertEqual(resolve_runtime("auto", "auto", 0, set()), ("cpu", "int8", []))
        self.assertEqual(resolve_runtime("cpu", "auto", 1, types), ("cpu", "int8", []))
        self.assertEqual(resolve_runtime("cuda", "float16", 1, types), ("cuda", "float16", []))
        self.assertEqual(resolve_runtime("cuda", "float16", 0, set()), ("cpu", "int8", [CUDA_FALLBACK_WARNING]))
        self.assertEqual(resolve_runtime("cpu", "float32", 0, set()), ("cpu", "float32", []))
        self.assertEqual(resolve_runtime("cpu", "float16", 0, set())[1], "int8")  # GPU-only type on CPU
        with self.assertRaises(ConfigurationError):
            resolve_runtime("tpu", "auto", 0, set())

    def test_default_probe_without_ctranslate2_reports_no_cuda(self):
        with mock.patch.dict(sys.modules, {"ctranslate2": None}):
            self.assertEqual(default_cuda_probe(), (0, set()))


class TranscriptionTests(unittest.TestCase):
    def test_english_transcription_returns_text_language_probability_segments_and_metadata(self):
        model = FakeModel()
        s, p = make_provider(Factory(model))
        r = p.transcribe(Path("a.wav"))
        self.assertEqual(r.text, "Hello there. How are you?")
        self.assertEqual((r.language, r.language_probability, r.duration_s), ("en", 0.98, 3.2))
        self.assertEqual([(x.start, x.end, x.text) for x in r.segments], [(0.0, 1.5, "Hello there."), (1.5, 3.2, "How are you?")])
        self.assertEqual((r.model, r.device, r.compute_type, r.language_requested, r.warnings), ("small", "cpu", "int8", False, []))
        kw = model.calls[0][1]
        self.assertEqual((kw["language"], kw["beam_size"], kw["vad_filter"], kw["task"]), (None, 5, True, "transcribe"))
        public = r.to_public_dict()
        self.assertEqual(public["segments"][0], {"start": 0.0, "end": 1.5, "text": "Hello there."})
        self.assertNotIn("a.wav", str(public))

    def test_arabic_transcription(self):
        model = FakeModel([seg(0, 2.0, " مرحبا بكم "), seg(2.0, 4.1, " في الخدمة ")], info("ar", 0.97, 4.1))
        _, p = make_provider(Factory(model))
        r = p.transcribe(Path("a.wav"))
        self.assertEqual((r.text, r.language), ("مرحبا بكم في الخدمة", "ar"))

    def test_automatic_language_detection_is_the_default_and_a_requested_language_is_forwarded(self):
        model = FakeModel()
        _, p = make_provider(Factory(model))
        p.transcribe(Path("a.wav"))
        r = p.transcribe(Path("a.wav"), "Arabic")
        self.assertEqual([c[1]["language"] for c in model.calls], [None, "ar"])
        self.assertTrue(r.language_requested)

    def test_unsupported_requested_language_is_rejected_before_any_work(self):
        factory = Factory(FakeModel())
        _, p = make_provider(factory)
        with self.assertRaises(UnsupportedLanguageError):
            p.transcribe(Path("a.wav"), "fr")
        self.assertEqual(factory.created, [])

    def test_language_warnings(self):
        _, p = make_provider(Factory(FakeModel(model_info=info("fa", 0.91))))
        self.assertIn("stt_language_unsupported", p.transcribe(Path("a.wav")).warnings)
        _, p = make_provider(Factory(FakeModel(model_info=info("en", 0.31))))
        self.assertIn("stt_language_low_confidence", p.transcribe(Path("a.wav")).warnings)
        _, p = make_provider(Factory(FakeModel(model_info=info("en", 0.31))))
        self.assertEqual(p.transcribe(Path("a.wav"), "en").warnings, [])  # forced language: no detection warnings

    def test_no_speech_is_reported_not_invented(self):
        for segments in ([], [seg(0, 1, "   "), seg(1, 2, "")]):
            _, p = make_provider(Factory(FakeModel(segments)))
            with self.assertRaises(InvalidInputError) as cm:
                p.transcribe(Path("a.wav"))
            self.assertEqual(cm.exception.code, "no_speech_detected")

    def test_transcription_failure_is_generic_and_does_not_leak(self):
        _, p = make_provider(Factory(FakeModel(exc=RuntimeError("secret /home/me/model path"))))
        with self.assertRaises(TranscriptionError) as cm:
            p.transcribe(Path("a.wav"))
        self.assertEqual(cm.exception.code, "transcription_failed")
        self.assertNotIn("secret", str(cm.exception.public()))

    def test_decode_errors_are_reported_as_invalid_audio(self):
        class InvalidDataError(Exception): ...
        _, p = make_provider(Factory(FakeModel(exc=InvalidDataError("moov atom not found"))))
        with self.assertRaises(InvalidAudioError):
            p.transcribe(Path("a.wav"))


class DurationAndCorruptionTests(unittest.TestCase):
    def test_too_long_and_empty_audio_are_rejected_before_the_model_is_even_loaded(self):
        for duration, code in ((10_000, "audio_too_long"), (0, "invalid_audio")):
            factory = Factory(FakeModel())
            _, p = make_provider(factory, duration=duration, stt_max_duration_s=1800)
            with self.assertRaises(InvalidAudioError) as cm:
                p.transcribe(Path("a.wav"))
            self.assertEqual((cm.exception.code, factory.created), (code, []))

    def test_corrupted_file_detected_by_the_probe(self):
        def probe(path):
            raise InvalidAudioError("unreadable or corrupted audio")
        factory = Factory(FakeModel())
        _, p = make_provider(factory, duration=probe)
        with self.assertRaises(InvalidAudioError):
            p.transcribe(Path("a.wav"))
        self.assertEqual(factory.created, [])

    def test_unknown_duration_is_allowed(self):
        _, p = make_provider(Factory(FakeModel()), duration=lambda path: None)
        self.assertTrue(p.transcribe(Path("a.wav")).text)


class ModelLifecycleTests(unittest.TestCase):
    def test_model_is_created_once_and_reused(self):
        factory = Factory(FakeModel(), FakeModel())
        s, p = make_provider(factory, stt_model_size="base")
        for _ in range(5):
            p.transcribe(Path("a.wav"))
        self.assertEqual(factory.created, [("base", "cpu", "int8")])

    def test_model_is_not_loaded_at_construction(self):
        factory = Factory(FakeModel())
        make_provider(factory)
        self.assertEqual(factory.created, [])

    def test_concurrent_first_requests_still_load_the_model_once(self):
        gate = threading.Event()

        class SlowFactory(Factory):
            def __call__(self, *a):
                gate.wait(1)
                return super().__call__(*a)

        factory = SlowFactory(FakeModel())
        _, p = make_provider(factory)
        results, errors = [], []

        def worker():
            try:
                results.append(p.transcribe(Path("a.wav")).text)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        [t.start() for t in threads]
        gate.set()
        [t.join(5) for t in threads]
        self.assertEqual((errors, len(results), len(factory.created)), ([], 6, 1))

    def test_missing_faster_whisper_is_a_clear_unavailable_error(self):
        s = make_settings()
        p = FasterWhisperProvider(s, cuda_probe=lambda: (0, ()), duration_probe=lambda path: 1.0)
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            with self.assertRaises(SpeechToTextUnavailableError) as cm:
                p.transcribe(Path("a.wav"))
        self.assertEqual(cm.exception.code, "stt_unavailable")

    def test_model_load_failure_on_cpu_is_unavailable_and_not_cached(self):
        factory = Factory(fail_on={"cpu"})
        _, p = make_provider(factory)
        with self.assertRaises(SpeechToTextUnavailableError):
            p.transcribe(Path("a.wav"))
        with self.assertRaises(SpeechToTextUnavailableError):
            p.transcribe(Path("a.wav"))
        self.assertEqual(len(factory.created), 2)  # a failed load is retried next time, not remembered as success

    def test_default_factory_passes_model_settings_to_whisper(self):
        captured = {}

        class FakeWhisperModel:
            def __init__(self, size, **kw):
                captured.update(size=size, **kw)

        module = SimpleNamespace(WhisperModel=FakeWhisperModel)
        s = make_settings(stt_model_size="medium", stt_model_dir="C:/models", stt_local_files_only=True,
                          stt_device="cpu", stt_compute_type="int8")
        p = FasterWhisperProvider(s, cuda_probe=lambda: (0, ()), duration_probe=lambda path: 1.0)
        with mock.patch.dict(sys.modules, {"faster_whisper": module}):
            p._ensure_model()
        self.assertEqual(captured, {"size": "medium", "device": "cpu", "compute_type": "int8",
                                    "download_root": "C:/models", "local_files_only": True})


class GpuFallbackTests(unittest.TestCase):
    CUDA = (1, {"float16", "int8_float16", "float32", "int8"})

    def test_uses_cuda_when_available(self):
        factory = Factory(FakeModel())
        _, p = make_provider(factory, cuda=self.CUDA)
        r = p.transcribe(Path("a.wav"))
        self.assertEqual((factory.created, r.device, r.compute_type, r.warnings), ([("small", "cuda", "int8_float16")], "cuda", "int8_float16", []))

    def test_cuda_load_failure_falls_back_to_cpu_with_a_warning(self):
        factory = Factory(FakeModel(), fail_on={"cuda"})
        _, p = make_provider(factory, cuda=self.CUDA)
        r = p.transcribe(Path("a.wav"))
        self.assertEqual([c[1:] for c in factory.created], [("cuda", "int8_float16"), ("cpu", "int8")])
        self.assertEqual((r.device, r.warnings), ("cpu", [CUDA_FALLBACK_WARNING]))

    def test_cuda_failure_at_first_inference_falls_back_once_and_keeps_working(self):
        broken = FakeModel(exc=RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"))
        factory = Factory(broken, FakeModel())
        _, p = make_provider(factory, cuda=self.CUDA)
        r = p.transcribe(Path("a.wav"))
        self.assertEqual((r.device, r.text, CUDA_FALLBACK_WARNING in r.warnings), ("cpu", "Hello there. How are you?", True))
        self.assertEqual(len(factory.created), 2)
        again = p.transcribe(Path("a.wav"))
        self.assertEqual(len(factory.created), 2)  # no further reloads
        self.assertIn(CUDA_FALLBACK_WARNING, again.warnings)

    def test_non_cuda_runtime_error_is_not_masked_as_a_gpu_problem(self):
        factory = Factory(FakeModel(exc=RuntimeError("out of range timestamp")))
        _, p = make_provider(factory, cuda=self.CUDA)
        with self.assertRaises(TranscriptionError):
            p.transcribe(Path("a.wav"))
        self.assertEqual(len(factory.created), 1)

    def test_explicit_cuda_without_a_gpu_runs_on_cpu_with_a_warning(self):
        _, p = make_provider(Factory(FakeModel()), cuda=(0, ()), stt_device="cuda")
        self.assertEqual(p.transcribe(Path("a.wav")).warnings, [CUDA_FALLBACK_WARNING])


class AudioValidationTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settings()
        self.rid = create_request(self.s)

    def path(self, name, data):
        p = self.s.storage_dir / self.rid / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def test_sniffing_recognises_common_audio_containers(self):
        heads = {"wav": b"RIFF\x24\x00\x00\x00WAVEfmt ", "mp3-id3": b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00",
                 "mp3-frame": b"\xff\xfb\x90\x00" + b"\x00" * 12, "ogg": b"OggS\x00\x02" + b"\x00" * 10,
                 "flac": b"fLaC\x00\x00\x00\x22" + b"\x00" * 8, "m4a": b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 4,
                 "webm": b"\x1aE\xdf\xa3" + b"\x00" * 12}
        for name, head in heads.items():
            self.assertTrue(looks_like_audio(head), name)
        for head in (b"\x89PNG\r\n\x1a\n" + b"\x00" * 8, b"MZ\x90\x00" + b"\x00" * 12, b"%PDF-1.7" + b"\x00" * 8, b"", b"abc"):
            self.assertFalse(looks_like_audio(head), head[:6])

    def test_validate_audio_file_rules(self):
        good = self.path("ok.wav", wav_bytes())
        self.assertGreater(validate_audio_file(good, self.s), 0)
        cases = [(self.path("a.txt", wav_bytes()), "unsupported_audio_type"),
                 (self.path("empty.wav", b""), "invalid_audio"),
                 (self.path("img.wav", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64), "invalid_audio"),
                 (self.s.storage_dir / "missing.wav", "invalid_audio")]
        for path, code in cases:
            with self.assertRaises(InvalidAudioError) as cm:
                validate_audio_file(path, self.s)
            self.assertEqual(cm.exception.code, code, path.name)
        small = replace(self.s, max_audio_upload_bytes=100)
        with self.assertRaises(InvalidAudioError) as cm:
            validate_audio_file(good, small)
        self.assertEqual(cm.exception.code, "file_too_large")

    def test_audio_upload_storage_rules(self):
        a = save_audio_upload(self.s, self.rid, "My Voice (1).WAV", wav_bytes())
        b = save_audio_upload(self.s, self.rid, "My Voice (1).WAV", io.BytesIO(wav_bytes()))
        self.assertNotEqual(a, b)
        self.assertEqual(a.parent.name, "uploads")
        self.assertRegex(a.name, r"^[0-9a-f]{8}-My_Voice__1_\.WAV$")
        for name, data, code in [("a.exe", wav_bytes(), "unsupported_audio_type"), ("a", wav_bytes(), "unsupported_audio_type"),
                                 ("a.wav", b"", "invalid_audio"), ("a.wav", b"%PDF-1.7" + b"0" * 50, "invalid_audio")]:
            with self.assertRaises(InvalidAudioError, msg=name) as cm:
                save_audio_upload(self.s, self.rid, name, data)
            self.assertEqual(cm.exception.code, code, name)
        with self.assertRaises(InvalidAudioError) as cm:
            save_audio_upload(replace(self.s, max_audio_upload_bytes=50), self.rid, "big.wav", wav_bytes())
        self.assertEqual(cm.exception.code, "file_too_large")
        self.assertEqual(len(list((self.s.storage_dir / self.rid / "uploads").iterdir())), 2)  # failures left nothing behind

    def test_upload_is_streamed_in_bounded_blocks(self):
        sizes = []

        class Stream:
            def __init__(self, data):
                self.buf = io.BytesIO(data)

            def read(self, n=-1):
                sizes.append(n)
                return self.buf.read(n)

        save_audio_upload(self.s, self.rid, "a.wav", Stream(wav_bytes(5, 44100)))  # ~440 KB, read in blocks
        self.assertTrue(sizes and all(0 < n <= 1024 * 1024 for n in sizes))

    def test_image_and_audio_uploads_do_not_accept_each_others_files(self):
        from app.core.errors import InvalidImageError
        with self.assertRaises(InvalidImageError):
            save_upload(self.s, self.rid, "a.png", wav_bytes())
        with self.assertRaises(InvalidAudioError):
            save_audio_upload(self.s, self.rid, "a.wav", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)


class SttServiceTests(unittest.TestCase):
    def test_transcribes_validates_and_persists_under_the_request_folder(self):
        s, p = make_provider(Factory(FakeModel()))
        rid, path = stored_audio(s)
        r = transcribe_audio(path, rid, provider=p, settings=s)
        base = s.storage_dir / rid
        self.assertEqual((base / "text" / "transcript.txt").read_text(encoding="utf-8"), r.text)
        import json
        saved = json.loads((base / "stt" / "transcription.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["text"], saved["language"], len(saved["segments"])), (r.text, "en", 2))
        self.assertNotIn(str(s.storage_dir), json.dumps(saved))
        self.assertTrue(path.exists())  # the original upload is kept

    def test_validation_runs_before_the_provider(self):
        factory = Factory(FakeModel())
        s, p = make_provider(factory)
        rid = create_request(s)
        bad = s.storage_dir / rid / "bad.wav"
        bad.write_bytes(b"not audio at all")
        with self.assertRaises(InvalidAudioError):
            transcribe_audio(bad, rid, provider=p, settings=s)
        self.assertEqual(factory.created, [])

    def test_persist_false_writes_nothing_and_language_is_forwarded(self):
        model = FakeModel()
        s, p = make_provider(Factory(model))
        rid, path = stored_audio(s)
        transcribe_audio(path, rid, provider=p, settings=s, language="en", persist=False)
        self.assertFalse((s.storage_dir / rid / "stt").exists())
        self.assertEqual(model.calls[0][1]["language"], "en")

    def test_settings_from_environment(self):
        d = load_settings({})
        self.assertEqual((d.stt_model_size, d.stt_device, d.stt_compute_type, d.stt_beam_size, d.stt_vad_filter,
                          d.stt_local_files_only), ("small", "auto", "auto", 5, True, False))
        e = load_settings({"STT_MODEL_SIZE": "medium", "STT_DEVICE": "CUDA", "STT_COMPUTE_TYPE": "Float16",
                           "STT_VAD_FILTER": "false", "STT_LOCAL_FILES_ONLY": "yes", "STT_MODEL_DIR": "D:/w",
                           "MAX_AUDIO_UPLOAD_MB": "5", "STT_MAX_DURATION_S": "60"})
        self.assertEqual((e.stt_model_size, e.stt_device, e.stt_compute_type, e.stt_vad_filter, e.stt_local_files_only,
                          e.stt_model_dir, e.max_audio_upload_bytes, e.stt_max_duration_s),
                         ("medium", "cuda", "float16", False, True, "D:/w", 5 * 1024 * 1024, 60))


if __name__ == "__main__":
    unittest.main()


class DiagnosticScriptTests(unittest.TestCase):
    def test_runtime_report_never_claims_cuda_works(self):
        from scripts import stt_check
        s = make_settings()
        report = stt_check.runtime_report(s, cuda_probe=lambda: (1, {"float16", "int8_float16"}))
        self.assertEqual(report["resolved"], {"device": "cuda", "compute_type": "int8_float16"})
        self.assertIn("does not prove", report["note"])
        cpu = stt_check.runtime_report(s, cuda_probe=lambda: (0, set()))
        self.assertEqual(cpu["resolved"], {"device": "cpu", "compute_type": "int8"})

    def test_main_transcribes_with_a_fake_provider_and_reports_failures(self):
        import contextlib
        from scripts import stt_check
        s, p = make_provider(Factory(FakeModel()))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(stt_check.main(["--audio", "a.wav"], s, p), 0)
        self.assertIn("Hello there. How are you?", out.getvalue())
        s2, p2 = make_provider(Factory(FakeModel()), duration=0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(stt_check.main(["--audio", "a.wav"], s2, p2), 1)
        self.assertIn("invalid_audio", out.getvalue())
