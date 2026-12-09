import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from app.core.errors import ExternalServiceError
from app.services.speech.audio import concat_mp3_with_ffmpeg, find_ffmpeg, inspect_mp3
from app.services.speech.service import generate_speech
from tests.helpers import FakeProvider, make_settings, synthetic_mp3

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
HAS_FFMPEG = bool(FFMPEG and FFPROBE)


def tone_mp3(freq: int, seconds: float) -> bytes:
    """Real MP3 (24 kHz mono, like gTTS output) produced by FFmpeg."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "t.mp3"
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}",
                        "-ar", "24000", "-ac", "1", "-b:a", "32k", "-c:a", "libmp3lame", str(out)], check=True)
        return out.read_bytes()


def probe_duration(path: Path) -> float:
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def zero_crossing_freq(pcm: bytes, rate: int) -> float:
    import array
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    crossings = sum(1 for a, b in zip(samples, samples[1:]) if (a < 0) != (b < 0))
    return crossings / 2 / (len(samples) / rate)


def decode_all(path: Path, rate: int = 8000) -> bytes:
    """Decode the whole file to mono 16-bit PCM (no input seeking: -ss on MP3 is unreliable)."""
    r = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(rate), "-"],
                       capture_output=True, check=True)
    return r.stdout


def pcm_slice(pcm: bytes, start_s: float, end_s: float, rate: int = 8000) -> bytes:
    return pcm[int(start_s * rate) * 2:int(end_s * rate) * 2]


class InspectMp3Tests(unittest.TestCase):
    def test_valid_mpeg1_metadata(self):
        info = inspect_mp3(synthetic_mp3(10))
        self.assertTrue(info.valid, info.error)
        self.assertEqual((info.frames, info.sample_rate, info.bitrate_kbps, info.channels, info.consistent),
                         (10, 44100, 128, 2, True))
        self.assertAlmostEqual(info.duration_s, 10 * 1152 / 44100, places=3)

    def test_valid_mpeg2_gtts_style_metadata(self):
        info = inspect_mp3(synthetic_mp3(20, mpeg2=True))
        self.assertTrue(info.valid, info.error)
        self.assertEqual((info.sample_rate, info.bitrate_kbps, info.channels), (24000, 32, 1))
        self.assertAlmostEqual(info.duration_s, 20 * 576 / 24000, places=3)

    def test_id3v2_prefix_and_id3v1_suffix_are_accepted(self):
        id3v2 = b"ID3\x03\x00\x00" + bytes([0, 0, 0, 20]) + b"\x00" * 20
        info = inspect_mp3(id3v2 + synthetic_mp3(5) + b"TAG" + b"\x00" * 125)
        self.assertTrue(info.valid, info.error)
        self.assertEqual(info.frames, 5)

    def test_invalid_inputs(self):
        for data, error in [(b"", "empty"), (b"not an mp3 at all" * 50, "no_mp3_frames"),
                            (b"MP3en", "no_mp3_frames"), (b"\xff\xfb" + b"\x00" * 10, "no_mp3_frames")]:
            info = inspect_mp3(data)
            self.assertFalse(info.valid)
            self.assertEqual(info.error, error)

    def test_truncated_file_and_trailing_garbage_are_flagged(self):
        self.assertFalse(inspect_mp3(synthetic_mp3(5)[:-200] + b"\x00" * 0).valid)  # last frame cut off
        self.assertFalse(inspect_mp3(synthetic_mp3(5) + b"junk" * 100).valid)

    def test_mixed_sample_rates_flagged_inconsistent(self):
        info = inspect_mp3(synthetic_mp3(3) + synthetic_mp3(3, mpeg2=True))
        self.assertFalse(info.consistent)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
    def test_parser_agrees_with_ffprobe_on_real_encoded_audio(self):
        data = tone_mp3(440, 1.5)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.mp3"
            p.write_bytes(data)
            info = inspect_mp3(p)
            self.assertTrue(info.valid, info.error)
            self.assertEqual((info.sample_rate, info.channels), (24000, 1))
            self.assertAlmostEqual(info.duration_s, probe_duration(p), delta=0.08)


class SpeechServiceTests(unittest.TestCase):
    def test_single_chunk_is_not_concatenated_and_is_valid(self):
        s, prov = make_settings(), FakeProvider(payload=synthetic_mp3(7))
        r = generate_speech("Hello there", "en", "req-aaaaaaaa", provider=prov, settings=s)
        self.assertTrue(r.single_file)
        self.assertEqual((r.chunks, len(prov.calls), r.path.read_bytes()), (1, 1, synthetic_mp3(7)))
        self.assertTrue(r.audio[0].valid)
        self.assertAlmostEqual(r.duration_s, 7 * 1152 / 44100, places=2)
        self.assertEqual(r.warnings, [])

    def test_invalid_provider_audio_is_retried_then_rejected(self):
        s = make_settings()
        prov = FakeProvider(payload=b"definitely not an mp3")
        with self.assertRaises(ExternalServiceError):
            generate_speech("Hello", "en", "req-aaaaaaaa", provider=prov, settings=s, sleep=lambda _: None)
        self.assertEqual(len(prov.calls), s.max_retries)
        self.assertEqual(list((s.storage_dir / "req-aaaaaaaa" / "audio" / "en").iterdir()), [])

    def test_multi_chunk_without_ffmpeg_returns_ordered_parts_and_never_joins_bytes(self):
        s = make_settings(tts_max_chunk_chars=22, ffmpeg_path="off")
        prov = FakeProvider()  # call i returns i frames, so frame count == chunk position
        text = "First sentence here. Second sentence here. Third sentence here."
        r = generate_speech(text, "en", "req-aaaaaaaa", provider=prov, settings=s)
        self.assertFalse(r.single_file)
        self.assertEqual(r.chunks, 3)
        self.assertEqual([i.frames for i in r.audio], [1, 2, 3])  # order preserved
        self.assertEqual([p.name.split("-")[1] for p in r.parts], ["part001", "part002", "part003"])
        self.assertTrue(all(i.valid for i in r.audio))
        self.assertIn("ffmpeg_not_available_parts_not_merged", r.warnings)
        self.assertEqual(r.path, r.parts[0])

    def test_ffmpeg_receives_parts_in_order_and_parts_are_removed_after_merge(self):
        calls = []

        def fake_concat(parts, out, ffmpeg, timeout):
            calls.append([Path(p).name for p in parts])
            out.write_bytes(b"".join(Path(p).read_bytes() for p in parts))  # stand-in output (test only)

        s = make_settings(tts_max_chunk_chars=22, ffmpeg_path=FFMPEG or "ffmpeg-fake")
        from unittest import mock
        with mock.patch("app.services.speech.service.find_ffmpeg", return_value="ffmpeg"):
            r = generate_speech("First sentence here. Second sentence here. Third sentence here.", "ar",
                                "req-aaaaaaaa", provider=FakeProvider(), settings=s, concat=fake_concat)
        self.assertEqual([n.split("-")[1] for n in calls[0]], ["part001", "part002", "part003"])
        self.assertTrue(r.single_file)
        self.assertEqual([p.name for p in r.path.parent.iterdir()], [r.path.name])  # parts cleaned up

    def test_ffmpeg_failure_degrades_to_parts(self):
        def failing(parts, out, ffmpeg, timeout):
            raise ExternalServiceError("ffmpeg:nonzero_exit")

        from unittest import mock
        s = make_settings(tts_max_chunk_chars=22)
        with mock.patch("app.services.speech.service.find_ffmpeg", return_value="ffmpeg"):
            r = generate_speech("First sentence here. Second sentence here.", "en", "req-aaaaaaaa",
                                provider=FakeProvider(), settings=s, concat=failing)
        self.assertFalse(r.single_file)
        self.assertIn("ffmpeg_merge_failed_parts_not_merged", r.warnings)
        self.assertEqual(len(r.parts), 2)
        self.assertEqual(sorted(p.name for p in r.path.parent.iterdir()), sorted(p.name for p in r.parts))

    def test_unique_filenames_and_nothing_overwritten(self):
        s, prov = make_settings(), FakeProvider()
        paths = [generate_speech("Hi there", "en", "req-aaaaaaaa", provider=prov, settings=s).path for _ in range(25)]
        self.assertEqual(len(set(paths)), 25)
        before = {p: p.read_bytes() for p in paths}
        generate_speech("Hi there", "en", "req-aaaaaaaa", provider=FakeProvider(payload=synthetic_mp3(99)), settings=s)
        self.assertTrue(all(p.read_bytes() == b for p, b in before.items()))

    def test_english_and_arabic_outputs_are_kept_separate(self):
        s, prov = make_settings(), FakeProvider()
        en = generate_speech("Hello", "en", "req-aaaaaaaa", provider=prov, settings=s)
        ar = generate_speech("مرحبا", "ar", "req-aaaaaaaa", provider=prov, settings=s)
        self.assertNotEqual(en.path.parent, ar.path.parent)
        self.assertEqual((en.language, ar.language, en.path.parent.name, ar.path.parent.name),
                         ("en", "ar", "en", "ar"))

    def test_find_ffmpeg_optional_and_configurable(self):
        self.assertIsNone(find_ffmpeg(make_settings(ffmpeg_path="off")))
        self.assertIsNone(find_ffmpeg(make_settings(ffmpeg_path="/no/such/ffmpeg")))


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed; real concatenation not verified")
class RealFfmpegConcatTests(unittest.TestCase):
    def test_real_merge_is_valid_ordered_and_correct_length(self):
        chunks = [tone_mp3(440, 1.0), tone_mp3(880, 0.5)]

        class P:
            name = "tone"
            n = 0

            def synthesize(self, text, language):
                P.n += 1
                return chunks[P.n - 1]

        s = make_settings(tts_max_chunk_chars=22, ffmpeg_path=FFMPEG)
        r = generate_speech("First sentence here. Second sentence here.", "en", "req-aaaaaaaa", provider=P(), settings=s)
        self.assertTrue(r.single_file, r.warnings)
        self.assertEqual(len(r.parts), 1)
        info = r.audio[0]
        self.assertTrue(info.valid, info.error)
        self.assertTrue(info.consistent)
        self.assertAlmostEqual(info.duration_s, probe_duration(r.path), delta=0.08)  # parser vs ffprobe
        self.assertAlmostEqual(info.duration_s, 1.5, delta=0.2)
        pcm = decode_all(r.path)
        total = len(pcm) / 2 / 8000
        self.assertAlmostEqual(total, 1.5, delta=0.1)
        first = zero_crossing_freq(pcm_slice(pcm, 0.1, 0.8), 8000)
        last = zero_crossing_freq(pcm_slice(pcm, total - 0.4, total - 0.1), 8000)
        self.assertAlmostEqual(first, 440, delta=40)  # chunk 1 (440 Hz) comes first
        self.assertAlmostEqual(last, 880, delta=60)   # chunk 2 (880 Hz) comes last
        self.assertEqual([p.name for p in r.path.parent.iterdir()], [r.path.name])

    def test_concat_helper_rejects_garbage_input_safely(self):
        d = Path(tempfile.mkdtemp())
        bad = d / "bad.mp3"
        bad.write_bytes(b"not audio")
        with self.assertRaises(ExternalServiceError):
            concat_mp3_with_ffmpeg([bad, bad], d / "out.mp3", FFMPEG, 20)
        self.assertFalse((d / "out.txt").exists())  # temp list file cleaned up


if __name__ == "__main__":
    unittest.main()
