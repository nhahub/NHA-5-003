from pathlib import Path
import inspect
import traceback
import wave

from piper import PiperVoice

model = Path("models/tts/ar_JO-kareem-medium.onnx")

print("Model exists:", model.is_file())

print("\nLoading Arabic voice...")
voice = PiperVoice.load(str(model))
print("Voice loaded successfully")

print("\nPiper API:")
print("synthesize:", inspect.signature(voice.synthesize))

if hasattr(voice, "synthesize_wav"):
    print("synthesize_wav:", inspect.signature(voice.synthesize_wav))
else:
    print("synthesize_wav: Not available")

Path("test_audio").mkdir(exist_ok=True)

print("\nTesting Arabic synthesis...")

try:
    with wave.open("test_audio/debug_ar.wav", "wb") as wav_file:
        if hasattr(voice, "synthesize_wav"):
            voice.synthesize_wav(
                "مرحباً بك في نظام المساعدة الذكي.",
                wav_file
            )
        else:
            voice.synthesize(
                "مرحباً بك في نظام المساعدة الذكي.",
                wav_file
            )

    print("SUCCESS: Arabic WAV generated")
except Exception:
    print("\nFULL ERROR:")
    traceback.print_exc()
