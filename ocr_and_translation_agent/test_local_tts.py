from pathlib import Path
from app.core.config import load_settings
from app.services.speech.factory import make_speech_provider

settings = load_settings()
provider = make_speech_provider(settings)

tests = [
    ("ar", "مرحباً بك في نظام المساعدة الذكي. نحن نختبر تحويل النص إلى كلام باللغة العربية."),
    ("en", "Welcome to the intelligent accessibility system. We are testing English text to speech.")
]

output_dir = Path("test_audio")
output_dir.mkdir(exist_ok=True)

for language, text in tests:
    print(f"\nGenerating {language} audio...")

    audio = provider.synthesize(text, language)

    output_file = output_dir / f"test_{language}.mp3"
    output_file.write_bytes(audio)

    print(f"SUCCESS: {output_file}")
    print(f"Size: {len(audio):,} bytes")

print("\nBoth TTS tests completed.")
