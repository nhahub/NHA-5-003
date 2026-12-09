"""Download the default Arabic and English Piper voice models once.

Run from the project root:
    python -m scripts.download_piper_voices

The downloaded ONNX model files are local runtime assets; they are not committed to git.
"""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
VOICES = {
    "ar_JO-kareem-medium": "ar/ar_JO/kareem/medium/ar_JO-kareem-medium",
    "en_US-lessac-medium": "en/en_US/lessac/medium/en_US-lessac-medium",
}


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size:
        print(f"[exists] {destination}")
        return
    print(f"[download] {destination.name}")
    try:
        with urlopen(url, timeout=60) as response, destination.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def main() -> int:
    target = ROOT / "models" / "tts"
    for model_name, repo_path in VOICES.items():
        for suffix in (".onnx", ".onnx.json"):
            download(f"{BASE_URL}/{repo_path}{suffix}", target / f"{model_name}{suffix}")
    print("\nPiper voices are ready. They run locally; no cloud TTS credentials are needed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
