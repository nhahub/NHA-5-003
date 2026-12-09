"""Check Whisper speech-to-text and the GPU on THIS machine (run it yourself; the model downloads on first use):

    python -m scripts.stt_check                      # what runtime would be used (CPU/CUDA, compute type)
    python -m scripts.stt_check --audio C:\\a.wav     # also load the model and transcribe a file

It reports facts and never assumes CUDA works: if the GPU cannot be used you get the CPU fallback and a warning.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from app.core.config import Settings, load_settings
from app.core.errors import AppError
from app.services.stt.faster_whisper_provider import FasterWhisperProvider, default_cuda_probe, resolve_runtime


def runtime_report(settings: Settings, cuda_probe=default_cuda_probe) -> Dict[str, Any]:
    count, types = cuda_probe()
    device, compute, warnings = resolve_runtime(settings.stt_device, settings.stt_compute_type, count, types)
    return {"configured": {"model": settings.stt_model_size, "device": settings.stt_device,
                           "compute_type": settings.stt_compute_type},
            "cuda_devices_seen_by_ctranslate2": count, "cuda_compute_types": sorted(types),
            "resolved": {"device": device, "compute_type": compute}, "warnings": warnings,
            "note": "A CUDA device being listed does not prove inference works: the CUDA 12 runtime libraries "
                    "(cuBLAS, cuDNN) must also be loadable. Run with --audio to find out."}


def main(argv: Optional[Sequence[str]] = None, settings: Optional[Settings] = None, provider=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    settings = settings or load_settings()
    print(json.dumps(runtime_report(settings), indent=2))
    if "--audio" not in argv:
        return 0
    path = Path(argv[argv.index("--audio") + 1])
    provider = provider or FasterWhisperProvider(settings)
    started = time.perf_counter()
    try:
        result = provider.transcribe(path)
    except AppError as exc:
        print(f"FAILED: {exc.code} - {exc.public_message}")
        return 1
    print(f"\ntext: {result.text}\nlanguage: {result.language} ({result.language_probability})")
    print(f"ran on: {result.device} / {result.compute_type}  in {time.perf_counter() - started:.1f}s (includes model load)")
    print("warnings:", result.warnings or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
