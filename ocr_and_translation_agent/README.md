# Agentic AI Accessibility System

One **LangGraph Master Orchestrator** turns an image, an **audio recording**, direct text, or text from an external
sign-language system into text, an Arabic translation and speech - automatically (default output mode: `all`).
Speech-to-text uses **Whisper (faster-whisper)**; text-to-speech uses **local Piper voice models** (Arabic and English, no cloud billing).

## Project structure
```
main.py                      ASGI entry point:  uvicorn main:app
app/
  api/        main.py (FastAPI routes, thin) | service.py (all API logic, framework-free) | schemas.py (Pydantic)
              legacy.py (old translation endpoints, shared) | compat.py (legacy logic)
  graph/      state.py (typed state) | nodes.py (nodes + routers) | planner.py (task planner) | builder.py (LangGraph wiring)
              orchestrator.py (MasterOrchestrator) | result.py (result contract) | deps.py | messages.py
  adapters/   external_text.py (sign-language payload validation - NO recognition logic)
  services/   ocr/ (detect, crop, classify, route, classifier checks)   text/ (layout, reconstruction, validation, language)
              translation/   speech/ (local Piper TTS provider, MP3 inspection, FFmpeg conversion/optional chunk merge)   stt/ (faster-whisper)   llm.py
  core/       config.py | storage.py | errors.py | languages.py
translation/main.py          legacy API (same 3 endpoints; now mounts the shared legacy router)
ocr/                         original scripts (unchanged, superseded by app/services)
models/                      script_classifier.joblib (original, never retrained) + .meta.json
scripts/                     classifier_info.py | graph_smoke.py | verify_real_env.py | download_piper_voices.py | stt_check.py
tests/  tests/live/          offline unit+integration tests | opt-in live tests
docs/CLASSIFIER.md
```

## Architecture
```
 image ───────► validate_input ─► run_ocr ─► reconstruct ─► validate_text ─┐
 audio ───────► validate_input ─► transcribe_audio (Whisper) ───────────────────┤
 text / sign ─► validate_input ─────────────────────────────────────────────────┤
                                                                                ▼
        detect_language ─► plan_tasks ─► translate (if needed) ─► speak (if needed) ─► assemble_output
 (any fatal error jumps straight to assemble_output; the output is always a structured result)
```
All business logic stays in `app/services`; graph nodes only call services and return partial state updates.

| Node | Does | Next |
|---|---|---|
| `validate_input` | checks type/mode, normalizes text (original kept), validates image / audio file, language hint | image -> `run_ocr`; audio -> `transcribe_audio`; text/sign -> `detect_language`; fatal -> `assemble_output` |
| `transcribe_audio` | Whisper speech-to-text; the transcript becomes ordinary text (`validated_text`) | fatal (no speech, bad audio, STT unavailable) -> `assemble_output`; else `detect_language` |
| `run_ocr` | existing OCR pipeline (retried only for transient `TimeoutError`/`ConnectionError`) | fatal / no text -> `assemble_output`; else `reconstruct` |
| `reconstruct` | layout order + Groq reconstruction (service-level retry + safe raw-OCR fallback) | `validate_text` |
| `validate_text` | independent content-preservation check; failing text is replaced by raw OCR | `detect_language` |
| `detect_language` | `en` / `ar` / `mixed` / `unknown` + confidence + segments; supplied hint only fills an inconclusive result | `plan_tasks` |
| `plan_tasks` | deterministic planner (language x output mode) | translate needed -> `translate`; else audio needed -> `speak`; else `assemble_output` |
| `translate` | English -> Arabic; **mixed text: English segments only** | audio needed -> `speak`; else `assemble_output` |
| `speak` | original-language audio and/or Arabic audio | `assemble_output` |
| `assemble_output` | builds the result, status, step metadata; stores `result.json` | END |

Planner rules: **English** -> translate + English audio + Arabic audio. **Arabic** -> Arabic audio only (Arabic->English is
deliberately unsupported). **Mixed** -> translate English segments only, one Arabic audio, original mixed audio not generated.
**Unknown** -> text only + warning (a language is never guessed). Output modes: `all`, `text_only`, `translation_only`,
`audio_only` (translation may run internally for the Arabic audio but is not returned).

Status: `completed` (everything requested was produced), `partial` (text produced but some requested output failed - see
`errors`), `failed` (nothing usable; see `errors`). `warnings` never change the status.

## Setup (Windows PowerShell)
```powershell
cd final_project
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env            # set GROQ_API_KEY
python -m scripts.classifier_info      # classifier OK?   (needs scikit-learn 1.9.1)
python -m scripts.graph_smoke          # real LangGraph wiring check (no network / keys needed)
uvicorn main:app --reload              # http://127.0.0.1:8000/docs
```
Also needed for the new features (details in the two sections below): **Piper voice models and FFmpeg** for speech output and a
**Whisper model** (downloaded on first use) for audio input. FFmpeg is required to encode Piper output as MP3 and remains used for optional chunk merging.

## API
All process endpoints return the **same** response structure. HTTP 200 = completed *or* partial (read `status`);
422 invalid input, 413 file too large, 415 unsupported image type, 404 unknown request, 503 OCR/classifier/workflow engine unavailable.

| Endpoint | Body |
|---|---|
| `POST /api/v1/process/image` | multipart: `file`, optional `output_mode` |
| `POST /api/v1/process/text` | `{"text": "...", "output_mode": "all"}` |
| `POST /api/v1/process/audio` | multipart: `file` (wav/mp3/m4a/ogg/opus/flac/webm/aac), optional `output_mode`, optional `language` (`en`/`ar`; default automatic detection) |
| `POST /api/v1/process/sign-language` | `{"text": "...", "language": "en", "source": "sign_language", "metadata": {...}, "output_mode": "all"}` |
| `GET /api/v1/requests/{request_id}` | stored status/results (`"status": "processing"` while running, 404 if unknown) |
| `GET /api/v1/files/{request_id}/audio/{en\|ar}/{file}.mp3` | generated audio (only this exact layout is served) |
| `GET /api/v1/health` | liveness |

Legacy endpoints (`/translate-to-ar`, `/text-to-speech-en`, `/arabic-text-to-speech`) are unchanged and still served.
Sign-language contract (proposed, not an existing API): the external system sends English text; `metadata` keeps only small
scalar values and silently drops sensitive-looking keys (`key`, `token`, `secret`, `password`, ...) with a warning.

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/v1/process/text -ContentType "application/json" `
  -Body '{"text":"Hello, how are you?","output_mode":"all"}'
curl.exe -X POST http://127.0.0.1:8000/api/v1/process/image -F "file=@C:\path\to\scan.png" -F "output_mode=all"
Invoke-RestMethod http://127.0.0.1:8000/api/v1/requests/<request_id>
```
Example response (produced by the test fakes; real runs differ in text, ids, durations):
```json
{
  "request_id": "3f2a9c1e5b7d4a60b8e1c2d3f4a5b6c7", "status": "completed", "input_type": "text", "output_mode": "all",
  "language": {"code": "en", "confidence": 0.95, "reliable": true, "reasons": []},
  "results": {
    "original_text": "Hello, how are you?", "raw_ocr_text": null, "translated_text": "مرحبا، كيف حالك؟",
    "audio": {"original": "/api/v1/files/3f2a…/audio/en/en-a7005be47a34.mp3",
              "translated": "/api/v1/files/3f2a…/audio/ar/ar-ebf3cbf5967b.mp3"},
    "ocr": null
  },
  "validation": null, "warnings": [], "errors": [],
  "metadata": {"processing_steps": [{"name": "validate_input", "status": "ok", "duration_ms": 1}, "..."],
               "skipped_steps": ["run_ocr", "reconstruct", "validate_text"], "duration_ms": 12}
}
```
Partial example: translation outage -> `"status": "partial"`, `"errors": [{"code": "translation_unavailable", "stage": "translate", ...}]`,
`results.original_text` and English audio still present, `translated_text` null.
Responses never contain filesystem paths, secrets or exception text.

## Storage (per request, never shared)
`storage/<request_id>/ uploads/ crops/ ocr/ocr_results.json stt/transcription.json text/{raw_ocr.txt,transcript.txt,final_text.txt,reconstruction_report.json,translation.json} audio/en/ audio/ar/ result.json`

## Verify on the REAL packages (one command)
```powershell
pip install -r requirements.txt            # scikit-learn==1.9.1 is pinned; langgraph/fastapi/pydantic/httpx/python-multipart
python -m scripts.verify_real_env          # PASS / FAIL / BLOCKED table; exit 0 only when everything really ran
python -m scripts.verify_real_env --pin-langgraph   # also pins langgraph==<installed>, only if the real-LangGraph checks passed
```
It prints the installed versions, checks the classifier (exact scikit-learn match, smoke prediction, SHA-256), runs
`graph_smoke` and `RealLangGraphWorkflowTests` on the real LangGraph, the real FastAPI/OpenAPI/Pydantic suites and the full
suite, and treats *skipped* real-package tests as FAIL and missing packages as BLOCKED - never as success.
Real PaddleOCR / Groq / local Piper TTS / Whisper are reported as NOT TESTED unless you also run the live tests below.


## Audio input (Whisper speech-to-text)
```
POST /api/v1/process/audio ─► validate (type, size, content) ─► store in storage/<id>/uploads ─► Master Orchestrator
   validate_input ─► transcribe_audio (Whisper) ─► detect_language ─► plan_tasks ─► translate ─► speak ─► assemble_output
```
Audio is a first-class input of the **same** graph. After `transcribe_audio` the transcript is ordinary text, so language
detection, planning, the Groq translation, local Piper TTS and the response format are exactly the existing ones:
English -> transcript + Arabic translation + English and Arabic audio; Arabic -> transcript + Arabic audio (no Arabic->English);
mixed -> only the English parts are translated; unknown -> transcript preserved with a language warning.
Whisper's own language/probability and the segment timestamps are returned under `results.transcription`.

* **Provider:** `faster-whisper` behind `SpeechToTextProvider` (`app/services/stt`). The model is loaded once per process and
  reused; inference is serialized with a lock and runs in a worker thread (the routes are plain `def`), so the event loop is never blocked.
* **Formats:** wav, mp3, m4a, ogg, opus, flac, webm, aac (decoded by PyAV, which ships with faster-whisper; no system FFmpeg needed).
* **Limits:** `MAX_AUDIO_UPLOAD_MB` (25), `STT_MAX_DURATION_S` (1800). The duration is probed from the file header *before* the
  model decodes anything, which also rejects corrupted files. Uploads are streamed to disk in 1 MB blocks.
* **Settings:** `STT_MODEL_SIZE`, `STT_DEVICE`, `STT_COMPUTE_TYPE`, `STT_BEAM_SIZE`, `STT_VAD_FILTER`, `STT_MODEL_DIR`, `STT_LOCAL_FILES_ONLY`.

### GPU / CPU notes (RTX 3050 4 GB, 16 GB RAM, Windows)
* Default model `small` with `STT_DEVICE=auto`: GPU (`int8_float16`) when CTranslate2 reports a CUDA device, otherwise CPU (`int8`).
  `small` is the sensible start for 4 GB of VRAM. `medium` may fit with `int8_float16` but I could not verify that on this hardware; `large-v3` is unlikely to.
* **CUDA is never assumed to work.** The GPU also needs the NVIDIA driver and the CUDA 12 runtime libraries (cuBLAS, cuDNN 9) that
  CTranslate2 loads at run time (see the faster-whisper README; a missing DLL typically appears at the *first inference*). If loading or the
  first inference fails on the GPU, the service falls back **once** to the CPU and adds the warning `stt_cuda_unavailable_fell_back_to_cpu`.
* Check your machine: `python -m scripts.stt_check --audio C:\path\sample.wav` (shows the resolved device and transcribes a file).
* First use downloads the model from Hugging Face (needs internet; set `STT_MODEL_DIR` to choose where, `STT_LOCAL_FILES_ONLY=true` once cached).
* Python wheels for `ctranslate2`/`av`/`onnxruntime` can lag behind the newest Python: if `pip install faster-whisper` fails, use Python 3.11 or 3.12.

## Local Piper Text-to-Speech (offline)

The active provider is `app/services/speech/piper_tts_provider.py`. It loads one local ONNX voice per language,
synthesizes Arabic and English on the machine, and converts WAV to MP3 with FFmpeg. Existing chunking, ordered-parts
fallback, per-request storage, unique filenames, API routes and response format remain unchanged.

**Setup (Windows PowerShell)**
1. Install Python dependencies: `pip install -r requirements.txt`.
2. Install FFmpeg: `winget install Gyan.FFmpeg`, then close and reopen PowerShell.
3. Download the Arabic and English voice models once: `python -m scripts.download_piper_voices`.
4. Run `python -m scripts.verify_real_env`, then test a text request through `/api/v1/process/text`.

Default voices: `ar_JO-kareem-medium` and `en_US-lessac-medium`. Models are stored in `models/tts/` and excluded
from git because they are large binary assets. Once downloaded, TTS synthesis runs offline. No Google Cloud project,
service account, billing account, API key, or internet connection is needed for speech generation.

**Settings:** `PIPER_MODEL_AR`, `PIPER_MODEL_EN`, `FFMPEG_PATH`, and `FFMPEG_TIMEOUT_S`.
If FFmpeg is not found, TTS returns the stable `tts_not_configured` error instead of silently producing an
incompatible audio format. Translation still uses Groq; Whisper remains the separate speech-to-text service.

### Example: audio upload
```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/process/audio -F "file=@C:\recordings\question.wav" -F "output_mode=all" -F "language=en"
```
Illustrative response (shape from the real code, values invented; `language` is optional, omit it for automatic detection):
```json
{
  "request_id": "9c4e1b7a2d5f4e08a3b6c1d2e3f4a5b6", "status": "completed", "input_type": "audio", "output_mode": "all",
  "language": {"code": "en", "confidence": 0.95, "reliable": true, "reasons": []},
  "results": {
    "original_text": "Hello, how are you?", "raw_ocr_text": null, "translated_text": "مرحبا، كيف حالك؟",
    "audio": {"original": "/api/v1/files/9c4e…/audio/en/en-1a2b3c4d5e6f.mp3",
              "translated": "/api/v1/files/9c4e…/audio/ar/ar-6f5e4d3c2b1a.mp3"},
    "ocr": null,
    "transcription": {"language": "en", "language_probability": 0.98, "language_requested": true, "duration_s": 3.2,
                      "model": "small", "device": "cuda", "compute_type": "int8_float16",
                      "segments": [{"start": 0.0, "end": 1.6, "text": "Hello,"}, {"start": 1.6, "end": 3.2, "text": "how are you?"}]}
  },
  "warnings": [], "errors": [],
  "metadata": {"skipped_steps": ["run_ocr", "reconstruct", "validate_text"], "duration_ms": 2350}
}
```
Audio errors: 415 `unsupported_audio_type`, 413 `file_too_large`, 422 `invalid_audio` / `audio_too_long` / `no_speech_detected`, 503 `stt_unavailable`.

## Tests
```powershell
python -m unittest discover -s tests -t . -v                  # offline; external services and OCR models are mocked
pip install langgraph fastapi httpx python-multipart pydantic # enables the real-package tests below
python -m unittest tests.test_graph_workflows tests.test_api_wiring -v
```
Without the real packages these are skipped: `RealLangGraphWorkflowTests` (the whole workflow suite on real LangGraph),
`RealFastApiTests` (HTTP, OpenAPI, multipart upload), `SchemaTests` (Pydantic).
**Fakes used offline:** `tests/fake_langgraph.py` and `tests/fake_fastapi.py` are test doubles, not the libraries.

Real-service checks (need keys / network / models; never run automatically):
```powershell
$env:RUN_LIVE_TESTS = "1"
$env:OCR_TEST_IMAGE_EN = "C:\imgs\en.png"; $env:OCR_TEST_IMAGE_AR = "C:\imgs\ar.png"; $env:OCR_TEST_IMAGE_MIXED = "C:\imgs\mixed.png"
python -m unittest tests.live.test_live_services -v        # real Groq, local Piper TTS, real Whisper, real PaddleOCR
```

## Local Piper text-to-speech (Arabic + English)

TTS runs locally; no Google Cloud project, service account, billing account, or API key is required.
The default voices are `ar_JO-kareem-medium` (Arabic) and `en_US-lessac-medium` (English).

1. Install the Python dependencies: `pip install -r requirements.txt`.
2. Install FFmpeg on Windows (PowerShell): `winget install Gyan.FFmpeg`, then reopen PowerShell.
3. Download the voice model files once: `python -m scripts.download_piper_voices`.
4. Run the API as usual. Model files are stored under `models/tts/` and are ignored by git.

Optional `.env` overrides: `PIPER_MODEL_AR`, `PIPER_MODEL_EN`, and `FFMPEG_PATH`.
Piper synthesizes WAV locally; FFmpeg converts each result to MP3 to preserve the existing API/storage contract.
After the models are downloaded, speech generation itself works offline.

