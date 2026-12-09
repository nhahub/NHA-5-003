# SignBridge — Sign Language Translation & Accessibility System

A complete multi-agent AI system that connects **Sign Language Recognition**, **LangGraph Preprocessing**, **Context Grammar Fixing**, **Groq Arabic Translation**, **Local Offline Piper TTS**, **Whisper Speech-to-Text**, and **OCR** into one unified Gradio interface.

```
Sign Language Video / Live Webcam
      ↓
Preprocessing Agent (LangGraph + YOLOv8 + MediaPipe + DINOv2 + openai/gpt-oss-120b)
      ↓
Sign-to-Text Classifier (SHuBERT + MLP, WLASL-100) + Optional Context Scenario Boost
      ↓
Accumulated Glosses (unlimited word bank)
      ↓
Context Agent (Context + SignSentence + Groq grammar fixer)
      ↓
Clean English Sentence
      ↓
Translation & Speech Agent (Phase 7 MasterOrchestrator)
   ├─ Translate to Arabic        (Groq openai/gpt-oss-120b)
   └─ Text-to-Speech (EN / AR)   (Local Offline Piper ONNX + FFmpeg MP3)

Independent tabs:
   • Image Upload → Phase 7 OCR (PaddleOCR + HOG + LLM layout reconstruction) → Context → Translate / TTS
   • Audio Upload / Mic → Phase 7 STT (faster-whisper) → Context → Translate / TTS
```

---

## Project Structure

```
signbridge\
├── app.py                          ← Gradio unified frontend (4 pages — run this)
├── app/
│   ├── __init__.py
│   ├── _agent_bridge.py            ← Bridges Phase 7 OCR/Translation/Piper/Whisper agent
│   ├── ui_theme.py                 ← AccessAI-inspired Gradio theme, CSS & layout
│   ├── translation_utils.py        ← Groq translate + Local Piper TTS + Whisper STT
│   └── ocr_utils.py                ← Phase 7 OCR MasterOrchestrator wrapper
├── src/
│   ├── __init__.py
│   ├── model.py                    ← EndToEndSHuBERTClassifier + loaders
│   ├── preprocessing_agent.py      ← LangGraph + openai/gpt-oss-120b preprocessing agent
│   ├── realtime.py                 ← RealtimeSignEngine (live webcam streaming)
│   ├── sad.py                      ← SignActivityDetector
│   └── stages/                     ← 5 feature-extraction stage scripts
├── context_agent/
│   ├── context_layer.py            ← Scenario-based Top-K reranking (Context)
│   ├── sentence_fixer.py           ← fix_sentence() — Groq grammar fixer
│   └── sign_sentence.py            ← SignSentence — gloss accumulator + builder
├── ocr_and_translation_agent/final_project_phase7_local_piper/final_project/
│   ├── models/script_classifier.joblib
│   ├── models/tts/                 ← Run scripts.download_piper_voices to populate
│   ├── app/                        ← LangGraph MasterOrchestrator (OCR, STT, Translate, Piper TTS)
│   └── translation/main.py         ← Legacy compatibility FastAPI server
├── weights/                        ← Place model checkpoints here (see weights/README.md)
├── sample_videos/                  ← 25 MP4 test videos
├── tests/
│   ├── test_preprocessing_agent.py ← Preprocessing Agent tests
│   └── test_integration.py         ← End-to-end integration tests
├── preprocessing_agent.md          ← Detailed documentation of src/preprocessing_agent.py
├── SIGN_LANGUAGE_AGENT.md          ← Detailed documentation of the Sign-to-Text system
├── SignBridge_WLASL_Live_Webcam_Agent.ipynb
├── requirements.txt
├── .env.example                    ← Copy to .env and add your Groq API keys
└── .gitignore
```

---

## Setup

### 1. Install PyTorch (GPU recommended)

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

For CPU-only:
```powershell
pip install torch torchvision
```

### 2. Install all dependencies

```powershell
pip install -r requirements.txt
```

> **OpenCV note:** Keep `opencv-python==4.11.0.86` and `opencv-contrib-python==4.11.0.86` (OpenCV 4.x) so `cv2.HOGDescriptor` works alongside `mediapipe`.

### 3. Configure your API keys & Model Weights

Copy `.env.example` to `.env` in the project root and add your three Groq keys:

```env
CONTEXT_AGENT_API_KEY=your_context_key_here
SPEECH_AND_TRANSLATION_API_KEY=your_translation_key_here
PREPROCESSING_API_KEY=your_preprocessing_key_here
```

Get free keys at [console.groq.com/keys](https://console.groq.com/keys).

- **Sign-to-Text Weights:** Place the 7 binary checkpoints listed in `weights/README.md` inside `weights/` (excluded from Git due to GitHub's 100 MB file limit).
- **Local Piper Voices:** Download the offline Arabic and English TTS models once:
  ```powershell
  cd ocr_and_translation_agent\final_project_phase7_local_piper\final_project
  python -m scripts.download_piper_voices
  ```

> **Note:** `.env` is loaded automatically by `app.py`, `src/preprocessing_agent.py`, `context_agent/sentence_fixer.py`, `app/_agent_bridge.py`, and the Phase 7 config (`app/core/config.py`). Never hardcode keys in source files.

### 4. (Optional) Install OCR dependencies

PaddleOCR is **not required** for the Sign Language, Translation, Piper TTS, or Whisper STT tabs. Install only if you need image OCR:

```powershell
pip install paddlepaddle
pip install paddleocr
```

---

## Run

```powershell
python app.py
```

Starts Gradio on `127.0.0.1` (auto-selects an available port unless `GRADIO_SERVER_PORT` is set) and opens your browser automatically.

---

## Component Details

### 1. Sign-to-Text & Preprocessing Agent (`src/`)
- **Preprocessing Agent (`src/preprocessing_agent.py`):** LangGraph `StateGraph` (`_get_graph()`) orchestrating 5 CV subprocess stages (`YOLOv8` → `MediaPipe` → `Face/Hand Crops` → `Body Pose Norm` → `DINOv2`) with deterministic `planner` (cache freshness & video probe) and `supervisor` (shape/visibility quality gate), plus `openai/gpt-oss-120b` (`PREPROCESSING_API_KEY`) for `diagnoser` (failure explanation & guarded retry) and `reporter` (human-readable UI quality summary). See [`PREPROCESSING_AGENT.md`](file:///d:/new%20agent/PREPROCESSING_AGENT.md).
- **Classifier (`src/model.py`):** `EndToEndSHuBERTClassifier` (12-layer SHuBERT + MLP head, 100 WLASL classes).
- **📂 Upload Video tab:** Upload up to `MAX_UPLOAD_SLOTS = 10` videos via **`➕ Add New Video`** without clearing earlier videos, choose an optional **Context Scenario**, inspect the preprocessing quality report, and accumulate glosses in an unlimited word bank.
- **🎥 Live Webcam tab:** Streams frames into `RealtimeSignEngine.process_frame()` in real time — draws MediaPipe hand skeletons, the signing-space threshold line, and live predictions + confidence. Lowering hands commits the predicted gloss automatically into the unlimited word bank. See [`SIGN_LANGUAGE_AGENT.md`](file:///d:/new%20agent/SIGN_LANGUAGE_AGENT.md).

### 2. Context Agent (`context_agent/`)
- `context_layer.py`: `Context` boosts Top-K sign candidates matching the active scenario (`Medical / Hospital`, `School / Education`, `Daily / Conversation`).
- `sign_sentence.py`: `SignSentence` accumulates/syncs confirmed glosses and builds structured output via `build()`.
- `sentence_fixer.py`: Uses `CONTEXT_AGENT_API_KEY` with Groq (`openai/gpt-oss-120b` → `llama-3.3-70b-versatile` → `openai/gpt-oss-20b`), falling back to basic punctuation if offline, with an `invented_words()` guard and change report.

### 3. Translation, Local Piper TTS & Whisper STT (`app/translation_utils.py`)
Bridged via [`app/_agent_bridge.py`](file:///d:/new%20agent/app/_agent_bridge.py) to the Phase 7 agent (`ocr_and_translation_agent/final_project_phase7_local_piper/final_project`):
- `translate_to_arabic(text)` — Groq `openai/gpt-oss-120b` translation using `SPEECH_AND_TRANSLATION_API_KEY` with chunking and validation.
- `text_to_speech_en(text)` / `text_to_speech_ar(text)` — **Local offline Piper TTS** (`en_US-lessac-medium.onnx` & `ar_JO-kareem-medium.onnx`) encoded to MP3 via `imageio-ffmpeg` (falls back to `gTTS` only if local Piper/FFmpeg is unconfigured).
- `transcribe_audio(audio_path, language)` — **Whisper STT** (`faster-whisper`) powering the **🎙️ Audio (Whisper STT)** tab.
- The standalone Phase 7 FastAPI server also remains usable on its own from inside `ocr_and_translation_agent/final_project_phase7_local_piper/final_project`:
  ```powershell
  uvicorn main:app --reload
  ```

### 4. OCR (`app/ocr_utils.py`)
- Runs the Phase 7 `MasterOrchestrator` (`validate_input` → `run_ocr` with `PaddleDetector` + `HogScriptClassifier` (`scikit-learn==1.9.1`) + Arabic/English `PaddleRecognizer` → layout-ordered Groq `reconstruct` → `validate_text` preservation check → `detect_language`).
- Gracefully degrades with a clear install prompt if `paddlepaddle` / `paddleocr` is not installed.

---

## Agent Communication Flow

```
Upload Video Tab:
  → app.py: run_sign_to_text()
      → src.preprocessing_agent.extract_features_from_video()  [LangGraph + 5 CV stages + gpt-oss-120b]
      → src.model.predict_sign_features()                      [SHuBERT classifier]
      → context_agent.sign_sentence.SignSentence.rerank()      [optional scenario boost]
      → returns gloss + preprocessing quality report

Fix Sentence Button:
  → app.py: run_context_agent(gloss, scenario)
      → context_agent.sign_sentence.SignSentence.build()       [CONTEXT_AGENT_API_KEY / basic fallback]
      → returns English sentence + changes report

Translate / Audio Buttons:
  → app.py: run_translate() / run_tts_en() / run_tts_ar()
      → app.translation_utils (Phase 7 compat + SPEECH_AND_TRANSLATION_API_KEY + Local Piper ONNX)
      → returns Arabic text / offline MP3 audio

OCR & Audio Tabs:
  → app.py: run_ocr() / run_audio_stt()
      → Phase 7 MasterOrchestrator (OCR image or faster-whisper audio)
      → Context Agent → Translation & Local Piper TTS
```

---

## Verification & Test Results

Run the test suites anytime:
```powershell
python tests/test_preprocessing_agent.py
python tests/test_integration.py
```

| Component | Status | Verified Output |
|---|---|---|
| `.env` 3-key setup | ✅ | `CONTEXT_AGENT_API_KEY`, `SPEECH_AND_TRANSLATION_API_KEY`, `PREPROCESSING_API_KEY` loaded |
| Gradio 6.32.0 UI | ✅ | `build_ui()` builds 192 blocks across 4 tabs with 0 theme warnings |
| Preprocessing Agent | ✅ | `5/5` passed — `sample_videos/09_yes_64293.mp4` (`53 frames`, `quality_score=10/10`, LLM report) |
| Offline Sign-to-Text | ✅ | `sample_videos/06_who_63226.mp4` → `WHO` with preprocessing report |
| Live Webcam streaming | ✅ | `RealtimeSignEngine` skeleton, live guess, auto-commit & unlimited word bank verified |
| Context Agent (`context_agent/`) | ✅ | `"WHO SCHOOL GO"` → `"Who goes to school?"` via `openai/gpt-oss-120b` |
| Phase 7 Translation | ✅ | `"Who goes to school?"` → `"من يذهب إلى المدرسة؟"` |
| Local Offline Piper TTS | ✅ | Valid ID3 MP3s generated locally without internet (`EN=7801B`, `AR=17876B`) |
| Phase 7 Whisper STT & OCR Bridge | ✅ | `MasterOrchestrator`, `faster-whisper`, and HOG classifier (`sklearn 1.9.1`) verified |
| PaddleOCR engine | ⏳ | Optional — requires `paddlepaddle` + `paddleocr` install |

> ⏳ = optional dependency not installed; UI degrades gracefully with clear instructions.

---

## Webcam Live Mode Notebook

The standalone live webcam notebook is also updated to use `src.preprocessing_agent`:

```powershell
jupyter lab SignBridge_WLASL_Live_Webcam_Agent.ipynb
```
