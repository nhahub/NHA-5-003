"""
SignBridge (AccessAI) — Unified Gradio Frontend
===============================================
Connects all AI pipelines into a modern sidebar dashboard inspired by AccessAI:
  1. Sign-to-Text  : LangGraph Preprocessing Agent (YOLOv8 + MediaPipe + DINOv2
                     + openai/gpt-oss-120b) & SHuBERT classifier    (src/)
  2. Live Camera   : RealtimeSignEngine streaming with HUD skeleton   (src/realtime.py)
  3. Context Agent : Scenario Context + SignSentence + Groq fixer   (context_agent/)
  4. Translation   : Phase 7 Groq Arabic translation + Local Piper TTS + Whisper STT (app/)
  5. OCR           : Phase 7 MasterOrchestrator (PaddleOCR + HOG + LLM reconstruction) (app/)

Navigation Pages:
  • Dashboard          : Overview hero, 3 tinted input cards, How It Works
  • Sign Language      : Mode toggle — 📷 Use Camera | 📂 Upload Video (up to 10 slots)
  • Voice to Text      : faster-whisper STT → Context → Translation & Local Piper Audio
  • Image to Text (OCR): Phase 7 OCR → Context → Translation & Local Piper Audio
  • History            : Session log of recognized/translated outputs

Run:
    .\\venv\\Scripts\\python app.py
"""

import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment — load root .env before importing any agent modules.
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=ROOT / ".env")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("signbridge")

# ---------------------------------------------------------------------------
# Path setup — make src/ and context_agent/ importable.
# ---------------------------------------------------------------------------

for _p in (ROOT, ROOT / "src", ROOT / "context_agent"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ---------------------------------------------------------------------------
# Component imports — each wrapped in try/except so a missing optional
# dependency degrades gracefully without crashing the app.
# ---------------------------------------------------------------------------

try:
    from src.model import load_agent_models, predict_sign_features
    from src.preprocessing_agent import extract_features_from_video
    _sign2text_available = True
except Exception as _e:
    logger.warning("Sign-to-Text unavailable: %s", _e)
    _sign2text_available = False

try:
    from src.realtime import RealtimeSignEngine
    _realtime_available = True
except Exception as _e:
    logger.warning("RealtimeSignEngine unavailable: %s", _e)
    _realtime_available = False

try:
    from context_agent.context_layer import Context  # noqa: F401
    from context_agent.sentence_fixer import fix_sentence
    from context_agent.sign_sentence import SignSentence
    _context_available = True
except Exception as _e:
    logger.warning("Context Agent unavailable: %s", _e)
    _context_available = False

try:
    from app.translation_utils import (
        text_to_speech_ar,
        text_to_speech_en,
        transcribe_audio,
        translate_to_arabic,
    )
    _translation_available = True
except Exception as _e:
    logger.warning("Translation utilities unavailable: %s", _e)
    _translation_available = False

try:
    from app.ocr_utils import run_ocr_pipeline
    _ocr_available = True
except Exception as _e:
    logger.warning("OCR unavailable: %s", _e)
    _ocr_available = False

from app.ui_theme import (  # noqa: E402
    CARD_OCR_HTML,
    CARD_SIGN_HTML,
    CARD_VOICE_HTML,
    CUSTOM_CSS,
    DASHBOARD_HERO_HTML,
    FOOTER_CTA_HTML,
    HOW_IT_WORKS_HTML,
    SIDEBAR_BRAND_HTML,
    SIDEBAR_FOOTER_HTML,
    create_theme,
    page_header_html,
)

# ---------------------------------------------------------------------------
# Constants & Model Singletons
# ---------------------------------------------------------------------------

WEIGHTS_DIR = ROOT / "weights"
WORD_BANK_MAX = None   # Unlimited glosses accumulated in the word bank
MAX_UPLOAD_SLOTS = 10  # Video slots in the Upload tab

# Built-in Context Layer scenario vocabularies (context_agent/context_layer.py)
CONTEXT_SCENARIOS: dict[str, list[str]] = {
    "None (General)": [],
    "Medical / Hospital": [
        "doctor", "medicine", "hospital", "help", "pain", "water", "need", "sick", "hurt",
    ],
    "School / Education": [
        "school", "book", "teacher", "student", "learn", "read", "write", "class", "study",
    ],
    "Daily / Conversation": [
        "hello", "please", "thank", "yes", "no", "who", "what", "where", "go", "drink", "eat",
    ],
}

# Offline Sign-to-Text singleton
_sign_lock = threading.Lock()
_sign_model = None
_idx_to_gloss = None
_device = None

# Real-Time Webcam Engine singleton (thread-safe via _rt_lock)
_rt_lock = threading.Lock()
_rt_engine: "RealtimeSignEngine | None" = None


def _load_sign_model():
    global _sign_model, _idx_to_gloss, _device
    with _sign_lock:
        if _sign_model is not None:
            return
        if not _sign2text_available:
            raise RuntimeError("Sign-to-Text dependencies are not installed.")
        import torch
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading Sign-to-Text model on %s ...", _device)
        _sign_model, _idx_to_gloss = load_agent_models(WEIGHTS_DIR, device=_device)
        logger.info("Sign-to-Text model ready (%d classes).", len(_idx_to_gloss))


def _get_rt_engine() -> "RealtimeSignEngine":
    """Lazy-load RealtimeSignEngine under _rt_lock."""
    global _rt_engine
    if _rt_engine is None:
        if not _realtime_available:
            raise RuntimeError("RealtimeSignEngine is not available.")
        logger.info("Initialising RealtimeSignEngine ...")
        _rt_engine = RealtimeSignEngine(
            weights_dir=WEIGHTS_DIR,
            max_sequence_len=WORD_BANK_MAX,
        )
        logger.info("RealtimeSignEngine ready.")
    return _rt_engine


# ---------------------------------------------------------------------------
# Word-bank helpers
# ---------------------------------------------------------------------------

def _append_to_bank(current_bank: str, new_gloss: str) -> tuple[str, str]:
    """Append *new_gloss* to space-separated *current_bank* (unlimited by default)."""
    clean = (new_gloss or "").strip().upper()
    if not clean:
        return current_bank, ""

    words = current_bank.strip().split() if current_bank and current_bank.strip() else []

    if WORD_BANK_MAX and WORD_BANK_MAX > 0 and len(words) >= WORD_BANK_MAX:
        words = [clean]
        note = f"🔄 Bank was full ({WORD_BANK_MAX} words) — auto-reset. New word: **{clean}**"
    else:
        words.append(clean)
        count_label = (
            f"{len(words)}/{WORD_BANK_MAX}"
            if WORD_BANK_MAX
            else f"{len(words)} word{'s' if len(words) != 1 else ''}"
        )
        note = f"📝 Added **{clean}** — `{'  '.join(words)}` ({count_label})"

    return " ".join(words), note


def _format_engine_sequence(seq: list[str]) -> str:
    return " ".join(w.strip().upper() for w in seq if w and w.strip())


# ---------------------------------------------------------------------------
# Upload Video pipeline handlers
# ---------------------------------------------------------------------------

def _get_scenario_words(scenario_name: str) -> list[str]:
    return list(CONTEXT_SCENARIOS.get(scenario_name or "None (General)", []))


def _predict_from_path(video_path: str, scenario_name: str = "None (General)") -> tuple[str, float, str, str]:
    """Run LangGraph preprocessing agent + SHuBERT classifier on a video file."""
    try:
        _load_sign_model()
    except Exception as exc:
        return "", 0.0, "", f"❌ Model load failed: {exc}"

    base_work = ROOT / "scratch" / "app_inference"
    base_work.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(dir=base_work) as run_dir:
            feats = extract_features_from_video(Path(video_path), Path(run_dir), WEIGHTS_DIR)
    except Exception as exc:
        return "", 0.0, "", f"❌ Preprocessing failed: {exc}"

    try:
        result = predict_sign_features(_sign_model, feats, _idx_to_gloss, device=_device)
    except Exception as exc:
        return "", 0.0, "", f"❌ Prediction failed: {exc}"

    top5 = result.get("top5", [])
    gloss = result.get("top1_gloss", "")
    score = float(result.get("top1_score", 0.0))

    scenario_words = _get_scenario_words(scenario_name)
    if _context_available and scenario_words and top5:
        ss = SignSentence(lang="en", scenario_words=scenario_words, scenario_name=scenario_name)
        reranked = ss.rerank([(c["gloss"], c["score"]) for c in top5])
        if reranked:
            gloss = reranked[0][0]
            orig = next((c["score"] for c in top5 if c["gloss"] == gloss), score)
            score = float(orig)

    report = feats.get("report", "")
    q_score = feats.get("quality_score")
    prep_note = f"🧠 Quality {q_score}/10 — {report}" if report else ""
    return gloss, score, prep_note, ""


def run_sign_to_text(video_path: str, current_bank: str, scenario_name: str = "None (General)"):
    """Predict a single uploaded video and append its gloss to the word bank."""
    if not video_path:
        return current_bank, "⚠️ Please upload a video first.", current_bank

    gloss, score, prep_note, err = _predict_from_path(video_path, scenario_name=scenario_name)
    if err:
        return current_bank, err, current_bank

    new_bank, bank_note = _append_to_bank(current_bank, gloss)
    status = f"✅ Predicted: **{gloss.upper()}** ({score:.1%}) — {bank_note}"
    if prep_note:
        status += f"\n\n{prep_note}"
    return new_bank, status, new_bank


def reveal_next_video_slot(visible_count: int):
    """Reveal one more video upload row (up to MAX_UPLOAD_SLOTS) without clearing existing ones."""
    next_count = min(int(visible_count) + 1, MAX_UPLOAD_SLOTS)
    row_updates = [gr.update(visible=(i <= next_count)) for i in range(2, MAX_UPLOAD_SLOTS + 1)]
    if int(visible_count) >= MAX_UPLOAD_SLOTS:
        msg = f"ℹ️ All {MAX_UPLOAD_SLOTS} upload slots are open. Replace any slot and click Predict to keep adding."
    else:
        msg = f"➕ Added Video #{next_count} slot below (previous videos kept intact)."
    return [next_count, msg, *row_updates]


def clear_upload_bank():
    return "", "🗑 Word bank cleared.", ""


# ---------------------------------------------------------------------------
# Live Webcam streaming handlers (RealtimeSignEngine)
# ---------------------------------------------------------------------------

def warm_live_engine():
    """Pre-load RealtimeSignEngine when the user enters the Live Camera workspace."""
    if not _realtime_available:
        return "❌ RealtimeSignEngine is not available."
    try:
        with _rt_lock:
            _get_rt_engine()
        return "✅ Live Engine ready! Click the camera icon inside **Webcam Input** and raise your hand to sign."
    except Exception as exc:
        return f"❌ Engine load failed: {exc}"


def process_webcam_frame(frame_rgb: np.ndarray, current_bank: str):
    """Stream webcam frame through RealtimeSignEngine -> skeleton + live guess + auto-commit."""
    if frame_rgb is None:
        return gr.skip(), gr.skip(), gr.skip(), "👁 Stream stopped — click the webcam icon to restart."

    if not _realtime_available:
        return frame_rgb, gr.skip(), gr.skip(), "❌ RealtimeSignEngine is not available."

    h, w = frame_rgb.shape[:2]
    if w > 640:
        new_h = max(1, int(h * (640.0 / w)))
        frame_rgb = cv2.resize(frame_rgb, (640, new_h), interpolation=cv2.INTER_AREA)

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    with _rt_lock:
        try:
            engine = _get_rt_engine()
            annotated_bgr, pred = engine.process_frame(frame_bgr)
            active_signing = engine.hand_up_counter >= 2
            seq = list(engine.current_sequence)
        except Exception as exc:
            logger.warning("process_frame error: %s", exc)
            return frame_rgb, gr.skip(), gr.skip(), f"⚠️ Frame error: {exc}"

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    engine_bank = _format_engine_sequence(seq)

    bank_changed = engine_bank != (current_bank or "").strip().upper()
    out_state = engine_bank if bank_changed else gr.skip()
    out_textbox = engine_bank if bank_changed else gr.skip()

    if active_signing and pred:
        gloss = pred.get("top1_gloss", "").upper()
        pct = pred.get("top1_percentage", "")
        top3 = pred.get("top5", [])[:3]
        top3_str = " | ".join(f"{c['gloss'].upper()} ({c['percentage']})" for c in top3)
        status = f"🔴 **LIVE GUESS:** **{gloss}** ({pct}) — Top 3: {top3_str}"
    elif active_signing:
        status = "🟡 **SIGNING DETECTED** — Collecting initial frames for live guess..."
    elif bank_changed and seq:
        last_word = seq[-1].upper()
        pct = pred.get("top1_percentage", "") if pred else ""
        status = (
            f"✅ **COMMITTED:** **{last_word}** ({pct}) — "
            f"Bank ({len(seq)} words): `{'  '.join(w.upper() for w in seq)}`"
        )
    elif pred and seq:
        last_word = seq[-1].upper()
        pct = pred.get("top1_percentage", "")
        status = (
            f"✋ **READY** ({len(seq)} words) — Last: **{last_word}** ({pct}) | "
            f"Raise hands above the line for next sign."
        )
    else:
        status = "👁 **IDLE** — Raise your hand above the threshold line to start signing."

    return annotated_rgb, out_state, out_textbox, status


def clear_live_bank():
    """Clear both the UI bank and RealtimeSignEngine's internal sequence."""
    with _rt_lock:
        if _rt_engine is not None:
            _rt_engine.reset(clear_sequence=True)
    return "", "🗑 Word bank cleared.", ""


def sync_live_bank_from_user(text: str):
    """Keep RealtimeSignEngine.current_sequence synced when user edits the textbox manually."""
    words = [w.strip().lower() for w in (text or "").strip().split() if w.strip()]
    if WORD_BANK_MAX and WORD_BANK_MAX > 0:
        words = words[:WORD_BANK_MAX]
    clean_bank = " ".join(w.upper() for w in words)
    with _rt_lock:
        if _rt_engine is not None:
            _rt_engine.current_sequence = words
    return clean_bank


# ---------------------------------------------------------------------------
# Downstream agent handlers (Context Agent -> Translation -> TTS / OCR / STT)
# ---------------------------------------------------------------------------

def _format_context_status(
    method: str,
    model: str,
    sec: float,
    changes: list[str],
    ambiguous: bool = False,
    rejected: list[str] | None = None,
) -> str:
    label = f"LLM ({model})" if method == "llm" else "basic fallback"
    msg = f"✅ Fixed via {label} in {sec:.1f}s"
    if changes:
        msg += f" | Changes: {', '.join(changes)}"
    if ambiguous:
        msg += " | ⚠️ Phrased as question — verify '?'."
    if rejected:
        msg += f" | 🛡 Filtered words: {', '.join(rejected)}"
    return msg


def run_context_agent(raw_text: str, scenario_name: str = "None (General)"):
    """Build a grammatical sentence from sign-language glosses via SignSentence + Context."""
    if not raw_text or not raw_text.strip():
        return "", "⚠️ No text to process."
    if not _context_available:
        return "", "❌ Context Agent is not available."
    try:
        ss = SignSentence(
            lang="auto",
            scenario_words=_get_scenario_words(scenario_name),
            scenario_name=scenario_name,
        )
        ss.sync_words(raw_text.strip().split())
        res = ss.build()
        if res.get("status") != "ok":
            return "", f"⚠️ {res.get('advice', 'No words to build.')}"
        status = _format_context_status(
            method=res.get("method", "basic"),
            model=res.get("model", ""),
            sec=float(res.get("sec", 0.0)),
            changes=res.get("changes", []),
            ambiguous=bool(res.get("ambiguous", False)),
            rejected=res.get("rejected", []),
        )
        return res["sentence"], status
    except Exception as exc:
        return "", f"❌ Context Agent error: {exc}"


def run_ocr_context_agent(raw_text: str):
    """Fix grammar and punctuation of OCR/STT text via sentence_fixer."""
    if not raw_text or not raw_text.strip():
        return "", "⚠️ No text to process."
    if not _context_available:
        return "", "❌ Context Agent is not available."
    try:
        sentence, info = fix_sentence(raw_text.strip(), lang="auto", return_info=True)
        status = _format_context_status(
            method=info.get("method", "basic"),
            model=info.get("model", ""),
            sec=float(info.get("sec", 0.0)),
            changes=info.get("changes", []),
            ambiguous=bool(info.get("ambiguous", False)),
            rejected=info.get("rejected_llm", []),
        )
        return sentence, status
    except Exception as exc:
        return "", f"❌ Context Agent error: {exc}"


def run_translate(english_sentence: str):
    """Translate an English sentence to Arabic using the Phase 7 Groq service."""
    if not english_sentence or not english_sentence.strip():
        return "", "⚠️ No English sentence to translate."
    if not _translation_available:
        return "", "❌ Translation utilities are not available."
    try:
        arabic = translate_to_arabic(english_sentence.strip())
        return arabic, "✅ Translation complete."
    except Exception as exc:
        return "", f"❌ Translation error: {exc}"


def _write_temp_mp3(audio_bytes: bytes) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp.write(audio_bytes)
    tmp.close()
    return tmp.name


def run_tts_en(english_sentence: str):
    if not english_sentence or not english_sentence.strip():
        return None, "⚠️ No English sentence for audio."
    if not _translation_available:
        return None, "❌ Translation utilities are not available."
    try:
        return _write_temp_mp3(text_to_speech_en(english_sentence.strip())), "✅ English audio ready."
    except Exception as exc:
        return None, f"❌ TTS error: {exc}"


def run_tts_ar(arabic_text: str):
    if not arabic_text or not arabic_text.strip():
        return None, "⚠️ No Arabic text for audio."
    if not _translation_available:
        return None, "❌ Translation utilities are not available."
    try:
        return _write_temp_mp3(text_to_speech_ar(arabic_text.strip())), "✅ Arabic audio ready."
    except Exception as exc:
        return None, f"❌ TTS error: {exc}"


def run_ocr(image_path: str):
    if not image_path:
        return "", "⚠️ Please upload an image first."
    if not _ocr_available:
        return "", "❌ OCR is not available. Install paddlepaddle and paddleocr."
    try:
        text = run_ocr_pipeline(image_path)
        return text, "✅ Text extracted successfully."
    except Exception as exc:
        return "", f"❌ OCR error: {exc}"


def run_audio_stt(audio_path: str, language: str = "auto"):
    """Transcribe uploaded/recorded speech using Phase 7 Whisper STT."""
    if not audio_path:
        return "", "⚠️ Please upload or record audio first."
    if not _translation_available:
        return "", "❌ Speech-to-Text utilities are not available."
    try:
        res = transcribe_audio(audio_path, language=language)
        lang = res.get("language", "unknown")
        dur = res.get("duration_s")
        dur_str = f" ({dur:.1f}s)" if isinstance(dur, (int, float)) else ""
        return res["text"], f"✅ Transcribed ({lang}{dur_str} via faster-whisper)"
    except Exception as exc:
        return "", f"❌ STT error: {exc}"


# ---------------------------------------------------------------------------
# Full workspace reset & history helpers
# ---------------------------------------------------------------------------

def reset_sign_tab():
    """Clear all 10 upload slots, collapse slots 2..10, and reset bank & outputs."""
    empty_videos = [None] * MAX_UPLOAD_SLOTS
    empty_statuses = [_STATUS_SIGN] + [""] * (MAX_UPLOAD_SLOTS - 1)
    hidden_rows = [gr.update(visible=False) for _ in range(2, MAX_UPLOAD_SLOTS + 1)]
    return [
        1,              # visible_slots_state
        "",             # add_slot_status
        *empty_videos,
        *empty_statuses,
        *hidden_rows,
        "",             # word_bank_state
        "",             # gloss_display
        "",             # status_ctx
        "",             # english_box
        "",             # status_trans
        "",             # arabic_box
        "",             # status_audio
        None,           # audio_out_en
        None,           # audio_out_ar
    ]


def reset_live_tab():
    """Reset RealtimeSignEngine state (keeping GPU models loaded) and clear UI outputs."""
    with _rt_lock:
        if _rt_engine is not None:
            _rt_engine.reset(clear_sequence=True)
    return (
        None,           # webcam_out
        "",             # word_bank_live
        "",             # gloss_live
        "🗑 Live session reset — raise hands to start a new sentence.",
        "",             # status_live_ctx
        "",             # english_live
        "",             # status_live_trans
        "",             # arabic_live
        "",             # status_live_audio
        None,           # audio_live_en
        None,           # audio_live_ar
    )


def reset_ocr_tab():
    return None, "", _STATUS_OCR, "", "", "", "", "", None, None


def reset_audio_tab():
    return None, "auto", "", _STATUS_AUDIO, "", "", "", "", "", None, None


def _append_history(history: list | None, source: str, raw_in: str, english: str, arabic: str):
    """Record a completed translation in the session history table (newest first)."""
    rows = list(history or [])
    en = (english or "").strip()
    ar = (arabic or "").strip()
    if not en and not ar:
        return rows, rows
    entry = [time.strftime("%H:%M:%S"), source, (raw_in or "").strip()[:80], en, ar]
    updated = [entry, *rows][:50]
    return updated, updated


# ---------------------------------------------------------------------------
# Reusable UI Builders
# ---------------------------------------------------------------------------

_STATUS_SIGN = "Ready — upload a video and click **▶ Predict Sign**."
_STATUS_OCR = "Ready — upload an image and click **🔍 Extract Text**."
_STATUS_AUDIO = "Ready — upload or record audio and click **🎧 Transcribe Audio**."
_STATUS_LIVE = (
    "👁 Click the **camera button** inside Webcam Input, then raise your hand above the line. "
    "You will see skeleton lines & real-time guesses; lower your hand to stop and commit the word."
)

_PAGES = ("home", "sign", "voice", "ocr", "history")


def _switch_page(target: str):
    """Return visibility updates for pages and active CSS classes for sidebar buttons."""
    page_updates = [gr.update(visible=(p == target)) for p in _PAGES]
    nav_updates = [
        gr.update(elem_classes=["sb-nav-active"] if p == target else ["sb-nav-btn"])
        for p in _PAGES
    ]
    return [*page_updates, *nav_updates]


def _switch_sign_mode(mode: str):
    """Toggle between Camera mode and Upload Video mode inside Sign Language workspace."""
    is_cam = mode == "cam"
    return (
        gr.update(visible=is_cam),
        gr.update(visible=not is_cam),
        gr.update(elem_classes=["sb-pill-active"] if is_cam else ["sb-pill-idle"]),
        gr.update(elem_classes=["sb-pill-active"] if not is_cam else ["sb-pill-idle"]),
    )


def _build_result_panel(text_label: str = "Recognized Text", ctx_btn_label: str = "🔧 Fix Sentence"):
    """Reusable right-hand result card matching the AccessAI workspace layout."""
    with gr.Column(elem_classes=["sb-panel"]):
        with gr.Row():
            btn_ctx = gr.Button(ctx_btn_label, variant="primary", size="sm")
            btn_translate = gr.Button("🌍 Translate to Arabic", variant="secondary", size="sm")
            btn_tts_en = gr.Button("🔊 English Audio", variant="secondary", size="sm")
            btn_tts_ar = gr.Button("🔊 Arabic Audio", variant="secondary", size="sm")

        status_ctx = gr.Markdown("")

        with gr.Row():
            english_box = gr.Textbox(
                label=text_label,
                lines=3,
                interactive=False,
                placeholder="Clean sentence appears here …",
                elem_classes=["sb-english-box"],
            )
            arabic_box = gr.Textbox(
                label="Translation (Arabic)",
                lines=3,
                interactive=False,
                placeholder="الترجمة العربية تظهر هنا …",
                elem_classes=["sb-arabic-box"],
            )

        with gr.Row():
            status_trans = gr.Markdown("")
            status_audio = gr.Markdown("")

        audio_en = gr.Audio(label="English Audio", type="filepath")
        audio_ar = gr.Audio(label="Arabic Audio", type="filepath")

    return (
        btn_ctx, btn_translate, btn_tts_en, btn_tts_ar,
        status_ctx, english_box, arabic_box,
        status_trans, status_audio, audio_en, audio_ar,
    )


def _wire_translation_and_audio(
    source_label: str,
    raw_input_comp,
    english_box,
    arabic_box,
    btn_translate,
    btn_tts_en,
    btn_tts_ar,
    status_trans,
    status_audio,
    audio_en,
    audio_ar,
    history_state,
    history_table,
):
    """Connect Translate, EN TTS, AR TTS, and session history logging."""
    btn_translate.click(
        fn=run_translate,
        inputs=[english_box],
        outputs=[arabic_box, status_trans],
    ).then(
        fn=lambda h, raw, en, ar: _append_history(h, source_label, raw, en, ar),
        inputs=[history_state, raw_input_comp, english_box, arabic_box],
        outputs=[history_state, history_table],
    )
    btn_tts_en.click(
        fn=run_tts_en,
        inputs=[english_box],
        outputs=[audio_en, status_audio],
    )
    btn_tts_ar.click(
        fn=run_tts_ar,
        inputs=[arabic_box],
        outputs=[audio_ar, status_audio],
    )


# ---------------------------------------------------------------------------
# Main UI Builder
# ---------------------------------------------------------------------------

def build_ui():
    with gr.Blocks(title="AccessAI — SignBridge Accessibility Platform", fill_width=True) as demo:

        history_state = gr.State([])

        with gr.Row(elem_classes=["sb-shell"]):

            # ==============================================================
            # LEFT SIDEBAR (Dark Navy Navigation)
            # ==============================================================
            with gr.Column(scale=1, min_width=235, elem_classes=["sb-sidebar"]):
                gr.HTML(SIDEBAR_BRAND_HTML)
                nav_home = gr.Button("🏠  Dashboard", elem_classes=["sb-nav-active"])
                nav_sign = gr.Button("🤟  Sign Language", elem_classes=["sb-nav-btn"])
                nav_voice = gr.Button("🎙️  Voice to Text", elem_classes=["sb-nav-btn"])
                nav_ocr = gr.Button("🖼️  Image to Text (OCR)", elem_classes=["sb-nav-btn"])
                nav_history = gr.Button("🕘  History", elem_classes=["sb-nav-btn"])
                gr.HTML(SIDEBAR_FOOTER_HTML)

            # ==============================================================
            # RIGHT WORKSPACE PAGES
            # ==============================================================
            with gr.Column(scale=5, elem_classes=["sb-main"]):

                # ----------------------------------------------------------
                # PAGE 1: DASHBOARD / HOME
                # ----------------------------------------------------------
                with gr.Column(visible=True) as page_home:
                    gr.HTML(page_header_html(
                        "Dashboard",
                        "Choose an input method to start recognizing, translating, and listening.",
                        "AI Accessibility Platform",
                    ))
                    gr.HTML(DASHBOARD_HERO_HTML)

                    gr.Markdown("### Multiple Input Options")
                    with gr.Row():
                        with gr.Column(elem_classes=["sb-card-sign"]):
                            gr.HTML(CARD_SIGN_HTML)
                            btn_card_sign = gr.Button("Start Sign Language →", variant="primary")
                        with gr.Column(elem_classes=["sb-card-voice"]):
                            gr.HTML(CARD_VOICE_HTML)
                            btn_card_voice = gr.Button("Start Voice to Text →", variant="primary")
                        with gr.Column(elem_classes=["sb-card-ocr"]):
                            gr.HTML(CARD_OCR_HTML)
                            btn_card_ocr = gr.Button("Start Image OCR →", variant="primary")

                    gr.HTML(HOW_IT_WORKS_HTML)
                    gr.HTML(FOOTER_CTA_HTML)

                # ----------------------------------------------------------
                # PAGE 2: SIGN LANGUAGE TO TEXT (Use Camera | Upload Video)
                # ----------------------------------------------------------
                with gr.Column(visible=False) as page_sign:
                    gr.HTML(page_header_html(
                        "Sign Language to Text",
                        "Convert sign language from your camera or uploaded videos into clean English, Arabic & audio.",
                        "SHuBERT + LangGraph + Context Agent",
                    ))

                    with gr.Row(elem_classes=["sb-mode-bar"]):
                        btn_back_sign = gr.Button("← Dashboard", variant="secondary", size="sm", scale=0)
                        mode_cam_btn = gr.Button("📷 Use Camera", elem_classes=["sb-pill-active"], scale=0)
                        mode_vid_btn = gr.Button("📂 Upload Video", elem_classes=["sb-pill-idle"], scale=0)

                    # ---- Mode A: Live Camera ----------------------------
                    with gr.Column(visible=True) as panel_live_cam:
                        word_bank_live = gr.State("")
                        with gr.Row():
                            with gr.Column(scale=1, elem_classes=["sb-panel"]):
                                with gr.Row():
                                    webcam_in = gr.Image(
                                        label="Webcam Input",
                                        sources=["webcam"],
                                        streaming=True,
                                        type="numpy",
                                        format="jpeg",
                                        show_label=False,
                                        buttons=[],
                                        webcam_options=gr.WebcamOptions(mirror=True),
                                        height=310,
                                    )
                                    webcam_out = gr.Image(
                                        label="Live View",
                                        type="numpy",
                                        format="jpeg",
                                        show_label=False,
                                        buttons=[],
                                        height=310,
                                    )
                                status_live = gr.Markdown(_STATUS_LIVE)
                                with gr.Row():
                                    gloss_live = gr.Textbox(
                                        label="📝 Accumulated Glosses (unlimited)",
                                        placeholder="Committed signs appear automatically …",
                                        lines=2,
                                        interactive=True,
                                    )
                                    scenario_live = gr.Dropdown(
                                        choices=list(CONTEXT_SCENARIOS.keys()),
                                        value="None (General)",
                                        label="🧭 Context Scenario",
                                        scale=0,
                                    )
                                with gr.Row():
                                    btn_clear_live = gr.Button("🗑 Clear Bank", variant="secondary", size="sm")
                                    btn_reset_live = gr.Button("🔄 Reset Session", variant="stop", size="sm")

                            with gr.Column(scale=1):
                                (
                                    btn_live_ctx, btn_live_translate, btn_live_tts_en, btn_live_tts_ar,
                                    status_live_ctx, english_live, arabic_live,
                                    status_live_trans, status_live_audio, audio_live_en, audio_live_ar,
                                ) = _build_result_panel("Recognized Text", "🔧 Fix with Context Agent")

                    # ---- Mode B: Upload Video ---------------------------
                    with gr.Column(visible=False) as panel_upload_vid:
                        word_bank_state = gr.State("")
                        visible_slots_state = gr.State(1)
                        with gr.Row():
                            with gr.Column(scale=1, elem_classes=["sb-panel"]):
                                scenario_upload = gr.Dropdown(
                                    choices=list(CONTEXT_SCENARIOS.keys()),
                                    value="None (General)",
                                    label="🧭 Context Scenario (optional — boosts matching signs)",
                                )

                                video_slots, predict_btns, slot_statuses, extra_rows = [], [], [], []
                                for idx in range(1, MAX_UPLOAD_SLOTS + 1):
                                    is_first = (idx == 1)
                                    with gr.Row(visible=is_first) as row:
                                        vid = gr.Video(label=f"📂 Sign Video #{idx}", sources=["upload"], height=210)
                                        with gr.Column():
                                            btn = gr.Button(f"▶ Predict Sign #{idx}", variant="primary")
                                            st = gr.Markdown(_STATUS_SIGN if is_first else "")
                                    video_slots.append(vid)
                                    predict_btns.append(btn)
                                    slot_statuses.append(st)
                                    if not is_first:
                                        extra_rows.append(row)

                                with gr.Row():
                                    btn_add_slot = gr.Button("➕ Add New Video", variant="secondary", size="sm")
                                    add_slot_status = gr.Markdown(
                                        f"_Add up to {MAX_UPLOAD_SLOTS} videos without clearing earlier ones._"
                                    )

                                gloss_display = gr.Textbox(
                                    label="📝 Accumulated Glosses (unlimited)",
                                    placeholder="Glosses appear here as you predict …",
                                    lines=2,
                                    interactive=True,
                                )
                                with gr.Row():
                                    btn_clear_bank = gr.Button("🗑 Clear Bank", variant="secondary", size="sm")
                                    btn_reset_sign = gr.Button("🔄 Reset All", variant="stop", size="sm")

                            with gr.Column(scale=1):
                                (
                                    btn_ctx, btn_translate, btn_tts_en, btn_tts_ar,
                                    status_ctx, english_box, arabic_box,
                                    status_trans, status_audio, audio_out_en, audio_out_ar,
                                ) = _build_result_panel("Recognized Text", "🔧 Fix with Context Agent")

                # ----------------------------------------------------------
                # PAGE 3: VOICE TO TEXT (Whisper STT)
                # ----------------------------------------------------------
                with gr.Column(visible=False) as page_voice:
                    gr.HTML(page_header_html(
                        "Voice to Text",
                        "Record your voice or upload an audio file for Whisper transcription, translation & Piper audio.",
                        "faster-whisper + Local Piper TTS",
                    ))
                    with gr.Row():
                        btn_back_voice = gr.Button("← Dashboard", variant="secondary", size="sm", scale=0)
                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["sb-panel"]):
                            audio_input = gr.Audio(
                                label="Upload or Record Audio",
                                type="filepath",
                                sources=["upload", "microphone"],
                            )
                            with gr.Row():
                                stt_lang = gr.Dropdown(
                                    choices=["auto", "en", "ar"],
                                    value="auto",
                                    label="Spoken Language",
                                )
                                btn_stt = gr.Button("🎧 Transcribe Audio", variant="primary")
                            status_stt = gr.Markdown(_STATUS_AUDIO)
                            stt_text_box = gr.Textbox(
                                label="Transcribed Text (editable)",
                                placeholder="Whisper transcript will appear here …",
                                lines=4,
                            )
                            btn_reset_audio = gr.Button("🔄 Reset Voice Workspace", variant="stop", size="sm")

                        with gr.Column(scale=1):
                            (
                                btn_stt_ctx, btn_stt_translate, btn_stt_tts_en, btn_stt_tts_ar,
                                status_stt_ctx, english_stt_box, arabic_stt_box,
                                status_stt_trans, status_stt_audio, audio_stt_en, audio_stt_ar,
                            ) = _build_result_panel("Clean English / Text", "🔧 Fix with Context Agent")

                # ----------------------------------------------------------
                # PAGE 4: IMAGE TO TEXT (OCR)
                # ----------------------------------------------------------
                with gr.Column(visible=False) as page_ocr:
                    gr.HTML(page_header_html(
                        "Image to Text (OCR)",
                        "Upload an image to extract Arabic or English text, reconstruct layout, translate & listen.",
                        "Phase 7 MasterOrchestrator",
                    ))
                    with gr.Row():
                        btn_back_ocr = gr.Button("← Dashboard", variant="secondary", size="sm", scale=0)
                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["sb-panel"]):
                            image_input = gr.Image(label="Upload Image", type="filepath", sources=["upload"], height=260)
                            with gr.Row():
                                btn_ocr = gr.Button("🔍 Extract Text", variant="primary")
                                btn_reset_ocr = gr.Button("🔄 Reset OCR", variant="stop")
                            status_ocr = gr.Markdown(_STATUS_OCR)
                            ocr_text_box = gr.Textbox(
                                label="Extracted Text (editable)",
                                placeholder="OCR output will appear here …",
                                lines=4,
                            )

                        with gr.Column(scale=1):
                            (
                                btn_ocr_ctx, btn_ocr_translate, btn_ocr_tts_en, btn_ocr_tts_ar,
                                status_ocr_ctx, english_ocr_box, arabic_ocr_box,
                                status_ocr_trans, status_ocr_audio, audio_ocr_en, audio_ocr_ar,
                            ) = _build_result_panel("Clean English / Text", "🔧 Fix with Context Agent")

                # ----------------------------------------------------------
                # PAGE 5: SESSION HISTORY
                # ----------------------------------------------------------
                with gr.Column(visible=False) as page_history:
                    gr.HTML(page_header_html(
                        "History",
                        "Recent translations generated during this session.",
                        "Session Log",
                    ))
                    with gr.Row():
                        btn_back_history = gr.Button("← Dashboard", variant="secondary", size="sm", scale=0)
                        btn_clear_history = gr.Button("🗑 Clear History", variant="stop", size="sm", scale=0)
                    with gr.Column(elem_classes=["sb-panel"]):
                        history_table = gr.Dataframe(
                            headers=["Time", "Source", "Input / Glosses", "English Sentence", "Arabic Translation"],
                            value=[],
                            interactive=False,
                            wrap=True,
                        )

        # ==================================================================
        # NAVIGATION WIRE-UP
        # ==================================================================
        page_outputs = [page_home, page_sign, page_voice, page_ocr, page_history]
        nav_outputs = [nav_home, nav_sign, nav_voice, nav_ocr, nav_history]
        all_nav_targets = page_outputs + nav_outputs

        for trigger, dest in [
            (nav_home, "home"),
            (btn_back_sign, "home"),
            (btn_back_voice, "home"),
            (btn_back_ocr, "home"),
            (btn_back_history, "home"),
            (nav_sign, "sign"),
            (btn_card_sign, "sign"),
            (nav_voice, "voice"),
            (btn_card_voice, "voice"),
            (nav_ocr, "ocr"),
            (btn_card_ocr, "ocr"),
            (nav_history, "history"),
        ]:
            ev = trigger.click(fn=lambda d=dest: _switch_page(d), inputs=[], outputs=all_nav_targets)
            if dest == "sign":
                ev.then(fn=warm_live_engine, inputs=[], outputs=[status_live])

        mode_outputs = [panel_live_cam, panel_upload_vid, mode_cam_btn, mode_vid_btn]
        mode_cam_btn.click(
            fn=lambda: _switch_sign_mode("cam"), inputs=[], outputs=mode_outputs,
        ).then(fn=warm_live_engine, inputs=[], outputs=[status_live])
        mode_vid_btn.click(
            fn=lambda: _switch_sign_mode("upload"), inputs=[], outputs=mode_outputs,
        )

        # ==================================================================
        # PIPELINE HANDLER WIRE-UP
        # ==================================================================

        # ---- Live Camera ----
        webcam_in.stream(
            fn=process_webcam_frame,
            inputs=[webcam_in, word_bank_live],
            outputs=[webcam_out, word_bank_live, gloss_live, status_live],
            show_progress="hidden",
            time_limit=None,
            stream_every=0.05,
        )
        btn_clear_live.click(
            fn=clear_live_bank, inputs=[], outputs=[word_bank_live, status_live, gloss_live],
        )
        gloss_live.input(
            fn=sync_live_bank_from_user, inputs=[gloss_live], outputs=[word_bank_live],
        )
        btn_live_ctx.click(
            fn=run_context_agent,
            inputs=[gloss_live, scenario_live],
            outputs=[english_live, status_live_ctx],
        )
        _wire_translation_and_audio(
            "Live Camera", gloss_live, english_live, arabic_live,
            btn_live_translate, btn_live_tts_en, btn_live_tts_ar,
            status_live_trans, status_live_audio, audio_live_en, audio_live_ar,
            history_state, history_table,
        )
        btn_reset_live.click(
            fn=reset_live_tab,
            inputs=[],
            outputs=[
                webcam_out, word_bank_live, gloss_live,
                status_live, status_live_ctx,
                english_live, status_live_trans, arabic_live,
                status_live_audio, audio_live_en, audio_live_ar,
            ],
        )

        # ---- Upload Video ----
        for vid, btn, st in zip(video_slots, predict_btns, slot_statuses):
            btn.click(
                fn=run_sign_to_text,
                inputs=[vid, word_bank_state, scenario_upload],
                outputs=[word_bank_state, st, gloss_display],
            )
        btn_add_slot.click(
            fn=reveal_next_video_slot,
            inputs=[visible_slots_state],
            outputs=[visible_slots_state, add_slot_status, *extra_rows],
        )
        btn_clear_bank.click(
            fn=clear_upload_bank, inputs=[], outputs=[word_bank_state, slot_statuses[0], gloss_display],
        )
        gloss_display.input(
            fn=lambda t: t, inputs=[gloss_display], outputs=[word_bank_state],
        )
        btn_ctx.click(
            fn=run_context_agent,
            inputs=[gloss_display, scenario_upload],
            outputs=[english_box, status_ctx],
        )
        _wire_translation_and_audio(
            "Upload Video", gloss_display, english_box, arabic_box,
            btn_translate, btn_tts_en, btn_tts_ar,
            status_trans, status_audio, audio_out_en, audio_out_ar,
            history_state, history_table,
        )
        btn_reset_sign.click(
            fn=reset_sign_tab,
            inputs=[],
            outputs=[
                visible_slots_state, add_slot_status,
                *video_slots, *slot_statuses, *extra_rows,
                word_bank_state, gloss_display,
                status_ctx, english_box,
                status_trans, arabic_box,
                status_audio, audio_out_en, audio_out_ar,
            ],
        )

        # ---- Voice to Text ----
        btn_stt.click(
            fn=run_audio_stt, inputs=[audio_input, stt_lang], outputs=[stt_text_box, status_stt],
        )
        btn_stt_ctx.click(
            fn=run_ocr_context_agent, inputs=[stt_text_box], outputs=[english_stt_box, status_stt_ctx],
        )
        _wire_translation_and_audio(
            "Voice to Text", stt_text_box, english_stt_box, arabic_stt_box,
            btn_stt_translate, btn_stt_tts_en, btn_stt_tts_ar,
            status_stt_trans, status_stt_audio, audio_stt_en, audio_stt_ar,
            history_state, history_table,
        )
        btn_reset_audio.click(
            fn=reset_audio_tab,
            inputs=[],
            outputs=[
                audio_input, stt_lang, stt_text_box, status_stt, status_stt_ctx,
                english_stt_box, status_stt_trans, arabic_stt_box,
                status_stt_audio, audio_stt_en, audio_stt_ar,
            ],
        )

        # ---- Image to Text (OCR) ----
        btn_ocr.click(
            fn=run_ocr, inputs=[image_input], outputs=[ocr_text_box, status_ocr],
        )
        btn_ocr_ctx.click(
            fn=run_ocr_context_agent, inputs=[ocr_text_box], outputs=[english_ocr_box, status_ocr_ctx],
        )
        _wire_translation_and_audio(
            "Image OCR", ocr_text_box, english_ocr_box, arabic_ocr_box,
            btn_ocr_translate, btn_ocr_tts_en, btn_ocr_tts_ar,
            status_ocr_trans, status_ocr_audio, audio_ocr_en, audio_ocr_ar,
            history_state, history_table,
        )
        btn_reset_ocr.click(
            fn=reset_ocr_tab,
            inputs=[],
            outputs=[
                image_input, ocr_text_box, status_ocr, status_ocr_ctx,
                english_ocr_box, status_ocr_trans, arabic_ocr_box,
                status_ocr_audio, audio_ocr_en, audio_ocr_ar,
            ],
        )

        # ---- History ----
        btn_clear_history.click(fn=lambda: ([], []), inputs=[], outputs=[history_state, history_table])

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    _env_port = os.getenv("GRADIO_SERVER_PORT")
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(_env_port) if _env_port else None,
        share=False,
        inbrowser=True,
        theme=create_theme(),
        css=CUSTOM_CSS,
    )
