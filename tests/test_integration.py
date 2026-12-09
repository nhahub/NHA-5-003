"""Portable integration tests for the GitHub release bundle."""
import importlib.util
import sys
import warnings
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 1. Load app.py without shadowing the `app/` package
spec = importlib.util.spec_from_file_location("app_entry", ROOT / "app.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# 2. Build UI and check zero Gradio theme warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    demo = mod.build_ui()
    gradio_theme_warnings = [x for x in w if "Blocks constructor" in str(x.message)]
    assert not gradio_theme_warnings, f"Unexpected Gradio theme warnings: {gradio_theme_warnings}"
print(f"[1] build_ui() OK ({len(demo.blocks)} blocks, 0 theme warnings)")

# 3. Verify navigation, mode toggles, word bank, history & tab resets
res_nav = mod._switch_page("sign")
assert len(res_nav) == 10 and res_nav[1]["visible"] is True
assert mod._switch_sign_mode("upload")[1]["visible"] is True
h_state, h_tbl = mod._append_history([], "Sign Language", "WHO SCHOOL GO", "Who goes to school?", "من يذهب إلى المدرسة؟")
assert len(h_state) == 1 and len(h_tbl) == 1

bank = ""
for w_word in ["WHO", "SCHOOL", "GO", "TODAY", "PLEASE", "THANK", "DOCTOR"]:
    bank, _ = mod._append_to_bank(bank, w_word)
assert bank == "WHO SCHOOL GO TODAY PLEASE THANK DOCTOR"
assert len(mod.reset_sign_tab()) == 2 + mod.MAX_UPLOAD_SLOTS * 2 + (mod.MAX_UPLOAD_SLOTS - 1) + 9
assert len(mod.reset_live_tab()) == 11
assert len(mod.reset_ocr_tab()) == 10
assert len(mod.reset_audio_tab()) == 11
print("[2] Navigation, mode toggles, history, unlimited bank & resets OK")

# 4. Verify Context Agent offline/online fallback cleanly
fixed_en, _ = mod.run_context_agent("WHO SCHOOL GO", "School / Education")
assert fixed_en.strip(), "Expected non-empty sentence from Context Agent"
print(f"[3] Context Agent OK: {fixed_en!r}")

# 5. Verify optional binary weights & Piper models cleanly if placed locally
weights_ok = (ROOT / "weights" / "best_finetuned_shubert_encoder.pt").is_file()
if weights_ok:
    sample_vid = ROOT / "sample_videos" / "06_who_63226.mp4"
    new_bank, status_s2t, _ = mod.run_sign_to_text(str(sample_vid), "", "School / Education")
    assert new_bank != "" and "Quality" in status_s2t
    print(f"[4] Full video Sign-to-Text OK: {new_bank}")
else:
    print("[4] Skipped heavy model inference (binary weights excluded from Git bundle)")

print("\n=== GITHUB BUNDLE INTEGRATION CHECKS PASSED ===")
