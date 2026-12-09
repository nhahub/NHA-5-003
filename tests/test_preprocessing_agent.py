"""
Portable tests for src/preprocessing_agent.py (LangGraph + openai/gpt-oss-120b):
  1. Module imports cleanly
  2. Graph compiles with all expected nodes (_get_graph)
  3. Public API signature has expected parameters
  4. Invalid video triggers planner -> diagnoser early abort cleanly
  5. Optional full real-video run when model weights are present in weights/
"""

import inspect
import sys
import tempfile
import traceback
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

PASS = []
FAIL = []


def check(name, fn):
    try:
        fn()
        PASS.append(name)
        print(f"  PASS  {name}")
    except Exception as exc:
        FAIL.append(name)
        print(f"  FAIL  {name}: {exc}")
        traceback.print_exc()


def test_import():
    from src.preprocessing_agent import (
        extract_features_from_video,
        _get_graph,
        _get_llm_model,
        PipelineState,
        PreprocessingError,
    )
    assert _get_llm_model() == "openai/gpt-oss-120b"


def test_graph_nodes():
    from src.preprocessing_agent import _get_graph
    g = _get_graph()
    expected = {
        "__start__",
        "planner",
        "stage1_yolo",
        "stage2_mediapipe",
        "stage3_crops",
        "stage4_body",
        "stage4_dino",
        "supervisor",
        "diagnoser",
        "reporter",
    }
    missing = expected - set(g.nodes)
    assert not missing, f"Missing graph nodes: {missing}"


def test_signature():
    from src.preprocessing_agent import extract_features_from_video
    params = list(inspect.signature(extract_features_from_video).parameters)
    assert params == ["video_path", "work_dir", "weights_dir", "python_bin"], f"Unexpected params: {params}"


def test_invalid_video_diagnoser():
    from src.preprocessing_agent import extract_features_from_video, PreprocessingError
    with tempfile.TemporaryDirectory() as tmp:
        missing_vid = Path(tmp) / "nonexistent.mp4"
        try:
            extract_features_from_video(missing_vid, Path(tmp) / "work", ROOT / "weights")
            raise AssertionError("Expected PreprocessingError for nonexistent video")
        except PreprocessingError as err:
            assert err.stage == "planner", f"Expected planner stage error, got {err.stage}"
            assert err.message.strip(), "Expected non-empty diagnosis message"


def test_real_video_if_weights_present():
    from src.preprocessing_agent import extract_features_from_video
    req = ROOT / "weights" / "yolov8n.pt"
    vid = ROOT / "sample_videos" / "09_yes_64293.mp4"
    if not req.is_file() or not vid.is_file():
        print("        (skipped real-video run: binary weights not placed in weights/)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        res = extract_features_from_video(vid, Path(tmp), ROOT / "weights")
        T = res["frames"]
        assert T > 0
        assert res["face"].shape == (T, 384)
        assert res["hand1"].shape == (T, 384)
        assert res["hand2"].shape == (T, 384)
        assert res["body"].shape == (T, 14)


check("import preprocessing_agent", test_import)
check("graph has all expected nodes (_get_graph)", test_graph_nodes)
check("extract_features_from_video signature", test_signature)
check("invalid video triggers planner -> diagnoser", test_invalid_video_diagnoser)
check("real sample video (when weights present)", test_real_video_if_weights_present)

print(f"\n{'=' * 55}")
print(f"Results: {len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    sys.exit(1)
print("All preprocessing agent tests passed!")
