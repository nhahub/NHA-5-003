"""
new agent/src/preprocessing_agent.py
--------------------------------------
LangGraph video-preprocessing agent for SignBridge.

  planner      deterministic: probes the video + cache, validates required files, decides which stages run
  stage1..4    subprocess stages: YOLO crop -> MediaPipe -> face/hand crops -> body features -> DINOv2 features
  supervisor   deterministic quality gate: feature shapes, frame counts, landmark visibility
  diagnoser    LLM-assisted error explanation; the retry decision is guarded by deterministic rules
  reporter     LLM-written UI summary (deterministic fallback); never changes the score

  START -> planner -> stage1 -> stage2 -> stage3 -> stage4_body -> stage4_dino -> supervisor -> reporter -> END
  Any stage error / rejected quality -> diagnoser -> (recoverable and revision < MAX_REVISIONS) ? planner : END
  Supervisor "retry" (inconsistent features) -> planner

LLM nodes use Groq (`openai/gpt-oss-120b`) via `PREPROCESSING_API_KEY` and degrade to deterministic rules.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional, TypedDict, TypeVar

import cv2
import numpy as np
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

try:
    from groq import Groq
except ImportError:  # optional dependency: the pipeline falls back to deterministic rules
    Groq = None

logger = logging.getLogger("preprocessing_agent")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_REVISIONS = 1
DEFAULT_MODEL = "openai/gpt-oss-120b"
MIN_FRAMES = 3                  # fewer frames cannot be a usable sign clip
LOW_VISIBILITY = 0.4            # warn when hands/face are visible in fewer frames than this
TIMEOUT_PER_VIDEO_SEC = 3       # extra subprocess budget per second of video
TIME_LIMIT_MARGIN_SEC = 15      # a script's own --time_limit ends before the hard timeout
LLM_TIMEOUT_SEC, LLM_ATTEMPTS = 20.0, 2
PROBLEM_LOG_CHARS = 400
RECURSION_LIMIT = 10 * (MAX_REVISIONS + 1) + 5
NON_RETRYABLE = ("0 frames", "unreadable", "Missing required files", "No hands were detected", "Quality rejected")

_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
_PROBLEM_GLOB = "s[1-4]*_p.txt"
_WEIGHTS = {
    "yolo": "yolov8n.pt",
    "face_landmarker": "face_landmarker.task",
    "hand_landmarker": "hand_landmarker.task",
    "face_dino": "face_dinov2_checkpoint.pth",
    "hands_dino": "hands_dinov2_checkpoint.pth",
}
_SCRIPT_DIRS = {  # script name -> sub-folder inside the SHuBERT repo
    "clips_bbox": "dataset", "kpe_mediapipe": "dataset", "crop_face": "dataset", "crop_hands": "dataset",
    "body_features": "features", "dinov2_features": "features",
}
_FEATURE_DIMS = {"face": 384, "hand1": 384, "hand2": 384, "body": 14}
_FEATURE_KEYS = {"face": "face_npy", "hand1": "h1_npy", "hand2": "h2_npy", "body": "body_npy"}
# node name -> (plan flag, state keys the stage produces); dict order is the execution order
_STAGES = {
    "stage1_yolo": ("run_yolo", ("cropped_video",)),
    "stage2_mediapipe": ("run_mediapipe", ("pose_json", "stats_json")),
    "stage3_crops": ("run_crops", ("face_mp4", "h1_mp4", "h2_mp4")),
    "stage4_body": ("run_body", ("body_npy",)),
    "stage4_dino": ("run_dino", ("face_npy", "h1_npy", "h2_npy")),
}


def _get_llm_model() -> str:
    return os.getenv("PREPROCESSING_MODEL", "").strip() or DEFAULT_MODEL


def _get_api_key() -> str:
    return os.getenv("PREPROCESSING_API_KEY", "").strip() or os.getenv("GROQ_API_KEY", "").strip()


# ---------------------------------------------------------------------------
# Schemas & state
# ---------------------------------------------------------------------------

class ErrorDiagnosis(BaseModel):
    recoverable: bool = Field(description="True if retrying from a clean state may fix it")
    root_cause: str = Field(description="Short technical root cause")
    user_message: str = Field(description="Clear explanation for the UI user")


class PipelineReport(BaseModel):
    summary_text: str = Field(description="Concise human-readable preprocessing summary for UI")


S = TypeVar("S", bound=BaseModel)


class PipelineState(TypedDict, total=False):
    # Inputs
    video_path: str
    work_dir: str
    weights_dir: str
    python_bin: str
    # Probe & planning
    clip_id: str
    video_info: dict[str, Any]
    plan: dict[str, Any]
    # Intermediate artefacts
    cropped_video: str
    pose_json: str
    stats_json: str
    stats_summary: dict[str, Any]
    face_mp4: str
    h1_mp4: str
    h2_mp4: str
    body_npy: str
    face_npy: str
    h1_npy: str
    h2_npy: str
    # Quality, errors & output
    quality: dict[str, Any]
    report: str
    features: dict[str, Any]
    failed_stage: Optional[str]
    stage_error: Optional[str]
    error: Optional[str]
    revision: int
    log: list[str]


class PreprocessingError(Exception):
    """Raised when preprocessing fails and cannot be recovered."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(f"Stage [{stage}] failed: {message}")
        self.stage, self.message = stage, message


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _append_log(state: PipelineState, message: str) -> list[str]:
    return [*state.get("log", []), message]


def _posix(path: Path | str) -> str:
    return Path(path).resolve().as_posix()


def _dir(path: Path | str) -> str:
    """Directory argument with the trailing slash the stage scripts expect."""
    return f"{path}/"


def _fail(state: PipelineState, stage: str, err: str) -> dict[str, Any]:
    return {"failed_stage": stage, "stage_error": err, "log": _append_log(state, f"{stage} — FAILED: {err}")}


def _ok(state: PipelineState, message: str, **fields: Any) -> dict[str, Any]:
    return {**fields, "failed_stage": None, "stage_error": None, "log": _append_log(state, message)}


def _write_pickle_list(items: list[str], out_path: Path) -> None:
    """Write the gzip-pickled file list that the SHuBERT stage scripts read via --files_list."""
    with gzip.open(out_path, "wb") as fh:
        pickle.dump(items, fh)


def _probe_video(video_path: Path) -> dict[str, Any]:
    """Read lightweight video metadata via OpenCV (frames are counted manually if the container has no count)."""
    info: dict[str, Any] = {"exists": video_path.exists(), "opened": False, "frames": 0, "fps": 0.0,
                            "width": 0, "height": 0, "duration_sec": 0.0, "size_kb": 0.0}
    if not info["exists"]:
        return info
    cap = cv2.VideoCapture(str(video_path))
    try:
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if frames <= 0:  # e.g. browser-recorded .webm reports no frame count
                frames = sum(1 for _ in iter(cap.grab, False))
            info.update(opened=True, frames=max(frames, 0), fps=round(fps, 2),
                        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                        duration_sec=round(frames / fps, 2) if fps > 0 and frames > 0 else 0.0)
    finally:
        cap.release()
    info["size_kb"] = round(video_path.stat().st_size / 1024.0, 1)
    return info


def _artifact_paths(work_path: Path, clip_id: str) -> dict[str, Path]:
    return {
        "cropped_video": work_path / "cropped" / f"{clip_id}.mp4",
        "pose_json":     work_path / "kpe" / f"{clip_id}_pose.json",
        "stats_json":    work_path / "stats" / f"{clip_id}_stats.json",
        "face_mp4":      work_path / "face_crop" / f"{clip_id}_face.mp4",
        "h1_mp4":        work_path / "hand_crop" / f"{clip_id}_hand1.mp4",
        "h2_mp4":        work_path / "hand_crop" / f"{clip_id}_hand2.mp4",
        "body_npy":      work_path / "body_feat" / f"{clip_id}_pose.npy",
        "face_npy":      work_path / "face_feat" / f"{clip_id}_face.npy",
        "h1_npy":        work_path / "hand_feat" / f"{clip_id}_hand1.npy",
        "h2_npy":        work_path / "hand_feat" / f"{clip_id}_hand2.npy",
    }


def _art(state: PipelineState) -> dict[str, Path]:
    return _artifact_paths(Path(state["work_dir"]), state["clip_id"])


def _inspect_cache(work_path: Path, clip_id: str, video: Path) -> dict[str, bool]:
    """Flag artefacts that exist, are non-empty and are not older than the source video."""
    src_mtime = video.stat().st_mtime

    def fresh(path: Path) -> bool:
        try:
            st = path.stat()
        except OSError:
            return False
        return st.st_size > 0 and st.st_mtime >= src_mtime

    return {name: fresh(path) for name, path in _artifact_paths(work_path, clip_id).items()}


def _clear_work_cache(work_path: Path, clip_id: str) -> None:
    """Remove this clip's intermediate artefacts before a clean retry (other clips are left untouched)."""
    for path in _artifact_paths(work_path, clip_id).values():
        path.unlink(missing_ok=True)


def _summarize_stats(stats_json: Path) -> dict[str, Any]:
    """Aggregate MediaPipe per-frame landmark counts into a compact summary ({} if unreadable)."""
    try:
        raw = json.loads(stats_json.read_text(encoding="utf-8"))
        frames = [v for k, v in raw.items() if k != "max" and isinstance(v, dict)]
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("Unreadable landmark stats %s: %s", stats_json, exc)
        return {}
    total = len(frames)
    if not total:
        return {}

    def count(key: str, minimum: int = 1) -> int:
        return sum(1 for v in frames if v.get(key, 0) >= minimum)

    face, hand, pose = count("#face"), count("#hands"), count("#pose")
    return {
        "total_frames": total, "face_frames": face, "hand_frames": hand,
        "two_hand_frames": count("#hands", 2), "pose_frames": pose,
        "face_ratio": round(face / total, 3), "hand_ratio": round(hand / total, 3),
        "pose_ratio": round(pose / total, 3), "max_counts": raw.get("max", {}),
    }


def _stats_problem(stats: dict[str, Any]) -> Optional[str]:
    if not stats.get("total_frames"):
        return "Landmark statistics are missing or unreadable."
    if not stats.get("hand_frames"):
        return "No hands were detected in any frame of the video."
    return None


def _read_problem_logs(work_path: Path) -> dict[str, str]:
    logs: dict[str, str] = {}
    for path in sorted(work_path.glob(_PROBLEM_GLOB)):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if text:
            logs[path.name] = text[-PROBLEM_LOG_CHARS:]
    return logs


def _resolve_stage_scripts(weights_dir: Path) -> dict[str, Path]:
    local = Path(__file__).resolve().parent / "stages"
    if (local / "clips_bbox.py").is_file():
        return {name: local / f"{name}.py" for name in _SCRIPT_DIRS}
    parents = weights_dir.parents
    repo = (parents[1] if len(parents) > 1 else weights_dir) / "repos" / "SHuBERT"
    return {name: repo / sub / f"{name}.py" for name, sub in _SCRIPT_DIRS.items()}


def _timeout(state: PipelineState, base: int) -> int:
    return base + int(TIMEOUT_PER_VIDEO_SEC * state.get("video_info", {}).get("duration_sec", 0.0))


def _ask_llm(role: str, instructions: str, payload: dict[str, Any], schema_cls: type[S],
             max_tokens: int = 350) -> Optional[S]:
    """Query Groq and validate the JSON reply against `schema_cls`; None on any failure (callers use rules)."""
    api_key = _get_api_key()
    if not api_key or Groq is None:
        return None

    model = _get_llm_model()
    system_prompt = (
        f"You are the {role} for a sign-language video preprocessing pipeline.\n{instructions}\n"
        f"Respond strictly with a single valid JSON object matching this JSON schema:\n"
        f"{json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)}"
    )
    kwargs: dict[str, Any] = {
        "model": model, "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ],
    }
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"

    client = Groq(api_key=api_key, timeout=LLM_TIMEOUT_SEC)
    for attempt in range(1, LLM_ATTEMPTS + 1):
        try:
            reply = client.chat.completions.create(**kwargs).choices[0].message.content or ""
            return schema_cls.model_validate_json(reply.strip())
        except Exception as exc:  # network, API and validation errors all degrade to deterministic rules
            logger.warning("LLM [%s] attempt %d/%d failed: %s", role, attempt, LLM_ATTEMPTS, exc)
            if attempt < LLM_ATTEMPTS:
                time.sleep(1.0)
    return None


def _run_subprocess_stage(cmd: list[str], timeout: int, expected_outputs: list[Path]) -> Optional[str]:
    """Run one stage subprocess; return an error message, or None if it succeeded and produced its outputs."""
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"Timed out after {timeout}s."
    except OSError as exc:
        return str(exc)
    if res.returncode != 0:
        return f"Process exited with code {res.returncode}: {(res.stderr or res.stdout or '').strip()[-500:]}"
    missing = [p.name for p in expected_outputs if not p.exists() or p.stat().st_size == 0]
    return f"Missing or empty stage outputs: {missing}" if missing else None


def _execute(state: PipelineState, script: str, prefix: str, inputs: list[str], args: list[str],
             outputs: list[Path], timeout: int, *, batch_size: int = 1, problems: bool = False,
             time_limit: bool = True) -> Optional[str]:
    """Write the file list, build the stage command line, run it and verify its outputs."""
    work = Path(state["work_dir"])
    for out in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)
    lst = work / f"{prefix}.list"
    _write_pickle_list(inputs, lst)

    cmd = [state.get("python_bin") or sys.executable,
           str(_resolve_stage_scripts(Path(state["weights_dir"]))[script]),
           "--index", "0", "--batch_size", str(batch_size)]
    if time_limit:
        cmd += ["--time_limit", str(timeout - TIME_LIMIT_MARGIN_SEC)]
    cmd += ["--files_list", str(lst), *args]
    if problems:
        prob = work / f"{prefix}_p.txt"
        prob.touch(exist_ok=True)
        cmd += ["--problem_file_path", str(prob)]
    return _run_subprocess_stage(cmd, timeout, outputs)


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------

def _build_plan(cache: dict[str, bool]) -> dict[str, bool]:
    """A stage is skipped only if its artefacts and everything it depends on are cached."""
    def have(*names: str) -> bool:
        return all(cache.get(n) for n in names)

    yolo = have("cropped_video")
    mp = yolo and have("pose_json", "stats_json")
    crops = mp and have("face_mp4", "h1_mp4", "h2_mp4")
    body = mp and have("body_npy")
    dino = crops and have("face_npy", "h1_npy", "h2_npy")
    return {"run_yolo": not yolo, "run_mediapipe": not mp, "run_crops": not crops,
            "run_body": not body, "run_dino": not dino}


def planner(state: PipelineState) -> dict[str, Any]:
    """Probe the video, validate required files and decide (deterministically) which stages must run."""
    video, work, weights = Path(state["video_path"]), Path(state["work_dir"]), Path(state["weights_dir"])
    clip_id, revision = video.stem, state.get("revision", 0)
    info = _probe_video(video)
    base = {"clip_id": clip_id, "video_info": info}

    def abort(msg: str) -> dict[str, Any]:
        return {**base, "plan": {"abort_early": True, "reason": msg}, **_fail(state, "planner", msg)}

    if not (info["opened"] and info["frames"] > 0):
        return abort("Input video is missing, unreadable, or contains 0 frames.")
    required = [*_resolve_stage_scripts(weights).values(), *(weights / name for name in _WEIGHTS.values())]
    if missing := [str(p) for p in required if not p.is_file()]:
        return abort(f"Missing required files: {missing}")

    for stale in work.glob(_PROBLEM_GLOB):  # never show a previous run's errors to the diagnoser
        stale.write_text("")

    plan = _build_plan(_inspect_cache(work, clip_id, video) if revision == 0 else {})
    skipped = [flag[4:] for flag, run in plan.items() if not run]
    reason = f"Reusing cached stages: {', '.join(skipped)}" if skipped else "Running all stages"
    logger.info("Planner [%s]: %s", clip_id, reason)

    out = {**base, **_ok(state, f"Planner — {reason}"), "plan": {"abort_early": False, **plan, "reason": reason}}
    paths = _artifact_paths(work, clip_id)
    for flag, keys in _STAGES.values():  # point the state at cached artefacts of skipped stages
        if not plan[flag]:
            out.update({key: _posix(paths[key]) for key in keys})
    if not plan["run_mediapipe"]:
        out["stats_summary"] = _summarize_stats(paths["stats_json"])
    return out


def stage1_yolo(state: PipelineState) -> dict[str, Any]:
    """Stage 1 — YOLOv8n signer detection & video cropping."""
    art, weights = _art(state), Path(state["weights_dir"])
    logger.info("[1/5] YOLOv8 signer detection ...")
    err = _execute(
        state, "clips_bbox", "s1", [_posix(state["video_path"])],
        ["--output_clips_directory", _dir(art["cropped_video"].parent),
         "--yolo_model_path", str(weights / _WEIGHTS["yolo"])],
        [art["cropped_video"]], _timeout(state, 120), problems=True, time_limit=False)
    if err:
        return _fail(state, "stage1_yolo", err)
    return _ok(state, "Stage 1 — YOLO crop done", cropped_video=_posix(art["cropped_video"]))


def stage2_mediapipe(state: PipelineState) -> dict[str, Any]:
    """Stage 2 — MediaPipe landmarks + per-frame detection stats (stops early if no hands are found)."""
    art, weights = _art(state), Path(state["weights_dir"])
    logger.info("[2/5] MediaPipe landmark extraction ...")
    err = _execute(
        state, "kpe_mediapipe", "s2", [state["cropped_video"]],
        ["--pose_path", _dir(art["pose_json"].parent), "--stats_path", _dir(art["stats_json"].parent),
         "--face_model_path", str(weights / _WEIGHTS["face_landmarker"]),
         "--hand_model_path", str(weights / _WEIGHTS["hand_landmarker"])],
        [art["pose_json"], art["stats_json"]], _timeout(state, 180), problems=True)
    if err:
        return _fail(state, "stage2_mediapipe", err)

    stats = _summarize_stats(art["stats_json"])
    fields = {"pose_json": _posix(art["pose_json"]), "stats_json": _posix(art["stats_json"]), "stats_summary": stats}
    if problem := _stats_problem(stats):  # abort before the expensive crop / DINOv2 stages
        return {**_fail(state, "stage2_mediapipe", problem), **fields}
    return _ok(state, f"Stage 2 — MediaPipe done (hands={stats['hand_ratio']:.0%}, face={stats['face_ratio']:.0%})",
               **fields)


def stage3_crops(state: PipelineState) -> dict[str, Any]:
    """Stage 3 — Face & hand patch cropping."""
    art = _art(state)
    jobs = (("crop_face", "s3f", "--face_path", [art["face_mp4"]]),
            ("crop_hands", "s3h", "--hand_path", [art["h1_mp4"], art["h2_mp4"]]))
    logger.info("[3/5] Cropping face & hand patches ...")
    for script, prefix, flag, outputs in jobs:
        err = _execute(state, script, prefix, [state["cropped_video"]],
                       ["--pose_path", _dir(art["pose_json"].parent), flag, _dir(outputs[0].parent)],
                       outputs, _timeout(state, 120), problems=True)
        if err:
            return _fail(state, f"stage3_{script}", err)
    return _ok(state, "Stage 3 — patch crops done", face_mp4=_posix(art["face_mp4"]),
               h1_mp4=_posix(art["h1_mp4"]), h2_mp4=_posix(art["h2_mp4"]))


def stage4_body(state: PipelineState) -> dict[str, Any]:
    """Stage 4a — Body posture normalisation -> 14-d .npy."""
    art = _art(state)
    logger.info("[4a/5] Body posture normalisation ...")
    err = _execute(state, "body_features", "s4b", [state["pose_json"]],
                   ["--pose_features_path", _dir(art["body_npy"].parent)],
                   [art["body_npy"]], _timeout(state, 120))
    if err:
        return _fail(state, "stage4_body", err)
    return _ok(state, "Stage 4a — body posture done", body_npy=_posix(art["body_npy"]))


def stage4_dino(state: PipelineState) -> dict[str, Any]:
    """Stage 4b/c — DINOv2 visual feature extraction (face + both hands)."""
    art, weights = _art(state), Path(state["weights_dir"])
    jobs = (("face", "s4f", 1, 180, _WEIGHTS["face_dino"], [state["face_mp4"]], [art["face_npy"]]),
            ("hands", "s4h", 2, 240, _WEIGHTS["hands_dino"], [state["h1_mp4"], state["h2_mp4"]],
             [art["h1_npy"], art["h2_npy"]]))
    logger.info("[4b/c/5] DINOv2 visual features ...")
    for kind, prefix, batch, base_timeout, ckpt, inputs, outputs in jobs:
        err = _execute(state, "dinov2_features", prefix, inputs,
                       ["--output_folder", str(outputs[0].parent), "--dino_path", str(weights / ckpt)],
                       outputs, _timeout(state, base_timeout), batch_size=batch)
        if err:
            return _fail(state, f"stage4_dino_{kind}", err)
    return _ok(state, "Stage 4b/c — DINOv2 features done", face_npy=_posix(art["face_npy"]),
               h1_npy=_posix(art["h1_npy"]), h2_npy=_posix(art["h2_npy"]))


def supervisor(state: PipelineState) -> dict[str, Any]:
    """Deterministic quality gate: landmark stats, feature shapes / dims, frame counts and visibility."""
    revision, stats = state.get("revision", 0), state.get("stats_summary") or {}
    if problem := _stats_problem(stats):
        return _fail(state, "supervisor", problem)
    try:
        feats = {name: np.load(state[key]) for name, key in _FEATURE_KEYS.items()}
    except (KeyError, OSError, ValueError) as exc:
        return _fail(state, "supervisor", f"Missing or unreadable feature arrays: {exc!r}")

    frames = int(feats["body"].shape[0])
    shapes = {name: list(arr.shape) for name, arr in feats.items()}
    consistent = (all(a.ndim == 2 and a.shape[1] == _FEATURE_DIMS[n] for n, a in feats.items())
                  and len({a.shape[0] for a in feats.values()}) == 1)
    hand, face = stats["hand_ratio"], stats["face_ratio"]
    warnings = [f"Low {name} visibility ({ratio:.0%} of frames)."
                for name, ratio in (("hand", hand), ("face", face)) if ratio < LOW_VISIBILITY]

    if not consistent:
        action = "retry" if revision < MAX_REVISIONS else "reject"
        diagnosis = f"Inconsistent feature shapes: {shapes}"
    elif frames < MIN_FRAMES:
        action, diagnosis = "reject", f"Only {frames} frames extracted (minimum {MIN_FRAMES})."
    else:
        action, diagnosis = "approve", "Deterministic quality validation passed."
    score = max(1, min(10, round((hand * 0.6 + face * 0.4) * 10))) if action == "approve" else 1
    quality = {"action": action, "quality_score": score, "warnings": warnings, "diagnosis": diagnosis}

    if action == "retry":
        _clear_work_cache(Path(state["work_dir"]), state["clip_id"])
        return {"revision": revision + 1, "quality": quality,
                "log": _append_log(state, f"Supervisor — retry #{revision + 1}: {diagnosis}")}
    if action == "reject":
        return {**_fail(state, "supervisor", f"Quality rejected ({score}/10): {diagnosis}"), "quality": quality}
    return _ok(state, f"Supervisor — approved ({score}/10, T={frames})",
               features={**feats, "frames": frames}, quality=quality)


def diagnoser(state: PipelineState) -> dict[str, Any]:
    """Explain a failure (LLM when available) and decide, with deterministic guards, whether to retry."""
    failed_stage = state.get("failed_stage") or "unknown"
    stage_error = state.get("stage_error") or "Unknown preprocessing failure."
    revision, work = state.get("revision", 0), Path(state["work_dir"])

    diag = _ask_llm(
        role="Preprocessing Failure Diagnoser",
        instructions=("Analyze the failed stage, error message and problem logs. Set recoverable=True only if "
                      "the error looks transient (not a missing video, missing weights or zero hands detected). "
                      "Write a clear, helpful user_message."),
        payload={"failed_stage": failed_stage, "stage_error": stage_error, "problem_logs": _read_problem_logs(work),
                 "video_info": state.get("video_info", {}), "stats_summary": state.get("stats_summary", {}),
                 "revision": revision, "max_revisions": MAX_REVISIONS},
        schema_cls=ErrorDiagnosis,
    )
    can_retry = (revision < MAX_REVISIONS and not any(k in stage_error for k in NON_RETRYABLE)
                 and (diag is None or diag.recoverable))
    user_msg = f"{diag.user_message} ({diag.root_cause})" if diag else stage_error

    if can_retry:
        logger.warning("Diagnoser — scheduling recovery retry (%d/%d): %s", revision + 1, MAX_REVISIONS, user_msg)
        _clear_work_cache(work, state["clip_id"])
        return {"revision": revision + 1, "failed_stage": None, "stage_error": None, "error": None,
                "log": _append_log(state, f"Diagnoser — recovery retry #{revision + 1}: {user_msg}")}
    return {"error": user_msg, "log": _append_log(state, f"Diagnoser — aborted [{failed_stage}]: {user_msg}")}


def reporter(state: PipelineState) -> dict[str, Any]:
    """Produce the short UI summary; the quality score always comes from the supervisor."""
    quality, stats = state.get("quality") or {}, state.get("stats_summary") or {}
    frames, score, warnings = (state.get("features") or {}).get("frames", 0), quality.get("quality_score", 1), quality.get("warnings", [])

    rep = _ask_llm(
        role="UI Report Writer",
        instructions=("Write a concise 1-2 sentence English report summarizing video preprocessing quality for "
                      "the SignBridge UI (frames extracted, hand/face visibility, and any warnings). "
                      "Be factual using only the provided numbers."),
        payload={"frames": frames, "quality_score": score, "stats_summary": stats, "warnings": warnings,
                 "diagnosis": quality.get("diagnosis", "")},
        schema_cls=PipelineReport, max_tokens=220,
    )
    if rep:
        summary = rep.summary_text.strip()
    else:
        summary = (f"Preprocessed {frames} frames (Quality {score}/10 | Hands: {stats.get('hand_ratio', 0):.0%}, "
                   f"Face: {stats.get('face_ratio', 0):.0%}).")
        if warnings:
            summary += " Warnings: " + "; ".join(warnings)
    return {"report": summary, "log": _append_log(state, f"Reporter — {summary}")}


# ---------------------------------------------------------------------------
# Graph routing & construction
# ---------------------------------------------------------------------------

def _next_planned_node(state: PipelineState, after: str) -> str:
    """Next enabled stage after `after` ("planner" = start of the sequence), else the supervisor."""
    plan, names = state.get("plan") or {}, list(_STAGES)
    start = names.index(after) + 1 if after in _STAGES else 0
    return next((n for n in names[start:] if plan.get(_STAGES[n][0], True)), "supervisor")


def _make_stage_router(current: str) -> Callable[[PipelineState], str]:
    def _router(state: PipelineState) -> str:
        return "diagnoser" if state.get("stage_error") else _next_planned_node(state, current)
    return _router


def _route_after_supervisor(state: PipelineState) -> str:
    if state.get("stage_error"):
        return "diagnoser"
    return "planner" if (state.get("quality") or {}).get("action") == "retry" else "reporter"


def _route_after_diagnoser(state: PipelineState) -> str:
    return END if state.get("error") else "planner"


def _targets(*names: str) -> dict[str, str]:
    return {name: name for name in names}


@lru_cache(maxsize=1)
def _get_graph() -> Any:
    g = StateGraph(PipelineState)
    nodes = {"planner": planner, "stage1_yolo": stage1_yolo, "stage2_mediapipe": stage2_mediapipe,
             "stage3_crops": stage3_crops, "stage4_body": stage4_body, "stage4_dino": stage4_dino,
             "supervisor": supervisor, "diagnoser": diagnoser, "reporter": reporter}
    for name, fn in nodes.items():
        g.add_node(name, fn)

    stage_targets = _targets(*_STAGES, "supervisor", "diagnoser")
    g.add_edge(START, "planner")
    for node in ("planner", *_STAGES):
        g.add_conditional_edges(node, _make_stage_router(node), stage_targets)
    g.add_conditional_edges("supervisor", _route_after_supervisor, _targets("planner", "diagnoser", "reporter"))
    g.add_conditional_edges("diagnoser", _route_after_diagnoser, _targets("planner", END))
    g.add_edge("reporter", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Public API — drop-in compatible with src.pipeline.extract_features_from_video
# ---------------------------------------------------------------------------

def extract_features_from_video(
    video_path: Path | str,
    work_dir: Path | str,
    weights_dir: Path | str,
    python_bin: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute the LangGraph preprocessing pipeline.

    Returns
    -------
    dict with keys:
        "face"          : np.ndarray (T, 384)
        "hand1"         : np.ndarray (T, 384)
        "hand2"         : np.ndarray (T, 384)
        "body"          : np.ndarray (T, 14)
        "frames"        : int T
        "elapsed_sec"   : float
        "log"           : list[str]
        "quality_score" : int (1-10)
        "warnings"      : list[str]
        "report"        : str
        "stats_summary" : dict
        "llm_model"     : str

    Raises PreprocessingError if the pipeline fails and cannot recover.
    `work_dir` must not be shared by concurrent calls (stage list files use fixed names).
    """
    t_start = time.perf_counter()
    load_dotenv(dotenv_path=_ENV_FILE)

    initial_state: PipelineState = {
        "video_path": str(Path(video_path).resolve()),
        "work_dir": str(Path(work_dir).resolve()),
        "weights_dir": str(Path(weights_dir).resolve()),
        "python_bin": python_bin or sys.executable,
        "revision": 0, "log": [], "failed_stage": None, "stage_error": None, "error": None,
    }
    result = _get_graph().invoke(initial_state, config={"recursion_limit": RECURSION_LIMIT})
    if result.get("error"):
        raise PreprocessingError(result.get("failed_stage") or "pipeline", result["error"])

    quality = result.get("quality") or {}
    return {
        **result["features"],
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "log": result.get("log", []),
        "quality_score": quality.get("quality_score", 1),
        "warnings": quality.get("warnings", []),
        "report": result.get("report", ""),
        "stats_summary": result.get("stats_summary", {}),
        "llm_model": _get_llm_model() if _get_api_key() and Groq else "deterministic-fallback",
    }
