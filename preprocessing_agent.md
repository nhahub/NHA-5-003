# `preprocessing_agent.py` — How it works and what was fixed

LangGraph agent that turns one sign-language video into four feature arrays for SignBridge:

| Array | Shape | Source |
|-------|-------|--------|
| `face` | `(T, 384)` | DINOv2 on face crops |
| `hand1`, `hand2` | `(T, 384)` | DINOv2 on hand crops |
| `body` | `(T, 14)` | Normalised body posture from MediaPipe |

The public function `extract_features_from_video(video_path, work_dir, weights_dir, python_bin=None)` and its return keys are **unchanged**. Every file path, folder name, script name, weight filename and CLI flag is **unchanged** too.

---

## Architecture

`preprocessing_agent.py` is structured as a **four-layer LangGraph state machine** that separates orchestration, quality/error decisions, subprocess execution, and optional LLM commentary:

```mermaid
flowchart TB
    subgraph Callers["1. Integration Layer"]
        APP["app.py / Notebook / Caller"] --> API["extract_features_from_video()"]
    end

    subgraph Graph["2. LangGraph Orchestrator (_get_graph, PipelineState)"]
        direction TB
        PL["planner (Deterministic)\nVideo probe + file/cache check"]
        ST["Stage Nodes (stage1..stage4)\n_make_stage_router + _next_planned_node"]
        SUP["supervisor (Deterministic Gate)\nShapes, frames, visibility, score"]
        DIAG["diagnoser (LLM + Guards)\nRoot-cause analysis + retry gate"]
        REP["reporter (LLM + Fallback)\nUI-ready text summary"]

        PL --> ST --> SUP
        ST -->|stage_error| DIAG
        SUP -->|reject| DIAG
        SUP -->|retry| PL
        DIAG -->|recoverable| PL
        SUP -->|approve| REP
    end

    subgraph Exec["3. Subprocess & Storage Layer (_execute / _run_subprocess_stage)"]
        S1["src/stages/clips_bbox.py (YOLOv8n)"]
        S2["src/stages/kpe_mediapipe.py (MediaPipe)"]
        S3["src/stages/crop_face.py + crop_hands.py"]
        S4B["src/stages/body_features.py"]
        S4D["src/stages/dinov2_features.py (DINOv2)"]
        DISK[("work_dir/\n.list, _p.txt, .mp4, .json, .npy")]
        S1 & S2 & S3 & S4B & S4D <--> DISK
    end

    subgraph LLM["4. Optional LLM Layer (_ask_llm)"]
        GROQ["Groq API (openai/gpt-oss-120b)\nPREPROCESSING_API_KEY + Pydantic"]
    end

    API --> PL
    ST <--> Exec
    DIAG -. "ErrorDiagnosis" .-> GROQ
    REP -. "PipelineReport" .-> GROQ
    REP --> OUT["Return features + report + log"] --> MODEL["src/model.py (predict_sign_features)"]
```

### Key Architectural Principles

1. **Deterministic Core, Advisory LLM:** Planning (`planner`) and quality validation (`supervisor`) run purely on deterministic rules (OpenCV metadata, `mtime` cache checks, NumPy shape/dim assertions, landmark ratios). Groq (`openai/gpt-oss-120b` via `_ask_llm`) is invoked **only** in `diagnoser` and `reporter`, so network/API issues never alter the pipeline plan, quality score, or feature tensors.
2. **Stage Dependency DAG (`_build_plan`):** Stages are linear in execution order (`_STAGES`), while their cache dependencies form a DAG rooted at the source video:
   ```mermaid
   flowchart LR
       V["Source Video"] --> S1["stage1_yolo\ncropped/{clip}.mp4"]
       S1 --> S2["stage2_mediapipe\n{clip}_pose.json + _stats.json"]
       S2 --> S3["stage3_crops\nface + hand1 + hand2 .mp4"]
       S2 --> S4B["stage4_body\n{clip}_pose.npy (T×14)"]
       S3 --> S4D["stage4_dino\nface + hand1 + hand2 .npy (T×384)"]
   ```
3. **Shared Typed State (`PipelineState`):** All nodes communicate solely through partial updates to `PipelineState`:
   - **Inputs:** `video_path`, `work_dir`, `weights_dir`, `python_bin`
   - **Probe & Planning:** `clip_id`, `video_info`, `plan`
   - **Intermediate Artefacts:** `cropped_video`, `pose_json`, `stats_json`, `stats_summary`, `face_mp4`, `h1_mp4`, `h2_mp4`, `body_npy`, `face_npy`, `h1_npy`, `h2_npy`
   - **Control & Output:** `quality`, `report`, `features`, `failed_stage`, `stage_error`, `error`, `revision`, `log`
4. **Process Isolation via Subprocesses:** Heavy CV models (YOLOv8n, MediaPipe Landmarkers, DINOv2 ViT-S/14) execute inside dedicated subprocesses via `_execute()`, isolating memory/GPU cleanup per stage and enforcing duration-scaled hard timeouts (`_timeout`).

---

## 1. Pipeline flow

```
START → planner → stage1_yolo → stage2_mediapipe → stage3_crops → stage4_body → stage4_dino → supervisor → reporter → END
           ▲            (any stage error / rejected quality)                                        │
           │                              ▼                                                          │ retry
           └──────── recoverable ──── diagnoser ──── not recoverable → END ◄────────────────────────┘
```

| Node | Type | Responsibility |
|------|------|----------------|
| `planner` | Deterministic | Probes the video, validates required scripts/weights, checks the cache, decides which stages run |
| `stage1_yolo` | Subprocess | Detects the signer and crops the video (`clips_bbox.py`) |
| `stage2_mediapipe` | Subprocess | Face/hand/pose landmarks and per-frame stats (`kpe_mediapipe.py`) |
| `stage3_crops` | Subprocess | Face and hand patch videos (`crop_face.py`, `crop_hands.py`) |
| `stage4_body` | Subprocess | 14-d body posture features (`body_features.py`) |
| `stage4_dino` | Subprocess | DINOv2 features for face and hands (`dinov2_features.py`) |
| `supervisor` | Deterministic | Quality gate: shapes, dimensions, frame counts, visibility, score |
| `diagnoser` | LLM + rules | Explains a failure; the retry decision is guarded by rules |
| `reporter` | LLM + fallback | Writes the short UI summary; never changes the score |

The graph is bounded: at most `MAX_REVISIONS` (1) retry, and `recursion_limit` is set explicitly from that value so raising it cannot trigger a `GraphRecursionError`.

## 2. Node details

**planner** — Fails early with a clear message if the video is missing, unreadable or has no frames, or if any stage script or weight file is missing. It then clears stale problem logs and builds the plan from the cache. A stage is skipped only if its own outputs *and all of its upstream outputs* are cached and fresh. On a retry (`revision > 0`) the cache is ignored and everything reruns.

**Stages** — Each stage calls one shared helper, `_execute`, which writes the gzip-pickled file list, builds the command line, runs the subprocess and verifies that the expected outputs exist and are non-empty. Stage 2 stops early when no hands were detected, so the expensive crop and DINOv2 stages are not wasted.

**supervisor** — Deterministic rules, no LLM:

- Landmark stats must be readable and contain hands.
- All four arrays must be 2-D with dimensions 384 / 384 / 384 / 14 and the same number of frames.
- Inconsistent arrays → one retry, then reject.
- Fewer than `MIN_FRAMES` (3) frames → reject.
- Otherwise approve with `score = round((hand_ratio × 0.6 + face_ratio × 0.4) × 10)`, clamped to 1–10, plus warnings when hand/face visibility is below 40%.

**diagnoser** — Retries only if `revision < MAX_REVISIONS`, the error is not in `NON_RETRYABLE` (missing video/files, zero frames, no hands, rejected quality), and the LLM (if available) agrees it is recoverable. A retry deletes only this clip's artifacts.

**reporter** — Uses the LLM for a one- or two-sentence summary, or an f-string if the LLM is unavailable. The quality score comes from the supervisor only.

## 3. LLM usage

`_ask_llm` calls Groq (`openai/gpt-oss-120b` by default, override with `PREPROCESSING_MODEL`; key from `PREPROCESSING_API_KEY` or `GROQ_API_KEY`). The reply is validated against a Pydantic schema. If the package, key, network or validation fails, it returns `None` and the caller uses deterministic rules, so the pipeline never depends on the LLM. Only metadata (error text, short problem-log tails, video info, stats) is sent — never the video.

## 4. Configuration constants

| Constant | Value | Meaning |
|----------|-------|---------|
| `MAX_REVISIONS` | 1 | Retries allowed |
| `MIN_FRAMES` | 3 | Minimum usable frames |
| `LOW_VISIBILITY` | 0.4 | Warn below this hand/face ratio |
| `TIMEOUT_PER_VIDEO_SEC` | 3 | Extra subprocess time per second of video |
| `TIME_LIMIT_MARGIN_SEC` | 15 | Script `--time_limit` = timeout − margin |
| `LLM_TIMEOUT_SEC` / `LLM_ATTEMPTS` | 20 / 2 | LLM call limits |
| `NON_RETRYABLE` | tuple | Error markers that are never retried |

## 4a. Working-directory layout (unchanged)

```
work_dir/
  cropped/{clip}.mp4          kpe/{clip}_pose.json      stats/{clip}_stats.json
  face_crop/{clip}_face.mp4   hand_crop/{clip}_hand1|2.mp4
  body_feat/{clip}_pose.npy   face_feat/{clip}_face.npy hand_feat/{clip}_hand1|2.npy
  s1.list s2.list s3f.list s3h.list s4b.list s4f.list s4h.list
  s1_p.txt s2_p.txt s3f_p.txt s3h_p.txt
```

## 5. What was fixed

| # | Problem in the original | Fix |
|---|------------------------|-----|
| 1 | Cache keyed only by filename; a different video with the same name reused old artifacts | Cached files count only if non-empty **and not older than the source video** |
| 2 | Unreadable stats silently became `hand_ratio = 1.0` and a high score | Stats failures are logged and treated as a retryable error; no more "perfect" defaults |
| 3 | `_clear_work_cache` wiped whole folders and every `*.txt` | Deletes only the current clip's own artifacts |
| 4 | Old `*_p.txt` logs leaked into the diagnoser | Problem logs are reset by the planner on every pass and read with a narrow pattern |
| 5 | `weights_dir.parents[1]` could raise `IndexError`; missing scripts/weights failed mid-pipeline | Safe parent lookup; all scripts and weights validated up front |
| 6 | Valid `.webm` videos could be rejected as "0 frames" | Frames are counted manually when the container reports none |
| 7 | Shapes/frame counts were only checked by an LLM; the fallback never rejected | Deterministic supervisor with the same rules in every mode |
| 8 | `--time_limit` equalled the hard timeout; timeouts ignored video length | Timeouts scale with duration; script limit ends 15 s earlier |
| 9 | Default `recursion_limit` (25) was a hidden ceiling | Set explicitly from `MAX_REVISIONS` |
| 10 | Planner LLM could only add work, ignored `abort_early`, and added latency | Planner is a deterministic function |
| 11 | Non-retryable guard existed only in the fallback | Guard always applies, with or without the LLM |
| 12 | A second LLM could overwrite the supervisor's score | Reporter only writes text |
| 13 | Silent `ImportError`, bare `except: pass`, `extra="forbid"` schemas | Errors are logged; schemas ignore unknown keys |
| 14 | `dotenv` loaded on import | Loaded inside `extract_features_from_video` (same `.env` path) |
| 15 | Duplicate boilerplate in every stage; ~20 `str(x.resolve().as_posix())` calls | Shared helpers: `_execute`, `_art`, `_posix`, `_dir`, `_fail`, `_ok` |
| 16 | Inconsistent names/defaults (`stage4a_body` vs `stage4_body`, score 8 vs 10); magic numbers; unused parameter and fields | Consistent names, one set of named constants, dead code removed |
| 17 | Loose typing (`-> dict`, untyped `_ask_llm` result) | `TypeVar`-based generic return, typed nodes and routers |
| 18 | Misleading docs ("Tool-Calling planner", "5-stage") | Docstring matches the real behavior (the first path line is kept as-is) |

The file went from 889 to 703 lines while adding the checks above.

## 6. Verification and limitations

**Checked:** the file compiles, and a smoke test of the helpers, planner, supervisor, diagnoser, reporter and subprocess runner passed with the LangGraph/Pydantic imports stubbed. These covered the early aborts, cache freshness, the retry/reject branches, and the no-API-key fallback. The real stage scripts, model weights and LangGraph graph execution were **not** run, because they are unavailable in this environment — run one real video before deploying.

**Known limitations (kept because paths must not change):**

- `work_dir` must not be shared by concurrent calls, since the stage list files (`s1.list`, …) have fixed names. Use one `work_dir` per request.
- Cache freshness relies on file modification time; a video replaced by a copy that preserves an old mtime would still reuse the cache.
- The supervisor assumes all four arrays have the same `T` and dimensions 384/384/384/14, as stated in the original docstring. If a stage legitimately outputs different lengths, adjust `_FEATURE_DIMS` or the consistency rule.
