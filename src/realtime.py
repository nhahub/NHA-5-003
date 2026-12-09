"""
src/realtime.py
---------------
Real-Time In-Memory Sign Language Recognition Engine.

Processes each webcam frame fully in GPU memory — no disk writes, no subprocesses.

Pipeline per frame (~50 ms total on RTX 3060):
  1. MediaPipe Holistic   — landmark extraction                 (~20 ms)
  2. In-memory crop       — face, left hand, right hand patches  (~2 ms)
  3. DINOv2 ViT-S/14      — visual feature vectors (batched GPU) (~12 ms)
  4. SHuBERT + MLP Head   — sliding-window sign classification   (~15 ms)

Output: annotated frame + live prediction dict, at ~15–20 FPS.
"""

from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import mediapipe as mp

from .model import load_agent_models, predict_sign_features


# ---------------------------------------------------------------------------
# DINOv2 loader
# ---------------------------------------------------------------------------

def load_dino_finetuned(checkpoint_path: Path | str, device: str = "cuda") -> nn.Module:
    """
    Loads a fine-tuned DINOv2-ViT-S/14 (with registers) checkpoint.
    Strips the DINO projection head; keeps only the backbone weights.
    """
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False)

    ckpt = torch.load(str(checkpoint_path), map_location=device)
    backbone_state = {
        k.replace("backbone.", ""): v
        for k, v in ckpt["teacher"].items()
        if "dino_head" not in k
    }
    # Reinitialise positional embedding to match checkpoint shape
    model.pos_embed = nn.Parameter(torch.zeros(1, 257, 384))
    model.load_state_dict(backbone_state, strict=True)
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class RealtimeSignEngine:
    """
    Live streaming sign-recognition engine.

    Agentic behaviour
    -----------------
    The engine acts autonomously on every incoming frame:
      • PERCEPTION  — MediaPipe detects whether hands are raised into signing space.
      • DECISION    — A hysteresis counter decides when signing has started / ended,
                      filtering out noise (e.g. brief hand drops mid-sign).
      • INFERENCE   — While signing: DINOv2 extracts features; SHuBERT classifies the
                      sliding temporal window and updates `live_prediction` every 2 frames.
      • COMMITMENT  — When hands drop for >3 consecutive frames the current prediction is
                      locked, appended to `current_sequence` (max 5 words, then auto-reset),
                      and `on_sign_committed` callback is fired.
    No manual button press required at any stage.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        weights_dir: Path | str,
        device: Optional[str] = None,
        window_size: int = 24,          # Sliding temporal window (~0.8 s at 30 FPS)
        min_frames: int = 10,           # Minimum frames before the first prediction
        signing_y_threshold: float = 0.78,  # Normalised Y below which hand is "raised"
        max_sequence_len: Optional[int] = 5,  # Sequence resets after N signs; None/<=0 = unlimited
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.window_size = window_size
        self.min_frames = min_frames
        self.signing_y_threshold = signing_y_threshold
        self.max_sequence_len = max_sequence_len

        # ImageNet normalisation for DINOv2 inputs
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        print(f"Loading DINOv2 vision encoders on {self.device.upper()}...")
        self.dino_face  = load_dino_finetuned(self.weights_dir / "face_dinov2_checkpoint.pth",  device=self.device)
        self.dino_hands = load_dino_finetuned(self.weights_dir / "hands_dinov2_checkpoint.pth", device=self.device)

        print(f"Loading SHuBERT classifier on {self.device.upper()}...")
        self.shubert_model, self.idx_to_gloss = load_agent_models(self.weights_dir, device=self.device)

        # MediaPipe Holistic — model_complexity=0 is the fastest (mobile) variant
        self.mp_holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Sliding window: each entry is (face_vec, hand1_vec, hand2_vec, body_vec)
        self.feature_window: Deque[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = \
            collections.deque(maxlen=window_size)

        # --- Agent state ---
        self.live_prediction: Optional[Dict[str, Any]] = None       # Updated every 2 frames while signing
        self.last_committed_prediction: Optional[Dict[str, Any]] = None  # Locked when hands drop

        self.was_hand_up: bool = False      # True if hands were raised in the previous commit cycle
        self.hand_up_counter: int = 0       # Consecutive frames with hands raised
        self.hand_down_counter: int = 0     # Consecutive frames with hands lowered
        self.frame_counter: int = 0         # Total frames processed (used for inference throttling)
        self.last_infer_latency: float = 0.0  # ms of last SHuBERT forward pass

        # Bounded gloss sequence (auto-resets when max_sequence_len is exceeded)
        self.current_sequence: List[str] = []

        # Optional callback: fired when a sign is committed after hands drop.
        # Signature: on_sign_committed(word: str, pred_dict: dict, sequence: list)
        self.on_sign_committed: Optional[Callable[..., None]] = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _crop_patch(self, image_rgb: np.ndarray, landmarks, scale: float = 1.2) -> np.ndarray:
        """
        Crops a padded square around the given MediaPipe landmark group and
        resizes it to 224×224. Returns a black patch if landmarks are absent.
        """
        h, w = image_rgb.shape[:2]
        if not landmarks:
            return np.zeros((224, 224, 3), dtype=np.uint8)

        pts = (
            [(int(p.x * w), int(p.y * h)) for p in landmarks.landmark]
            if hasattr(landmarks, "landmark")
            else [(int(p[0] * w), int(p[1] * h)) for p in landmarks]
        )
        if not pts:
            return np.zeros((224, 224, 3), dtype=np.uint8)

        pts_arr = np.array(pts)
        cx, cy = np.mean(pts_arr, axis=0, dtype=int)
        _, _, bw, bh = cv2.boundingRect(pts_arr)
        half = max(int(max(bw, bh) * scale) // 2, 20)

        x1, y1 = max(0, cx - half), max(0, cy - half)
        x2, y2 = min(w, cx + half), min(h, cy + half)

        if x2 <= x1 or y2 <= y1:
            return np.zeros((224, 224, 3), dtype=np.uint8)

        return cv2.resize(image_rgb[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_LINEAR)

    def _normalize_body_pose(self, pose_landmarks) -> np.ndarray:
        """
        Normalises 7 key pose landmarks (nose, shoulders, elbows, wrists)
        relative to the shoulder midpoint and head-unit scale.
        Returns a 14-d float32 vector (x, y per landmark).
        """
        if not pose_landmarks or not hasattr(pose_landmarks, "landmark"):
            return np.zeros(14, dtype=np.float32)

        lms = pose_landmarks.landmark
        if len(lms) <= 16:
            return np.zeros(14, dtype=np.float32)

        ls = np.array([lms[11].x, lms[11].y])  # left shoulder
        rs = np.array([lms[12].x, lms[12].y])  # right shoulder
        head_unit = max(np.linalg.norm(rs - ls) / 2.0, 1e-5)

        nose = np.array([lms[0].x, lms[0].y])
        eye  = np.array([lms[2].x, lms[2].y]) if len(lms) > 2 else nose

        space_w    = 6.0 * head_unit
        space_h    = 7.0 * head_unit
        space_top  = eye[1]  - 0.5 * head_unit
        space_left = nose[0] - space_w / 2.0

        vec = []
        for idx in [0, 11, 12, 13, 14, 15, 16]:
            px = (lms[idx].x - space_left) / space_w - 0.5
            py = (lms[idx].y - space_top)  / space_h - 0.5
            vec.extend([px, py])

        return np.array(vec, dtype=np.float32)

    # ------------------------------------------------------------------
    # Core agentic loop — called once per webcam frame
    # ------------------------------------------------------------------

    def process_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """
        Main per-frame entry point.  Runs the full perception → decision →
        inference → commitment pipeline and returns:
          • annotated_frame  — BGR image with HUD overlaid
          • current_pred     — latest prediction dict (live or last committed), or None
        """
        h, w = frame_bgr.shape[:2]
        self.frame_counter += 1
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # ── PERCEPTION: landmark extraction ───────────────────────────
        results = self.mp_holistic.process(frame_rgb)

        # ── DECISION: is a hand raised into signing space? ────────────
        is_hand_up = False
        highest_y  = 1.0  # smallest normalised Y seen (Y grows downward in image coords)

        for hand_lms in filter(None, [results.left_hand_landmarks, results.right_hand_landmarks]):
            for pt in hand_lms.landmark:
                highest_y = min(highest_y, pt.y)
                if pt.y < self.signing_y_threshold:
                    is_hand_up = True

        # Fallback: use pose wrist landmarks when hand detector loses track
        if not is_hand_up and results.pose_landmarks and len(results.pose_landmarks.landmark) > 16:
            w1_y = results.pose_landmarks.landmark[15].y
            w2_y = results.pose_landmarks.landmark[16].y
            if min(w1_y, w2_y) < self.signing_y_threshold:
                is_hand_up = True

        # Hysteresis: require consistent frames before changing state
        if is_hand_up:
            self.hand_up_counter   += 1
            self.hand_down_counter  = 0
        else:
            self.hand_down_counter += 1
            if self.hand_down_counter > 3:
                self.hand_up_counter = 0

        active_signing = self.hand_up_counter >= 2

        # ── INFERENCE: feature extraction + SHuBERT (while signing) ──
        if active_signing:
            # Crop face and both hands in-memory (no disk I/O)
            face_crop  = self._crop_patch(frame_rgb, results.face_landmarks,       scale=1.3)
            hand1_crop = self._crop_patch(frame_rgb, results.left_hand_landmarks,  scale=1.3)
            hand2_crop = self._crop_patch(frame_rgb, results.right_hand_landmarks, scale=1.3)
            body_feat  = self._normalize_body_pose(results.pose_landmarks)

            # Batch all three crops into one GPU tensor for efficiency
            batch = torch.stack([
                self.preprocess(Image.fromarray(face_crop)),
                self.preprocess(Image.fromarray(hand1_crop)),
                self.preprocess(Image.fromarray(hand2_crop)),
            ]).to(self.device)

            with torch.no_grad():
                face_vec   = self.dino_face(batch[0:1]).cpu().numpy()[0]
                hand_vecs  = self.dino_hands(batch[1:3]).cpu().numpy()

            self.feature_window.append((face_vec, hand_vecs[0], hand_vecs[1], body_feat))

            # Run SHuBERT every 2 frames once the window holds enough data
            if len(self.feature_window) >= self.min_frames and (self.frame_counter % 2 == 0):
                f_list   = list(self.feature_window)
                feat_dict = {
                    "face":  np.stack([x[0] for x in f_list]),
                    "hand1": np.stack([x[1] for x in f_list]),
                    "hand2": np.stack([x[2] for x in f_list]),
                    "body":  np.stack([x[3] for x in f_list]),
                }
                t0 = time.time()
                self.live_prediction     = predict_sign_features(
                    self.shubert_model, feat_dict, self.idx_to_gloss, device=self.device
                )
                self.last_infer_latency  = (time.time() - t0) * 1000
                self.was_hand_up         = True

        # ── COMMITMENT: lock sign when hands drop ─────────────────────
        else:
            if (self.was_hand_up
                    and len(self.feature_window) >= self.min_frames
                    and self.live_prediction is not None):

                self.last_committed_prediction = dict(self.live_prediction)
                committed_word = self.last_committed_prediction["top1_gloss"]

                # Sequence update: auto-reset only when max_sequence_len is configured
                if self.max_sequence_len and self.max_sequence_len > 0 and len(self.current_sequence) >= self.max_sequence_len:
                    self.current_sequence = [committed_word]
                else:
                    self.current_sequence.append(committed_word)

                # Fire external callback (notebook UI handler)
                if self.on_sign_committed is not None:
                    try:
                        self.on_sign_committed(
                            committed_word,
                            self.last_committed_prediction,
                            list(self.current_sequence),
                        )
                    except TypeError:
                        # Support older 2-argument callbacks
                        self.on_sign_committed(committed_word, self.last_committed_prediction)

                # Reset window so next sign starts clean
                self.feature_window.clear()
                self.live_prediction = None
                self.was_hand_up     = False

        # ── RENDER: draw HUD on the frame ─────────────────────────────
        annotated    = frame_bgr.copy()
        display_pred = self.live_prediction if active_signing else self.last_committed_prediction

        self._draw_skeleton(annotated, results)
        self._draw_signing_line(annotated, h, w, active_signing)
        self._draw_top_banner(annotated, h, w, display_pred, active_signing)
        self._draw_bottom_bar(annotated, h, w, active_signing)

        return annotated, display_pred

    # ------------------------------------------------------------------
    # HUD helpers (keep process_frame readable)
    # ------------------------------------------------------------------

    def _draw_skeleton(self, frame, results) -> None:
        spec_pt   = self.mp_draw.DrawingSpec(color=(0, 255, 128), thickness=2, circle_radius=2)
        spec_conn = self.mp_draw.DrawingSpec(color=(0, 200, 255), thickness=2)
        for lms in filter(None, [results.left_hand_landmarks, results.right_hand_landmarks]):
            self.mp_draw.draw_landmarks(frame, lms, mp.solutions.holistic.HAND_CONNECTIONS, spec_pt, spec_conn)

    def _draw_signing_line(self, frame, h, w, active) -> None:
        sy    = int(h * self.signing_y_threshold)
        color = (0, 255, 0) if active else (70, 70, 70)
        cv2.line(frame, (15, sy), (w - 15, sy), color, 2, cv2.LINE_AA)
        cv2.putText(frame, "--- SIGNING SPACE (KEEP HANDS RAISED ABOVE THIS LINE) ---",
                    (25, sy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    def _draw_top_banner(self, frame, h, w, pred, active_signing) -> None:
        # Semi-transparent dark background strip
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 6), (w - 8, 76), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        if pred is not None:
            top1  = pred.get("top1_gloss", "").upper()
            pct   = pred.get("top1_percentage", "")
            top5  = pred.get("top5", [])

            border_col = (0, 230, 255) if active_signing else (0, 255, 128)
            tag_col    = (0, 255, 255) if active_signing else (0, 255, 128)
            mode_tag   = "LIVE GUESS" if active_signing else "CONFIRMED SIGN"

            cv2.rectangle(frame, (8, 6), (w - 8, 76), border_col, 2)

            # Right-align confidence cleanly so it is always visible inside the frame
            conf_text = f"CONF: {pct}"
            (conf_w, _), _ = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_DUPLEX, 0.65, 2)
            conf_x = max(18, w - conf_w - 18)
            cv2.putText(frame, conf_text, (conf_x, 38),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

            # Fit left prediction label within remaining width so it never overlaps CONF
            left_text = f"[{mode_tag}]: {top1}"
            left_scale = 0.78
            (lw, _), _ = cv2.getTextSize(left_text, cv2.FONT_HERSHEY_DUPLEX, left_scale, 2)
            max_left_w = max(120, conf_x - 30)
            if lw > max_left_w:
                left_scale = max(0.45, left_scale * (max_left_w / lw))
            cv2.putText(frame, left_text, (18, 38),
                        cv2.FONT_HERSHEY_DUPLEX, left_scale, tag_col, 2, cv2.LINE_AA)

            if len(top5) >= 3:
                cands = "  |  ".join(
                    f"#{i+1} {top5[i]['gloss'].upper()} ({top5[i]['percentage']})"
                    for i in range(3)
                )
                cv2.putText(frame, f"Top 3: {cands}", (18, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (8, 6), (w - 8, 76), (100, 100, 100), 1)
            cv2.putText(frame, "SignBridge WLASL-100  |  Raise hands to begin",
                        (18, 34), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "Model will start guessing instantly as you sign!",
                        (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 128), 1, cv2.LINE_AA)

    def _draw_bottom_bar(self, frame, h, w, active_signing) -> None:
        by1, by2 = h - 38, h - 8
        overlay  = frame.copy()
        cv2.rectangle(overlay, (8, by1), (w - 8, by2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (8, by1), (w - 8, by2), (70, 70, 70), 1)

        # Status dot + label
        dot_color  = (0, 255, 0)     if active_signing else (120, 120, 120)
        text_color = (0, 255, 0)     if active_signing else (160, 160, 160)
        label      = "SIGNING"       if active_signing else "IDLE"
        cv2.circle(frame, (22, by1 + 15), 5, dot_color, -1)
        cv2.putText(frame, label, (32, by1 + 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.42, text_color, 1, cv2.LINE_AA)

        # Sequence display: unlimited ("List (3): A -> B -> C") or capped ("List (3/5): ...")
        seq_count = len(self.current_sequence)
        seq_text  = " -> ".join(w_item.upper() for w_item in self.current_sequence) or "[Empty]"
        if len(seq_text) > 52:
            seq_text = "... " + seq_text[-48:]
        if self.max_sequence_len and self.max_sequence_len > 0:
            seq_label = f"List ({seq_count}/{self.max_sequence_len}): {seq_text}"
            seq_color = (0, 215, 255) if seq_count >= self.max_sequence_len else (230, 230, 230)
        else:
            seq_label = f"List ({seq_count}): {seq_text}"
            seq_color = (230, 230, 230)
        cv2.putText(frame, seq_label, (115, by1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, seq_color, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def reset(self, clear_sequence: bool = True) -> None:
        """Resets inference state. Pass clear_sequence=False to keep the word list."""
        self.feature_window.clear()
        self.live_prediction = None
        self.was_hand_up     = False
        self.hand_up_counter = 0
        self.hand_down_counter = 0
        if clear_sequence:
            self.current_sequence.clear()

    def close(self) -> None:
        """Releases MediaPipe resources."""
        if hasattr(self, "mp_holistic") and self.mp_holistic:
            self.mp_holistic.close()
