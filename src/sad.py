"""
src/sad.py
----------
Autonomous Sign Activity Detection (SAD) for SignBridge Live Webcam Agent.

Core Logic:
1. HANDS UP (Hand raised into signing space y < threshold):
   -> Immediately starts RECORDING and keeps recording while hands are up.
2. HANDS DOWN (Hand lowered y >= threshold or out of frame):
   -> Immediately STOPS recording, triggers 5-stage feature extraction & neural inference.
3. ON-SCREEN HUD:
   -> Displays current predicted sign & confidence percentage directly on the video screen.
"""

from __future__ import annotations

import collections
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp


class AgentState:
    IDLE = "IDLE"
    RECORDING = "RECORDING"
    PROCESSING = "PROCESSING"
    COOLDOWN = "COOLDOWN"


class SignActivityDetector:
    """
    Autonomous Sign Activity Detector (SAD) based on hand landmark tracking.
    Operates as an Agentic perception loop over consecutive video frames.
    """

    def __init__(
        self,
        signing_y_threshold: float = 0.78,     # Upper 78% of frame is signing space
        start_frames: int = 2,                 # Consecutive frames with hands up to trigger recording
        stop_frames: int = 5,                  # Consecutive frames with hands down to trigger stop (~0.15s)
        min_sign_frames: int = 12,             # Minimum frames for a valid sign (~0.4s)
        max_sign_frames: int = 90,             # Maximum cap before auto-stop (~3.0s)
        pre_buffer_frames: int = 6,            # Frames buffered prior to trigger
        post_predict_debounce: float = 1.0,    # Debounce cooldown after prediction
        enabled: bool = True,
    ) -> None:
        self.signing_y_threshold = signing_y_threshold
        self.start_frames = start_frames
        self.stop_frames = stop_frames
        self.min_sign_frames = min_sign_frames
        self.max_sign_frames = max_sign_frames
        self.pre_buffer_frames = pre_buffer_frames
        self.post_predict_debounce = post_predict_debounce
        self.enabled = enabled

        # State tracking
        self.state: str = AgentState.IDLE
        self.consecutive_up_frames: int = 0
        self.consecutive_down_frames: int = 0
        self.last_predict_time: float = 0.0

        # Frame buffers
        self.pre_buffer: Deque[np.ndarray] = collections.deque(maxlen=pre_buffer_frames)
        self.active_clip: List[np.ndarray] = []

        # Latest prediction for on-screen HUD display
        self.last_prediction: Optional[Dict[str, Any]] = None

        # MediaPipe Hands instance with high sensitivity (0.3 detection confidence)
        self.mp_hands = mp.solutions.hands
        self.hands_detector = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Callback hook
        self.on_gesture_complete: Optional[Callable[[List[np.ndarray]], None]] = None

    def reset(self) -> None:
        """Resets detector state to IDLE."""
        self.state = AgentState.IDLE
        self.consecutive_up_frames = 0
        self.consecutive_down_frames = 0
        self.pre_buffer.clear()
        self.active_clip = []

    def set_processing(self) -> None:
        """Put detector in PROCESSING mode while inference runs."""
        self.state = AgentState.PROCESSING

    def finish_processing(self, prediction_result: Optional[Dict[str, Any]] = None) -> None:
        """Call after inference completes to enter debounce cooldown and update OSD."""
        self.state = AgentState.COOLDOWN
        self.last_predict_time = time.time()
        self.active_clip = []
        self.consecutive_up_frames = 0
        self.consecutive_down_frames = 0
        if prediction_result is not None:
            self.last_prediction = prediction_result

    def check_hands_up(self, frame_rgb: np.ndarray) -> Tuple[bool, List[Any], float]:
        """
        Determines if at least one hand is raised in signing space.
        Returns:
            is_hand_up: bool
            landmarks: list of landmarks
            highest_hand_y: normalized y coordinate of the highest hand point
        """
        results = self.hands_detector.process(frame_rgb)
        if not results.multi_hand_landmarks:
            return False, [], 1.0

        is_hand_up = False
        highest_y = 1.0

        for hand_lms in results.multi_hand_landmarks:
            # Check wrist (0), middle MCP (9), and middle tip (12)
            wrist_y = hand_lms.landmark[0].y
            palm_y = hand_lms.landmark[9].y
            tip_y = hand_lms.landmark[12].y

            min_y = min(wrist_y, palm_y, tip_y)
            if min_y < highest_y:
                highest_y = min_y

            # If any significant part of the hand is above signing_y_threshold -> Hand is UP
            if min_y < self.signing_y_threshold:
                is_hand_up = True

        return is_hand_up, results.multi_hand_landmarks, highest_y

    def process_frame(
        self, frame_bgr: np.ndarray, draw_overlay: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Main per-frame analysis method called from the webcam loop.
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        trigger_now = False
        clip_to_process: Optional[List[np.ndarray]] = None

        now = time.time()
        if self.state == AgentState.COOLDOWN:
            if now - self.last_predict_time >= self.post_predict_debounce:
                self.reset()

        is_hand_up = False
        landmarks = []
        highest_y = 1.0

        if self.enabled and self.state != AgentState.PROCESSING:
            is_hand_up, landmarks, highest_y = self.check_hands_up(frame_rgb)

            # --- State Machine Transitions ---
            if self.state == AgentState.IDLE or self.state == AgentState.COOLDOWN:
                # Maintain pre-roll buffer in idle
                self.pre_buffer.append(frame_bgr.copy())

                if is_hand_up and self.state != AgentState.COOLDOWN:
                    self.consecutive_up_frames += 1
                    if self.consecutive_up_frames >= self.start_frames:
                        # HANDS ARE RAISED -> START RECORDING!
                        self.state = AgentState.RECORDING
                        self.active_clip = list(self.pre_buffer)
                        self.active_clip.append(frame_bgr.copy())
                        self.consecutive_down_frames = 0
                else:
                    self.consecutive_up_frames = 0

            elif self.state == AgentState.RECORDING:
                # Append current frame
                self.active_clip.append(frame_bgr.copy())
                clip_len = len(self.active_clip)

                if not is_hand_up:
                    self.consecutive_down_frames += 1
                else:
                    self.consecutive_down_frames = max(0, self.consecutive_down_frames - 1)

                # Stop conditions:
                # 1. Hands stayed down for stop_frames (~0.15s)
                # 2. Maximum clip length reached (~3s)
                hands_lowered = (self.consecutive_down_frames >= self.stop_frames)
                max_reached = (clip_len >= self.max_sign_frames)

                if hands_lowered or max_reached:
                    if clip_len >= self.min_sign_frames:
                        # Valid sign completed! Trigger predict!
                        self.state = AgentState.PROCESSING
                        clip_to_process = list(self.active_clip)
                        trigger_now = True
                        if self.on_gesture_complete is not None:
                            self.on_gesture_complete(clip_to_process)
                    else:
                        # Movement too brief (< 0.4s) -> discard
                        self.reset()

        # --- Draw On-Screen Display (OSD / HUD) ---
        annotated = frame_bgr.copy() if draw_overlay else frame_bgr

        if draw_overlay:
            # 1. Draw hand landmarks
            if landmarks:
                for hand_lms in landmarks:
                    self.mp_draw.draw_landmarks(
                        annotated,
                        hand_lms,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(color=(0, 255, 128), thickness=2, circle_radius=2),
                        self.mp_draw.DrawingSpec(color=(0, 200, 255), thickness=2),
                    )

            # 2. Draw signing space boundary line
            sy = int(h * self.signing_y_threshold)
            line_color = (0, 255, 0) if is_hand_up else (80, 80, 80)
            cv2.line(annotated, (15, sy), (w - 15, sy), line_color, 2, cv2.LINE_AA)
            cv2.putText(
                annotated,
                "--- SIGNING SPACE (RAISE HANDS ABOVE THIS LINE) ---",
                (25, sy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                line_color,
                1,
                cv2.LINE_AA,
            )

            # 3. TOP ON-SCREEN BANNER: PREDICTION & CONFIDENCE
            if self.last_prediction is not None:
                top1 = self.last_prediction.get("top1_gloss", "").upper()
                pct = self.last_prediction.get("top1_percentage", "")
                lat = self.last_prediction.get("latency_ms", 0.0)

                # Semi-transparent dark banner at top
                overlay = annotated.copy()
                cv2.rectangle(overlay, (10, 8), (w - 10, 75), (15, 15, 15), -1)
                cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)
                cv2.rectangle(annotated, (10, 8), (w - 10, 75), (0, 220, 255), 2)

                # Main predicted word in big bold letters
                pred_str = f"PREDICTED SIGN: {top1}"
                conf_str = f"CONFIDENCE: {pct}"
                cv2.putText(annotated, pred_str, (22, 40), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(annotated, conf_str, (w - 230, 40), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 128), 2, cv2.LINE_AA)

                # Top-3 candidates subtitle
                top5 = self.last_prediction.get("top5", [])
                if len(top5) >= 3:
                    cand_str = f"Top 3: #1 {top5[0]['gloss'].upper()} ({top5[0]['percentage']}) | #2 {top5[1]['gloss'].upper()} ({top5[1]['percentage']}) | #3 {top5[2]['gloss'].upper()} ({top5[2]['percentage']})"
                    cv2.putText(annotated, cand_str, (22, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
            else:
                # Default header banner
                overlay = annotated.copy()
                cv2.rectangle(overlay, (10, 8), (w - 10, 48), (20, 20, 20), -1)
                cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)
                cv2.rectangle(annotated, (10, 8), (w - 10, 48), (100, 100, 100), 1)
                cv2.putText(
                    annotated,
                    "SignBridge WLASL AI Agent  |  Ready for Signs",
                    (22, 34),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # 4. BOTTOM ACTION STATUS BAR
            if self.state == AgentState.RECORDING:
                cur_len = len(self.active_clip)
                # Bright red border around video frame
                cv2.rectangle(annotated, (3, 3), (w - 3, h - 3), (0, 0, 255), 4)
                # Bottom status pill
                cv2.rectangle(annotated, (15, h - 45), (320, h - 12), (0, 0, 180), -1)
                cv2.putText(
                    annotated,
                    f"RECORDING... ({cur_len} frames)",
                    (25, h - 23),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.circle(annotated, (295, h - 27), 7, (0, 255, 255), -1)

            elif self.state == AgentState.PROCESSING:
                cv2.rectangle(annotated, (3, 3), (w - 3, h - 3), (255, 140, 0), 4)
                cv2.rectangle(annotated, (15, h - 45), (360, h - 12), (180, 80, 0), -1)
                cv2.putText(
                    annotated,
                    "ANALYZING SIGN WITH GPU...",
                    (25, h - 23),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            elif self.state == AgentState.COOLDOWN:
                rem = max(0.0, self.post_predict_debounce - (now - self.last_predict_time))
                cv2.rectangle(annotated, (15, h - 45), (280, h - 12), (40, 40, 40), -1)
                cv2.putText(
                    annotated,
                    f"PAUSE ({rem:.1f}s) Lower hands...",
                    (25, h - 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )

            elif self.state == AgentState.IDLE:
                hand_status = "Hands Raised" if is_hand_up else "Hands Down"
                color = (0, 255, 0) if is_hand_up else (150, 150, 150)
                cv2.putText(
                    annotated,
                    f"Agent: IDLE ({hand_status})",
                    (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        info = {
            "state": self.state,
            "is_hand_up": is_hand_up,
            "clip_length": len(self.active_clip),
            "triggered": trigger_now,
            "clip": clip_to_process,
        }
        return annotated, info

    def close(self) -> None:
        """Release MediaPipe resources."""
        if hasattr(self, "hands_detector") and self.hands_detector:
            self.hands_detector.close()
