"""
HandTracker Module
Handles Google MediaPipe Tasks Vision HandLandmarker (VIDEO tracking mode),
reliable pinch detection with Schmitt trigger hysteresis, and 21-point skeletal landmark extraction.
"""

import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from src.text_renderer import put_text


class HandTracker:
    # Skeletal hand connections for AR bone visualization
    HAND_CONNECTIONS = [
        # Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Index
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Middle
        (9, 10), (10, 11), (11, 12),
        # Ring
        (13, 14), (14, 15), (15, 16),
        # Pinky
        (0, 17), (17, 18), (18, 19), (19, 20),
        # Palm connections
        (5, 9), (9, 13), (13, 17)
    ]

    def __init__(self, model_path=None, max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5):
        if model_path is None:
            curr_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(curr_dir, "assets", "models", "hand_landmarker.task")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"HandLandmarker model not found at {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=vision.RunningMode.VIDEO
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None
        self._last_ts_ms = 0
        self._prev_right_palm = None
        self._prev_left_palm = None

    def process(self, frame_bgr):
        """Processes a BGR OpenCV frame using MediaPipe Tasks Vision VIDEO mode."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_ts_ms:
            now_ms = self._last_ts_ms + 1
        self._last_ts_ms = now_ms
        self.results = self.detector.detect_for_video(mp_image, now_ms)
        return self.results

    def get_hand_landmarks(self, frame_shape):
        """Returns list of hands, each containing 21 pixel-space (x, y, z) coordinates."""
        h, w = frame_shape[:2]
        hands_list = []

        if self.results and self.results.hand_landmarks:
            for hand_landmarks in self.results.hand_landmarks:
                landmarks = []
                for lm in hand_landmarks:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    pz = lm.z
                    landmarks.append((px, py, pz))
                hands_list.append(landmarks)

        return hands_list

    def get_separated_hands(self, frame_shape):
        """
        Separates detected hands into (right_hand, left_hand) for a horizontally mirrored frame.
        - Right Hand (Sağ El): Controls Air Mouse cursor, grabbing, dragging, and dropping.
        - Left Hand (Sol El): Controls furniture scaling (up/down) and 360° rotation (left/right).
        Uses both MediaPipe handedness and spatial palm continuity so hands never swap mid-gesture.
        """
        h, w = frame_shape[:2]
        if not self.results or not self.results.hand_landmarks:
            self._prev_right_palm = None
            self._prev_left_palm = None
            return None, None

        parsed = []
        handedness_list = getattr(self.results, "handedness", None) or []

        for idx, hand_landmarks in enumerate(self.results.hand_landmarks):
            landmarks = [(int(lm.x * w), int(lm.y * h), lm.z) for lm in hand_landmarks]
            palm_x = 0.5 * (landmarks[0][0] + landmarks[9][0])
            palm_y = 0.5 * (landmarks[0][1] + landmarks[9][1])

            # Note: On a horizontally flipped (mirrored) webcam frame,
            # MediaPipe's anatomical "Left" label corresponds to the user's physical RIGHT hand.
            mp_label = None
            mp_score = 0.0
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                raw_name = getattr(cat, "category_name", "") or getattr(cat, "display_name", "")
                mp_score = float(getattr(cat, "score", 0.0))
                if raw_name == "Left":
                    mp_label = "RIGHT"
                elif raw_name == "Right":
                    mp_label = "LEFT"

            parsed.append({
                "landmarks": landmarks,
                "palm": (palm_x, palm_y),
                "mp_label": mp_label,
                "mp_score": mp_score
            })

        right_hand = None
        left_hand = None

        if len(parsed) >= 2:
            # Prefer temporal palm continuity when both hands were tracked in the previous frame
            # so crossing hands never swap Right/Left roles mid-gesture.
            assigned_two = False
            h0, h1 = parsed[0], parsed[-1]
            if len(parsed) == 2 and self._prev_left_palm is not None and self._prev_right_palm is not None:
                d_normal = (
                    float(np.hypot(h0["palm"][0] - self._prev_left_palm[0], h0["palm"][1] - self._prev_left_palm[1]))
                    + float(np.hypot(h1["palm"][0] - self._prev_right_palm[0], h1["palm"][1] - self._prev_right_palm[1]))
                )
                d_swapped = (
                    float(np.hypot(h1["palm"][0] - self._prev_left_palm[0], h1["palm"][1] - self._prev_left_palm[1]))
                    + float(np.hypot(h0["palm"][0] - self._prev_right_palm[0], h0["palm"][1] - self._prev_right_palm[1]))
                )
                if min(d_normal, d_swapped) < 260.0 and abs(d_normal - d_swapped) > 25.0:
                    if d_normal <= d_swapped:
                        left_info, right_info = h0, h1
                    else:
                        left_info, right_info = h1, h0
                    assigned_two = True

            # Otherwise trust MediaPipe anatomical handedness if both labels are distinct and confident
            if not assigned_two and len(parsed) == 2:
                l0, l1 = h0["mp_label"], h1["mp_label"]
                if l0 in ("LEFT", "RIGHT") and l1 in ("LEFT", "RIGHT") and l0 != l1:
                    if min(h0["mp_score"], h1["mp_score"]) >= 0.65:
                        left_info = h0 if l0 == "LEFT" else h1
                        right_info = h1 if l0 == "LEFT" else h0
                        assigned_two = True

            # Fallback to horizontal screen order
            if not assigned_two:
                parsed.sort(key=lambda item: item["palm"][0])
                left_info = parsed[0]
                right_info = parsed[-1]

            left_hand = left_info["landmarks"]
            right_hand = right_info["landmarks"]
            self._prev_left_palm = left_info["palm"]
            self._prev_right_palm = right_info["palm"]

        elif len(parsed) == 1:
            h_info = parsed[0]
            px, py = h_info["palm"]
            assigned = h_info["mp_label"]

            d_right = (
                float(np.hypot(px - self._prev_right_palm[0], py - self._prev_right_palm[1]))
                if self._prev_right_palm is not None else 9999.0
            )
            d_left = (
                float(np.hypot(px - self._prev_left_palm[0], py - self._prev_left_palm[1]))
                if self._prev_left_palm is not None else 9999.0
            )

            if d_right < 135.0 and d_right < d_left:
                assigned = "RIGHT"
            elif d_left < 135.0 and d_left < d_right:
                assigned = "LEFT"
            elif assigned is None:
                assigned = "RIGHT" if px >= (w * 0.45) else "LEFT"

            if assigned == "RIGHT":
                right_hand = h_info["landmarks"]
                self._prev_right_palm = (px, py)
                self._prev_left_palm = None
            else:
                left_hand = h_info["landmarks"]
                self._prev_left_palm = (px, py)
                self._prev_right_palm = None

        return right_hand, left_hand

    def draw_landmarks(self, frame):
        """Draws glowing futuristic AR skeletal landmarks on the frame with Right/Left role colors."""
        if not self.results or not self.results.hand_landmarks:
            return

        h, w = frame.shape[:2]
        right_hand, left_hand = self.get_separated_hands((h, w))

        for role, hand_pts, bone_col, tag in [
            ("RIGHT", right_hand, (0, 220, 255), "SAĞ EL (Tut/Taşı)"),
            ("LEFT", left_hand, (180, 120, 255), "SOL EL (Boyut/Yön)")
        ]:
            if hand_pts is None:
                continue
            pts = [(pt[0], pt[1]) for pt in hand_pts]

            for start_idx, end_idx in self.HAND_CONNECTIONS:
                cv2.line(frame, pts[start_idx], pts[end_idx], bone_col, 2, lineType=cv2.LINE_AA)

            for i, (x, y) in enumerate(pts):
                if i in [4, 8, 12, 16, 20]:
                    cv2.circle(frame, (x, y), 5, (0, 255, 120), -1, lineType=cv2.LINE_AA)
                    cv2.circle(frame, (x, y), 7, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(frame, (x, y), 3, bone_col, -1, lineType=cv2.LINE_AA)

            wx, wy = pts[0]
            put_text(frame, tag, (max(6, wx - 45), min(h - 8, wy + 22)), 0.36, bone_col, 1)

    @staticmethod
    def get_fingers_up(landmarks):
        """Determines which fingers are open/up."""
        if not landmarks or len(landmarks) < 21:
            return {'thumb': False, 'index': False, 'middle': False, 'ring': False, 'pinky': False}

        fingers = {}
        fingers['index'] = landmarks[8][1] < landmarks[6][1]
        fingers['middle'] = landmarks[12][1] < landmarks[10][1]
        fingers['ring'] = landmarks[16][1] < landmarks[14][1]
        fingers['pinky'] = landmarks[20][1] < landmarks[18][1]

        thumb_tip = np.array(landmarks[4][:2])
        pinky_base = np.array(landmarks[17][:2])
        thumb_ip = np.array(landmarks[3][:2])
        fingers['thumb'] = np.linalg.norm(thumb_tip - pinky_base) > np.linalg.norm(thumb_ip - pinky_base)

        return fingers

    @staticmethod
    def get_hand_depth_size(landmarks):
        """
        Estimates apparent hand proximity (camera depth: forward/backward) using the rigid
        metacarpal bone lengths (Wrist 0 to Index MCP 5, Middle MCP 9, and Pinky MCP 17).
        """
        if not landmarks or len(landmarks) < 21:
            return 0.0

        w0 = np.array(landmarks[0][:2], dtype=np.float32)
        m5 = np.array(landmarks[5][:2], dtype=np.float32)
        m9 = np.array(landmarks[9][:2], dtype=np.float32)
        m17 = np.array(landmarks[17][:2], dtype=np.float32)

        d5 = float(np.linalg.norm(m5 - w0))
        d9 = float(np.linalg.norm(m9 - w0))
        d17 = float(np.linalg.norm(m17 - w0))
        return (d5 + d9 + d17) / 3.0

    @staticmethod
    def get_pinch(landmarks, threshold_px=42, adaptive=False, was_pinching=False):
        """
        Reliable and responsive pinch calculation with hysteresis (Schmitt trigger).
        Measures Euclidean distance between thumb tip (4) and index tip (8).
        """
        if not landmarks or len(landmarks) < 21:
            return False, 0, 0, 9999

        thumb_tip = np.array(landmarks[4][:2])
        index_tip = np.array(landmarks[8][:2])
        dist = float(np.linalg.norm(thumb_tip - index_tip))

        if adaptive:
            palm_sz = HandTracker.get_hand_depth_size(landmarks)
            on_thresh = min(46.0, max(34.0, palm_sz * 0.36))
            off_thresh = on_thresh + 9.0
        else:
            on_thresh = float(threshold_px)
            off_thresh = float(threshold_px) + 8.0

        eff_thresh = off_thresh if was_pinching else on_thresh
        is_pinching = (dist < eff_thresh)
        center = (thumb_tip + index_tip) / 2
        return is_pinching, int(center[0]), int(center[1]), dist
