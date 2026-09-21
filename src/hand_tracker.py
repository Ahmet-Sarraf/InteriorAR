"""
HandTracker Module
Handles Google MediaPipe Tasks Vision HandLandmarker (modern 2026 API)
and 21-point skeletal landmark extraction.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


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
            # Look in assets/models/hand_landmarker.task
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
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None

    def process(self, frame_bgr):
        """
        Processes a BGR OpenCV frame using MediaPipe Tasks Vision.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self.results = self.detector.detect(mp_image)
        return self.results

    def get_hand_landmarks(self, frame_shape):
        """
        Returns list of hands, each containing 21 pixel-space (x, y, z) coordinates.
        frame_shape: (height, width)
        """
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

    def draw_landmarks(self, frame):
        """Draws glowing futuristic AR skeletal landmarks on the frame."""
        if not self.results or not self.results.hand_landmarks:
            return

        h, w = frame.shape[:2]
        for hand_lms in self.results.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]

            # Draw bones
            for start_idx, end_idx in self.HAND_CONNECTIONS:
                pt1 = pts[start_idx]
                pt2 = pts[end_idx]
                cv2.line(frame, pt1, pt2, (0, 220, 255), 2, lineType=cv2.LINE_AA)

            # Draw joints
            for i, (x, y) in enumerate(pts):
                # Highlight fingertips (4, 8, 12, 16, 20) with larger rings
                if i in [4, 8, 12, 16, 20]:
                    cv2.circle(frame, (x, y), 5, (0, 255, 120), -1, lineType=cv2.LINE_AA)
                    cv2.circle(frame, (x, y), 7, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(frame, (x, y), 3, (255, 200, 0), -1, lineType=cv2.LINE_AA)

    @staticmethod
    def get_fingers_up(landmarks):
        """
        Determines which fingers are open/up.
        Returns dict with booleans: {'thumb': bool, 'index': bool, 'middle': bool, 'ring': bool, 'pinky': bool}
        """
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
    def get_pinch(landmarks, threshold_px=42):
        """
        Checks if thumb tip (4) and index tip (8) are pinched together.
        Returns: (is_pinching, center_x, center_y, distance)
        """
        if not landmarks or len(landmarks) < 21:
            return False, 0, 0, 9999

        thumb_tip = np.array(landmarks[4][:2])
        index_tip = np.array(landmarks[8][:2])

        dist = np.linalg.norm(thumb_tip - index_tip)
        center = (thumb_tip + index_tip) / 2
        is_pinching = dist < threshold_px

        return is_pinching, int(center[0]), int(center[1]), float(dist)
