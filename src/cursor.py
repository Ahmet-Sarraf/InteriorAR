"""
Cursor Module
Handles smoothed Air Mouse cursor tracking and dynamic visual morphing
(Pointer, Grab, Holding, Dwell Loading Circle).
"""

import cv2
import numpy as np


class AirCursor:
    """
    Air Mouse Cursor with jitter smoothing (EMA filter) and dynamic visual states.
    States:
        - "DEFAULT": Normal navigation cursor
        - "HOVER": Hovering over interactive object
        - "GRAB": Actively pinching / grabbing
        - "HOLDING": Carrying an object (sticky mode)
        - "DWELL": Dwell-time timer running (radial loading circle)
    """
    def __init__(self, smoothing_factor=0.35):
        self.smooth_factor = smoothing_factor
        self.x = None
        self.y = None
        self.state = "DEFAULT"
        self.dwell_progress = 0.0

    def update(self, raw_point):
        """Applies Exponential Moving Average (EMA) to eliminate hand tremors."""
        if raw_point is None:
            return None

        rx, ry = raw_point
        if self.x is None or self.y is None:
            self.x = float(rx)
            self.y = float(ry)
        else:
            self.x = self.smooth_factor * float(rx) + (1.0 - self.smooth_factor) * self.x
            self.y = self.smooth_factor * float(ry) + (1.0 - self.smooth_factor) * self.y

        return (int(self.x), int(self.y))

    def get_pos(self):
        if self.x is None or self.y is None:
            return None
        return (int(self.x), int(self.y))

    def draw(self, frame, state="DEFAULT", progress=0.0, holding_item_name=None):
        """Renders the morphing cursor onto the canvas frame."""
        pos = self.get_pos()
        if pos is None:
            return

        cx, cy = pos
        self.state = state
        self.dwell_progress = progress

        # 1. DWELL-TIME RADIAL PROGRESS RING (wraps around cursor)
        if progress > 0.0:
            radius = 28
            # Background track ring
            cv2.circle(frame, (cx, cy), radius, (70, 70, 80), 2, lineType=cv2.LINE_AA)
            # Animated arc from top (-90 deg)
            end_angle = -90 + int(progress * 360)
            # Color transition: yellow to bright green
            fill_b = 40
            fill_g = int(min(255, 120 + progress * 135))
            fill_r = int(max(0, (1.0 - progress) * 255))
            cv2.ellipse(frame, (cx, cy), (radius, radius), 0, -90, end_angle, (fill_b, fill_g, fill_r), 3, lineType=cv2.LINE_AA)

        # 2. MORPHING CURSOR ICON BASED ON STATE
        if state == "HOLDING":
            # Grabbing / Holding: Locked closed fist/crosshair in bright gold/green
            cv2.circle(frame, (cx, cy), 18, (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 8, (0, 255, 120), -1, lineType=cv2.LINE_AA)
            # Grip claws
            cv2.line(frame, (cx - 14, cy), (cx - 6, cy), (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx + 6, cy), (cx + 14, cy), (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 14), (cx, cy - 6), (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx, cy + 6), (cx, cy + 14), (0, 215, 255), 2, lineType=cv2.LINE_AA)

            if holding_item_name:
                badge_text = f"TUTULUYOR: {holding_item_name}"
                cv2.putText(frame, badge_text, (cx + 22, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        elif state == "GRAB" or state == "PINCH":
            # Pinch trigger instant: Tight locked ring with glowing center
            cv2.circle(frame, (cx, cy), 14, (0, 255, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1, lineType=cv2.LINE_AA)

        elif state == "HOVER":
            # Hovering over interactive object: Expanded subtle radar ring
            cv2.circle(frame, (cx, cy), 16, (0, 230, 255), 1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 5, (0, 230, 255), -1, lineType=cv2.LINE_AA)

        else:
            # DEFAULT: Sleek mouse arrow / reticle cursor
            # Outer subtle halo
            cv2.circle(frame, (cx, cy), 12, (180, 180, 190), 1, lineType=cv2.LINE_AA)
            # Center bright dot
            cv2.circle(frame, (cx, cy), 4, (0, 220, 255), -1, lineType=cv2.LINE_AA)
            # Mouse arrow pointer lines
            arrow_pts = np.array([
                [cx, cy],
                [cx, cy + 16],
                [cx + 5, cy + 12],
                [cx + 12, cy + 16],
                [cx + 14, cy + 13],
                [cx + 7, cy + 9],
                [cx + 13, cy + 9]
            ], dtype=np.int32)
            cv2.polylines(frame, [arrow_pts], isClosed=True, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
            cv2.fillPoly(frame, [arrow_pts], (40, 200, 255), lineType=cv2.LINE_AA)
