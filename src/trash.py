"""
Trash Module
Handles the ergonomic Top-Center Delete Capsule (Drop Zone) that appears
automatically when the user is holding a furniture item, right in the center
of the camera's sweet spot so the hand never has to stretch to screen edges.
"""

import math
import time
import cv2
import numpy as np
from src.text_renderer import put_text, get_text_size


class TrashCan:
    def __init__(self, center=(170, 642), radius=34):
        self.center = center
        self.base_radius = radius
        self.half_w = 142
        self.half_h = 22

    def contains_point(self, pt):
        """
        Checks if cursor point (x, y) is inside the bottom-left delete capsule
        (kept clear of the 3D walls so wall items can be mounted freely).
        """
        if pt is None:
            return False
        cx, cy = self.center
        x, y = pt
        return (abs(x - cx) <= self.half_w + 10) and (abs(y - cy) <= self.half_h + 8)

    def draw(self, frame, is_holding=False, is_hovered=False):
        """
        Renders the sleek top-center delete drop capsule ONLY when holding an item,
        keeping the studio view completely clean otherwise.
        """
        if not is_holding:
            return

        cx, cy = self.center
        pulse = int(math.sin(time.time() * 8.0) * 4.0)
        hw = self.half_w + (10 if is_hovered else pulse)
        hh = self.half_h + (4 if is_hovered else 0)

        x1, y1 = cx - hw, cy - hh
        x2, y2 = cx + hw, cy + hh

        if is_hovered:
            bg_col = (25, 25, 195)       # Bright Crimson when hovered
            border_col = (90, 90, 255)
            alpha = 0.92
        else:
            bg_col = (24, 22, 78)        # Deep pulsing ruby slate
            border_col = (65, 65, 235)
            alpha = 0.84

        fh, fw = frame.shape[:2]
        rx1, ry1 = max(0, x1), max(0, y1)
        rx2, ry2 = min(fw, x2), min(fh, y2)
        if rx2 > rx1 and ry2 > ry1:
            roi = frame[ry1:ry2, rx1:rx2]
            overlay_roi = np.empty_like(roi)
            overlay_roi[:] = bg_col
            cv2.addWeighted(overlay_roi, alpha, roi, 1.0 - alpha, 0, roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if is_hovered else 1, lineType=cv2.LINE_AA)

        # Draw compact trash bin icon on the left side of the capsule
        ix = x1 + 26
        iy = cy + 2
        icon_col = (255, 255, 255) if is_hovered else (210, 210, 255)
        bw, bh = 9, 13
        top_y = iy - 5
        bot_y = top_y + bh
        pts_body = np.array([
            [ix - bw, top_y],
            [ix + bw, top_y],
            [ix + bw - 2, bot_y],
            [ix - bw + 2, bot_y]
        ], dtype=np.int32)
        cv2.polylines(frame, [pts_body], isClosed=True, color=icon_col, thickness=2, lineType=cv2.LINE_AA)
        cv2.line(frame, (ix - 3, top_y + 3), (ix - 2, bot_y - 2), icon_col, 1, lineType=cv2.LINE_AA)
        cv2.line(frame, (ix + 3, top_y + 3), (ix + 2, bot_y - 2), icon_col, 1, lineType=cv2.LINE_AA)

        if is_hovered:
            cv2.line(frame, (ix - bw - 2, top_y - 2), (ix + bw + 2, top_y - 8), icon_col, 2, lineType=cv2.LINE_AA)
        else:
            cv2.line(frame, (ix - bw - 2, top_y), (ix + bw + 2, top_y), icon_col, 2, lineType=cv2.LINE_AA)

        label = "BIRAKINCA SİLİNİR!" if is_hovered else "SİLMEK İÇİN BURAYA BIRAKIN (veya X)"
        (tw, th), _ = get_text_size(label, 0.40, 2 if is_hovered else 1)
        tx = ix + 20
        ty = cy + th // 2
        put_text(frame, label, (tx, ty), 0.40, (255, 255, 255) if is_hovered else (230, 220, 255), 2 if is_hovered else 1)
