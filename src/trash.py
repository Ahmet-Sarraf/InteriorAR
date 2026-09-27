"""
Trash Module
Handles the interactive Trash Can / Delete Zone.
Positioned comfortably at the middle-left of the screen to stay well inside
the camera field of view, with an expanded magnetic drop zone.
"""

import math
import time
import cv2
import numpy as np


class TrashCan:
    def __init__(self, center=(85, 260), radius=38):
        self.center = center
        self.base_radius = radius
        self.current_radius = float(radius)

    def contains_point(self, pt):
        """
        Expanded magnetic hit zone so user's hand doesn't have to stretch
        to the extreme edges of the camera view.
        """
        if pt is None:
            return False
        cx, cy = self.center
        x, y = pt
        dist = math.hypot(x - cx, y - cy)
        # Generous magnetic hit area (radius + 45px)
        return dist <= (self.current_radius + 45)

    def draw(self, frame, is_holding=False, is_hovered=False):
        """Renders the animated trash zone onto the frame."""
        cx, cy = self.center

        # Pulse animation when user is carrying an item
        if is_holding:
            pulse = math.sin(time.time() * 7.5) * 5.0
            target_r = self.base_radius + 8.0 + pulse
            if is_hovered:
                target_r = self.base_radius + 14.0
            self.current_radius = 0.8 * self.current_radius + 0.2 * target_r
        else:
            self.current_radius = 0.85 * self.current_radius + 0.15 * self.base_radius

        r = int(self.current_radius)

        # Background circle
        overlay = frame.copy()
        if is_hovered:
            bg_col = (25, 25, 180)       # Bright Crimson
            border_col = (70, 70, 255)
        elif is_holding:
            bg_col = (20, 20, 75)        # Pulsing Red
            border_col = (50, 50, 230)
        else:
            bg_col = (28, 30, 38)        # Dark slate
            border_col = (65, 70, 85)

        cv2.circle(overlay, (cx, cy), r, bg_col, -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.circle(frame, (cx, cy), r, border_col, 2, lineType=cv2.LINE_AA)

        # Trash icon drawing (Lid, Body, Lines)
        icon_col = (255, 255, 255) if (is_holding or is_hovered) else (145, 150, 165)

        # Bin body
        bw = 14
        bh = 19
        top_y = cy - 4
        bot_y = top_y + bh
        pts_body = np.array([
            [cx - bw, top_y],
            [cx + bw, top_y],
            [cx + bw - 3, bot_y],
            [cx - bw + 3, bot_y]
        ], dtype=np.int32)
        cv2.polylines(frame, [pts_body], isClosed=True, color=icon_col, thickness=2, lineType=cv2.LINE_AA)

        # Vertical ribs on bin body
        cv2.line(frame, (cx - 5, top_y + 3), (cx - 4, bot_y - 2), icon_col, 1, lineType=cv2.LINE_AA)
        cv2.line(frame, (cx, top_y + 3), (cx, bot_y - 2), icon_col, 1, lineType=cv2.LINE_AA)
        cv2.line(frame, (cx + 5, top_y + 3), (cx + 4, bot_y - 2), icon_col, 1, lineType=cv2.LINE_AA)

        # Bin Lid
        if is_hovered:
            # Open tilted lid animation
            cv2.line(frame, (cx - bw - 4, top_y - 2), (cx + bw + 3, top_y - 12), icon_col, 2, lineType=cv2.LINE_AA)
        else:
            # Closed lid
            cv2.line(frame, (cx - bw - 3, top_y), (cx + bw + 3, top_y), icon_col, 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx - 5, top_y - 4), (cx + 5, top_y - 4), icon_col, 2, lineType=cv2.LINE_AA)

        # Text labels
        if is_hovered:
            cv2.putText(frame, "SILMEK ICIN BIRAKIN", (cx + r + 12, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 255), 2, cv2.LINE_AA)
        elif is_holding:
            cv2.putText(frame, "Cop Kutusu (Sil)", (cx + r + 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 230), 1, cv2.LINE_AA)
