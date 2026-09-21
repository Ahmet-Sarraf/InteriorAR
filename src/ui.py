"""
UI Module
Handles modern AR HUD, radial dwell-time progress animations,
and touchless color palette pop-ups.
"""

import cv2
import numpy as np


class UIOverlay:
    # Color palette options (BGR values)
    PALETTE = [
        {"name": "Royal Blue",   "bgr": (220, 110, 40),  "rgb_hex": "#286edc"},
        {"name": "Ruby Red",     "bgr": (45, 45, 215),   "rgb_hex": "#d72d2d"},
        {"name": "Forest Green", "bgr": (50, 160, 45),   "rgb_hex": "#2da032"},
        {"name": "Warm Beige",   "bgr": (175, 215, 235), "rgb_hex": "#ebd7af"},
        {"name": "Charcoal",     "bgr": (50, 50, 50),     "rgb_hex": "#323232"},
        {"name": "Rotate 45°",   "bgr": (200, 180, 70),  "action": "rotate"},
        {"name": "Close",        "bgr": (80, 80, 100),   "action": "close"},
    ]

    @staticmethod
    def draw_hud(frame, fps, mode_text, instructions=None):
        """Draws top status bar with glassmorphism aesthetic."""
        h, w = frame.shape[:2]

        # Top bar overlay
        bar_height = 48
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_height), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Bottom subtle accent line
        cv2.line(frame, (0, bar_height), (w, bar_height), (0, 200, 255), 2)

        # Title & Mode
        cv2.putText(frame, "InteriorAR", (15, 32), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"|  Mode: {mode_text}", (150, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2, cv2.LINE_AA)

        # FPS on top right
        fps_text = f"{int(fps)} FPS"
        cv2.putText(frame, fps_text, (w - 110, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 120), 2, cv2.LINE_AA)

        # Optional bottom instruction bar
        if instructions:
            inst_bar_y = h - 35
            overlay_b = frame.copy()
            cv2.rectangle(overlay_b, (0, inst_bar_y), (w, h), (15, 15, 20), -1)
            cv2.addWeighted(overlay_b, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, instructions, (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 220, 220), 1, cv2.LINE_AA)

    @staticmethod
    def draw_radial_progress(frame, center, progress, radius=32):
        """
        Draws an animated circular progress dial around the cursor/finger during dwell-time.
        """
        if progress <= 0:
            return

        cx, cy = int(center[0]), int(center[1])

        # Background track
        cv2.circle(frame, (cx, cy), radius, (80, 80, 80), 2, lineType=cv2.LINE_AA)

        # Arc calculation: -90 degrees is top
        end_angle = -90 + int(progress * 360)

        # Dynamic color: changes from yellow to green as it fills
        g = int(min(255, progress * 255))
        r = int(max(0, (1.0 - progress) * 255))
        b = 50
        fill_color = (b, g, r)

        cv2.ellipse(frame, (cx, cy), (radius, radius), 0, -90, end_angle, fill_color, 4, lineType=cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, fill_color, -1, lineType=cv2.LINE_AA)

    @classmethod
    def draw_palette_menu(cls, frame, item_pos):
        """
        Renders a floating horizontal swatch palette right above the selected furniture item.
        Returns list of bounding buttons: [{'name', 'bgr', 'bbox': (x1, y1, x2, y2), 'action'}]
        """
        h, w = frame.shape[:2]
        ix, iy = int(item_pos[0]), int(item_pos[1])

        btn_size = 46
        gap = 14
        total_w = len(cls.PALETTE) * (btn_size + gap) - gap

        start_x = max(20, min(w - total_w - 20, ix - total_w // 2))
        start_y = max(60, iy - 160)

        # Menu background banner
        pad = 12
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (start_x - pad, start_y - pad - 20),
            (start_x + total_w + pad, start_y + btn_size + pad),
            (25, 25, 30),
            -1
        )
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Border
        cv2.rectangle(
            frame,
            (start_x - pad, start_y - pad - 20),
            (start_x + total_w + pad, start_y + btn_size + pad),
            (0, 200, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "CUSTOMIZE COLOR & ROTATION",
            (start_x, start_y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 220, 255),
            1,
            cv2.LINE_AA
        )

        buttons = []
        for i, item in enumerate(cls.PALETTE):
            bx = start_x + i * (btn_size + gap)
            by = start_y

            # Button circle
            center = (bx + btn_size // 2, by + btn_size // 2)
            cv2.circle(frame, center, btn_size // 2, item["bgr"], -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, center, btn_size // 2, (255, 255, 255), 2, lineType=cv2.LINE_AA)

            # Icon text for actions
            if item.get("action") == "rotate":
                cv2.putText(frame, "ROT", (bx + 8, by + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            elif item.get("action") == "close":
                cv2.putText(frame, "X", (bx + 16, by + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            btn_data = item.copy()
            btn_data["bbox"] = (bx, by, bx + btn_size, by + btn_size)
            btn_data["center"] = center
            buttons.append(btn_data)

        return buttons
