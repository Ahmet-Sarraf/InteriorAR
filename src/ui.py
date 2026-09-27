"""
UI Module
Handles modern AR HUD, studio canvas generation, radial dwell-time progress animations,
interactive color palette pop-ups, and top-docked status feedback banners.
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
    def create_studio_canvas(w, h):
        """
        Generates a clean architectural CAD/design studio canvas
        with a subtle 3D perspective floor grid.
        """
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # Gradient background from deep slate to charcoal
        for y in range(h):
            ratio = y / h
            b = int(24 + ratio * 12)
            g = int(26 + ratio * 13)
            r = int(32 + ratio * 14)
            canvas[y, :] = (b, g, r)

        # Perspective floor grid in lower half
        horizon_y = int(h * 0.44)
        grid_color = (46, 50, 60)
        accent_grid = (68, 76, 92)

        # Horizontal perspective grid lines
        for i in range(12):
            t = (i / 11) ** 1.75
            gy = int(horizon_y + t * (h - horizon_y))
            col = accent_grid if i % 3 == 0 else grid_color
            cv2.line(canvas, (0, gy), (w, gy), col, 1, cv2.LINE_AA)

        # Perspective radiating depth lines
        center_x = w // 2
        for offset in range(-w, w * 2, 70):
            pt_horizon = (int(center_x + (offset - center_x) * 0.18), horizon_y)
            pt_bottom = (offset, h)
            cv2.line(canvas, pt_horizon, pt_bottom, grid_color, 1, cv2.LINE_AA)

        # Floor center anchor crosshair
        anchor_y = int(h * 0.68)
        cv2.drawMarker(canvas, (center_x, anchor_y), (80, 200, 230), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

        return canvas

    @staticmethod
    def draw_hud(frame, fps, mode_text, instructions=None):
        """Draws top status bar with glassmorphism aesthetic."""
        h, w = frame.shape[:2]

        bar_height = 46
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_height), (18, 20, 25), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Accent line
        cv2.line(frame, (0, bar_height), (w, bar_height), (0, 215, 255), 2)

        # Title & Mode
        cv2.putText(frame, "InteriorAR Studio", (16, 30), cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"|  Mod: {mode_text}", (235, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 200), 2, cv2.LINE_AA)

        # FPS indicator
        fps_text = f"{int(fps)} FPS"
        cv2.putText(frame, fps_text, (w - 105, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 120), 2, cv2.LINE_AA)

    @staticmethod
    def draw_status_banner(frame, message, status_type="INFO"):
        """
        Draws feedback banner docked at the TOP of the screen (under HUD)
        so it is perfectly visible in fullscreen and never collides with the drawer.
        """
        h, w = frame.shape[:2]
        banner_h = 36
        by = 54  # Top position right under HUD
        bx1 = 30
        bx2 = w - 220  # Leave room on the right for PIP camera

        overlay = frame.copy()
        if status_type == "HOLDING":
            bg_col = (16, 38, 44)
            border_col = (0, 230, 255)
        elif status_type == "SUCCESS":
            bg_col = (14, 40, 22)
            border_col = (0, 255, 120)
        elif status_type == "WARNING":
            bg_col = (15, 25, 55)
            border_col = (0, 180, 255)
        else:
            bg_col = (20, 22, 28)
            border_col = (75, 80, 95)

        cv2.rectangle(overlay, (bx1, by), (bx2, by + banner_h), bg_col, -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (bx1, by), (bx2, by + banner_h), border_col, 1, cv2.LINE_AA)

        cv2.putText(frame, message, (bx1 + 16, by + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 245), 1, cv2.LINE_AA)

    @staticmethod
    def draw_pip_camera(frame, camera_feed, pos=(20, 60), size=(180, 115)):
        """Draws small Picture-In-Picture camera monitor with cyan HUD border."""
        if camera_feed is None:
            return
        x, y = pos
        pw, ph = size
        h, w = frame.shape[:2]
        if y + ph > h or x + pw > w:
            return

        pip_small = cv2.resize(camera_feed, (pw, ph))
        frame[y:y+ph, x:x+pw] = pip_small
        cv2.rectangle(frame, (x, y), (x + pw, y + ph), (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "CANLI KAMERA (V: Gizle)", (x + 8, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 215, 255), 1, cv2.LINE_AA)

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
        start_y = max(100, iy - 160)

        # Menu background banner
        pad = 12
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (start_x - pad, start_y - pad - 20),
            (start_x + total_w + pad, start_y + btn_size + pad),
            (22, 24, 30),
            -1
        )
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

        # Border
        cv2.rectangle(
            frame,
            (start_x - pad, start_y - pad - 20),
            (start_x + total_w + pad, start_y + btn_size + pad),
            (0, 215, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "MOBILYA RENK & DONDURME MENUSU",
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

            center = (bx + btn_size // 2, by + btn_size // 2)
            cv2.circle(frame, center, btn_size // 2, item["bgr"], -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, center, btn_size // 2, (255, 255, 255), 2, lineType=cv2.LINE_AA)

            if item.get("action") == "rotate":
                cv2.putText(frame, "ROT", (bx + 8, by + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            elif item.get("action") == "close":
                cv2.putText(frame, "X", (bx + 16, by + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            btn_data = item.copy()
            btn_data["bbox"] = (bx, by, bx + btn_size, by + btn_size)
            btn_data["center"] = center
            buttons.append(btn_data)

        return buttons

    @classmethod
    def draw_two_hand_scaler(cls, frame, pt1, pt2, scale_val):
        """
        Draws a futuristic holographic HUD line and measurements between two hands
        during two-hand pinch scaling.
        """
        if pt1 is None or pt2 is None:
            return

        x1, y1 = int(pt1[0]), int(pt1[1])
        x2, y2 = int(pt2[0]), int(pt2[1])

        # Glowing connection line
        overlay = frame.copy()
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 240, 255), 4, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2, lineType=cv2.LINE_AA)

        # Concentric rings on pinch points
        for (x, y) in [(x1, y1), (x2, y2)]:
            cv2.circle(frame, (x, y), 14, (0, 230, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (x, y), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        # Center measurement badge
        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2

        pct = int((scale_val / 200.0) * 100)
        badge_text = f"OLCUK: %{pct} ({int(scale_val)})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.44
        thickness = 1
        (tw, th), _ = cv2.getTextSize(badge_text, font, font_scale, thickness)

        bw = tw + 20
        bh = th + 14
        bx1 = mid_x - bw // 2
        by1 = mid_y - bh // 2 - 12
        bx2 = bx1 + bw
        by2 = by1 + bh

        # Semi-transparent dark pill background
        sub = frame.copy()
        cv2.rectangle(sub, (bx1, by1), (bx2, by2), (20, 22, 28), -1)
        cv2.addWeighted(sub, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 230, 255), 1, lineType=cv2.LINE_AA)

        tx = bx1 + 10
        ty = by1 + th + 6
        cv2.putText(frame, badge_text, (tx, ty), font, font_scale, (0, 240, 255), thickness, lineType=cv2.LINE_AA)

