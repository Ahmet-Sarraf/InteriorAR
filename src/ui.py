"""
UI Module
Handles modern AR HUD, 3D studio & 2D blueprint canvas generation, radial dwell-time progress animations,
interactive color/duplicate palette pop-ups, smart alignment laser guides, and two-hand steering HUD.
"""

import math
import cv2
import numpy as np


class UIOverlay:
    # Color palette & action options (BGR values)
    PALETTE = [
        {"name": "Royal Blue",   "bgr": (220, 110, 40),  "rgb_hex": "#286edc"},
        {"name": "Ruby Red",     "bgr": (45, 45, 215),   "rgb_hex": "#d72d2d"},
        {"name": "Forest Green", "bgr": (50, 160, 45),   "rgb_hex": "#2da032"},
        {"name": "Warm Beige",   "bgr": (175, 215, 235), "rgb_hex": "#ebd7af"},
        {"name": "Charcoal",     "bgr": (50, 50, 50),     "rgb_hex": "#323232"},
        {"name": "Dondur 45 deg", "bgr": (200, 180, 70),  "action": "rotate"},
        {"name": "Kopyala (+)",  "bgr": (150, 210, 55),  "action": "duplicate"},
        {"name": "Kapat",        "bgr": (80, 80, 100),   "action": "close"},
    ]

    VIEW_BTN_BBOX = (30, 100, 255, 136)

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
    def create_blueprint_canvas(w, h):
        """
        Generates a top-down 2D architectural blueprint / floor plan CAD canvas
        with metric grid lines, room walls perimeter, and scale markers.
        """
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (36, 26, 18)  # Deep architectural blueprint navy-slate (BGR)

        # Minor grid (every 25px = 15cm)
        minor_col = (46, 35, 25)
        for x in range(0, w, 25):
            cv2.line(canvas, (x, 0), (x, h), minor_col, 1)
        for y in range(0, h, 25):
            cv2.line(canvas, (0, y), (w, y), minor_col, 1)

        # Major grid (every 100px = 60cm)
        major_col = (68, 52, 36)
        for x in range(0, w, 100):
            cv2.line(canvas, (x, 0), (x, h), major_col, 1)
        for y in range(0, h, 100):
            cv2.line(canvas, (0, y), (w, y), major_col, 1)

        # Architectural room perimeter boundary (starts below top-left controls)
        rx1, ry1, rx2, ry2 = 160, 152, w - 160, h - 55
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (130, 110, 75), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (rx1 - 5, ry1 - 5), (rx2 + 5, ry2 + 5), (85, 70, 48), 1, cv2.LINE_AA)

        # Dimension labels along top & right walls
        room_w_m = round((rx2 - rx1) * 0.6 / 100.0, 1)
        room_h_m = round((ry2 - ry1) * 0.6 / 100.0, 1)
        cv2.putText(canvas, f"ODA GENISLIGI: {room_w_m}m", (w // 2 - 75, ry1 - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 150, 110), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{room_h_m}m", (rx2 + 12, (ry1 + ry2) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 150, 110), 1, cv2.LINE_AA)

        # Center axis crosshairs
        cx, cy = w // 2, (ry1 + ry2) // 2
        cv2.line(canvas, (cx, ry1), (cx, ry2), (62, 50, 35), 1, cv2.LINE_AA)
        cv2.line(canvas, (rx1, cy), (rx2, cy), (62, 50, 35), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (cx, cy), (0, 210, 240), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

        return canvas

    @classmethod
    def draw_view_toggle_button(cls, frame, top_down_mode, cursor_pos=None):
        """
        Draws an interactive button in the top-left HUD area to switch between
        3D Isometric Studio and 2D Top-Down Floor Plan (Kat Plani).
        """
        btns, hovered = cls.draw_top_toolbar(frame, top_down_mode, cursor_pos=cursor_pos)
        return hovered is not None and hovered["id"] == "view_toggle"

    @classmethod
    def draw_top_toolbar(cls, frame, top_down_mode, cursor_pos=None, active_preset=None, can_undo=False, room=None, ar_camera_mode=False):
        """
        Draws the interactive top toolbar for switching 3D/2D view, Live AR Camera mode (A),
        Virtual Room Builder (Zemin, Duvar, Boyut), loading Room Templates, Undo (Z), Save (S), Load (L), and Snapshot (F).
        Returns (buttons_list, hovered_button_dict_or_None).
        """
        y1, y2 = 98, 130
        curr_x = 24
        gap = 5

        items_spec = [
            {
                "id": "view_toggle",
                "label": "2B PLAN (P)" if top_down_mode else "3B STUDIO (P)",
                "active": top_down_mode and not ar_camera_mode,
                "accent": (0, 255, 160) if top_down_mode else (0, 225, 255)
            },
            {
                "id": "ar_toggle",
                "label": "CANLI AR (A)",
                "active": ar_camera_mode,
                "accent": (0, 255, 200)
            },
            {"id": "room_floor",   "label": "ZEMIN (O)",  "active": False, "accent": (230, 185, 90)},
            {"id": "room_wall",    "label": "DUVAR (U)",  "active": False, "accent": (140, 215, 180)},
            {"id": "room_size",    "label": "BOYUT (B)",  "active": False, "accent": (160, 190, 255)},
            {"id": "preset_salon", "label": "1: SALON",   "active": (active_preset == "salon"), "accent": (255, 200, 60)},
            {"id": "preset_ofis",  "label": "2: OFIS",    "active": (active_preset == "ofis"),  "accent": (255, 200, 60)},
            {"id": "preset_yatak", "label": "3: YATAK",   "active": (active_preset == "yatak"), "accent": (255, 200, 60)},
            {"id": "clear_room",   "label": "0: BOS",     "active": False,                      "accent": (140, 150, 255)},
            {"id": "undo",         "label": "GERI (Z)",   "active": False,                      "accent": (0, 230, 255) if can_undo else (90, 95, 105)},
            {"id": "save",         "label": "KAYDET (S)", "active": False,                      "accent": (80, 240, 140)},
            {"id": "load",         "label": "YUKLE (L)",  "active": False,                      "accent": (80, 220, 255)},
            {"id": "snapshot",     "label": "FOTO (F)",   "active": False,                      "accent": (230, 140, 255)},
        ]

        overlay = frame.copy()
        buttons = []
        hovered_btn = None

        for spec in items_spec:
            lbl = spec["label"]
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            bw = tw + 14
            x1, x2 = curr_x, curr_x + bw

            is_hov = False
            if cursor_pos is not None:
                cx, cy = cursor_pos
                is_hov = (x1 <= cx <= x2 and y1 <= cy <= y2)

            if spec["active"]:
                bg_col = (48, 95, 28) if not is_hov else (62, 125, 36)
            elif is_hov:
                bg_col = (45, 52, 68)
            else:
                bg_col = (22, 25, 32)

            cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_col, -1)

            btn_info = {
                "id": spec["id"],
                "label": lbl,
                "bbox": (x1, y1, x2, y2),
                "accent": spec["accent"],
                "active": spec["active"],
                "hovered": is_hov
            }
            buttons.append(btn_info)
            if is_hov:
                hovered_btn = btn_info

            curr_x = x2 + gap

        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

        for b in buttons:
            x1, y1, x2, y2 = b["bbox"]
            border_col = b["accent"] if (b["active"] or b["hovered"]) else (70, 76, 90)
            thickness = 2 if b["hovered"] else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, thickness, cv2.LINE_AA)
            txt_col = (255, 255, 255) if (b["active"] or b["hovered"]) else (205, 210, 220)
            cv2.putText(frame, b["label"], (x1 + 7, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, txt_col, 1, cv2.LINE_AA)

        return buttons, hovered_btn

    @staticmethod
    def draw_alignment_guides(frame, guides):
        """
        Draws smart magnetic alignment laser lines when a dragged furniture item
        aligns horizontally or vertically with another item or room center.
        """
        if not guides:
            return

        h, w = frame.shape[:2]
        overlay = frame.copy()
        for g in guides:
            g_type = g["type"]
            coord = int(g["coord"])
            pt_from = (int(g["from"][0]), int(g["from"][1]))
            pt_to = (int(g["to"][0]), int(g["to"][1]))
            col = (255, 230, 0) if g.get("is_center") else (255, 100, 255)

            if g_type == "vertical":
                cv2.line(overlay, (coord, 95), (coord, h - 40), col, 1, cv2.LINE_AA)
                cv2.line(frame, pt_from, pt_to, col, 2, cv2.LINE_AA)
            elif g_type == "horizontal":
                cv2.line(overlay, (120, coord), (w - 120, coord), col, 1, cv2.LINE_AA)
                cv2.line(frame, pt_from, pt_to, col, 2, cv2.LINE_AA)

            mid_x = (pt_from[0] + pt_to[0]) // 2
            mid_y = (pt_from[1] + pt_to[1]) // 2
            label = g.get("label", "HIZALI")
            cv2.rectangle(frame, (mid_x - 28, mid_y - 10), (mid_x + 28, mid_y + 8), (18, 20, 28), -1)
            cv2.putText(frame, label, (mid_x - 22, mid_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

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
            "MOBILYA RENK, DONDURME & KOPYALAMA MENUSU",
            (start_x, start_y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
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
            elif item.get("action") == "duplicate":
                cv2.putText(frame, "+KOPYA", (bx + 2, by + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1, cv2.LINE_AA)
            elif item.get("action") == "close":
                cv2.putText(frame, "X", (bx + 16, by + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            btn_data = item.copy()
            btn_data["bbox"] = (bx, by, bx + btn_size, by + btn_size)
            btn_data["center"] = center
            buttons.append(btn_data)

        return buttons

    @classmethod
    def draw_two_hand_scaler(cls, frame, pt1, pt2, scale_val, rot_y=None):
        """
        Draws a futuristic holographic HUD line, steering compass wheel, and measurements
        between two hands during simultaneous two-hand pinch scaling & 360° rotation.
        """
        if pt1 is None or pt2 is None:
            return

        x1, y1 = int(pt1[0]), int(pt1[1])
        x2, y2 = int(pt2[0]), int(pt2[1])

        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2

        # Glowing connection line & steering compass ring
        overlay = frame.copy()
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 240, 255), 4, lineType=cv2.LINE_AA)
        compass_r = 38
        cv2.circle(overlay, (mid_x, mid_y), compass_r, (0, 215, 255), 2, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2, lineType=cv2.LINE_AA)

        # Draw steering angle arc and tick marks on the compass wheel
        if rot_y is not None:
            deg = int(rot_y) % 360
            cv2.ellipse(frame, (mid_x, mid_y), (compass_r, compass_r), 0, -90, -90 + deg, (0, 255, 160), 3, lineType=cv2.LINE_AA)
            for tick_deg in range(0, 360, 45):
                rad = math.radians(tick_deg)
                tx1 = int(mid_x + math.cos(rad) * (compass_r - 5))
                ty1 = int(mid_y + math.sin(rad) * (compass_r - 5))
                tx2 = int(mid_x + math.cos(rad) * (compass_r + 3))
                ty2 = int(mid_y + math.sin(rad) * (compass_r + 3))
                cv2.line(frame, (tx1, ty1), (tx2, ty2), (180, 240, 255), 1, lineType=cv2.LINE_AA)

        # Concentric rings on pinch points
        for (x, y) in [(x1, y1), (x2, y2)]:
            cv2.circle(frame, (x, y), 14, (0, 230, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (x, y), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        # Center measurement badge (Scale + Rotation Angle)
        pct = int((scale_val / 135.0) * 100)
        if rot_y is not None:
            badge_text = f"OLCEK: %{pct}  |  ACI: {int(rot_y) % 360} deg"
        else:
            badge_text = f"OLCEK: %{pct} ({int(scale_val)})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.44
        thickness = 1
        (tw, th), _ = cv2.getTextSize(badge_text, font, font_scale, thickness)

        bw = tw + 20
        bh = th + 14
        bx1 = mid_x - bw // 2
        by1 = mid_y - compass_r - bh - 10
        bx2 = bx1 + bw
        by2 = by1 + bh

        # Semi-transparent dark pill background
        sub = frame.copy()
        cv2.rectangle(sub, (bx1, by1), (bx2, by2), (20, 22, 28), -1)
        cv2.addWeighted(sub, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 230, 255), 1, lineType=cv2.LINE_AA)

        tx = bx1 + 10
        ty = by1 + th + 6
        cv2.putText(frame, badge_text, (tx, ty), font, font_scale, (0, 245, 255), thickness, lineType=cv2.LINE_AA)

    @classmethod
    def draw_left_hand_controller(cls, frame, left_pt, is_active, item_pos=None, scale_val=135.0, rot_y=215.0, item_name=""):
        """
        Draws the dedicated Left-Hand Scale (Up/Down) & 360° Rotation (Left/Right) Controller HUD.
        Completely independent of the Right-Hand cursor so bimanual control is clear and ergonomic.
        """
        if left_pt is None:
            return

        lx, ly = int(left_pt[0]), int(left_pt[1])
        h, w = frame.shape[:2]

        if not is_active:
            # Draw target link line to currently selected furniture item so user sees which item is targeted
            if item_pos is not None:
                ix, iy = int(item_pos[0]), int(item_pos[1])
                overlay_idle = frame.copy()
                cv2.line(overlay_idle, (lx, ly), (ix, iy), (200, 120, 255), 1, lineType=cv2.LINE_AA)
                cv2.circle(overlay_idle, (ix, iy), 22, (200, 120, 255), 2, lineType=cv2.LINE_AA)
                cv2.addWeighted(overlay_idle, 0.45, frame, 0.55, 0, frame)

            # Standby selector reticle for Left Hand
            cv2.circle(frame, (lx, ly), 16, (210, 130, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (lx, ly), 5, (0, 255, 180), -1, lineType=cv2.LINE_AA)
            lbl = f"SOL EL HEDEF: {item_name} (1. Cimdik: Sec & Boyut/Yon Ayarla)"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            bx = max(10, min(w - tw - 16, lx - tw // 2))
            by = max(58, ly - 24)
            cv2.rectangle(frame, (bx - 5, by - th - 4), (bx + tw + 5, by + 4), (24, 18, 34), -1)
            cv2.putText(frame, lbl, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (225, 180, 255), 1, lineType=cv2.LINE_AA)
            return

        # Active Left-Hand Pinch Controller: Draw link to target furniture item + Depth/Rotation Dial
        overlay = frame.copy()
        compass_r = 42

        if item_pos is not None:
            ix, iy = int(item_pos[0]), int(item_pos[1])
            cv2.line(overlay, (lx, ly), (ix, iy), (210, 120, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(overlay, (ix, iy), 26, (0, 255, 180), 2, lineType=cv2.LINE_AA)

        cv2.circle(overlay, (lx, ly), compass_r, (28, 22, 38), -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Outer compass ring & active rotation arc
        cv2.circle(frame, (lx, ly), compass_r, (210, 130, 255), 2, lineType=cv2.LINE_AA)
        deg = int(rot_y) % 360
        cv2.ellipse(frame, (lx, ly), (compass_r, compass_r), 0, -90, -90 + deg, (0, 255, 170), 3, lineType=cv2.LINE_AA)

        # Concentric depth pulse ring (visualizes forward/backward camera depth scaling)
        depth_r = int(max(12, min(compass_r - 6, (scale_val / 350.0) * (compass_r - 4))))
        cv2.circle(frame, (lx, ly), depth_r, (0, 255, 180), 1, lineType=cv2.LINE_AA)

        # Left/Right arrows for 360 Rotation
        cv2.arrowedLine(frame, (lx - 12, ly), (lx - compass_r + 6, ly), (0, 225, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(frame, (lx + 12, ly), (lx + compass_r - 6, ly), (0, 225, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(frame, (lx, ly), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        # Axis guide labels around dial
        cv2.putText(frame, "YAKLAS: BUYUT (+)", (lx - 48, ly - compass_r - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 180), 1, lineType=cv2.LINE_AA)
        cv2.putText(frame, "UZAKLAS: KUCULT (-)", (lx - 52, ly + compass_r + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 180), 1, lineType=cv2.LINE_AA)
        cv2.putText(frame, "[SAG/SOL: DONDUR]", (lx + compass_r + 8, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 225, 255), 1, lineType=cv2.LINE_AA)

        # Top measurement pill badge
        pct = int((scale_val / 135.0) * 100)
        badge_text = f"SOL EL [{item_name}]  OLCEK: %{pct} | YON: {deg} deg  (2. Cimdik: Sabitle)"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(badge_text, font, 0.40, 1)
        bw, bh = tw + 18, th + 12
        bx1 = max(10, min(w - bw - 10, lx - bw // 2))
        by1 = max(55, ly - compass_r - bh - 22)
        bx2, by2 = bx1 + bw, by1 + bh

        sub = frame.copy()
        cv2.rectangle(sub, (bx1, by1), (bx2, by2), (24, 18, 34), -1)
        cv2.addWeighted(sub, 0.90, frame, 0.10, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (210, 130, 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(frame, badge_text, (bx1 + 9, by1 + th + 4), font, 0.40, (245, 230, 255), 1, lineType=cv2.LINE_AA)
