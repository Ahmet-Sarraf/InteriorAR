"""Üst araç çubuğu ve AR kalibrasyon kontrolleri."""

import cv2
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size

class ToolbarOverlay:
    @classmethod
    def draw_top_toolbar(
        cls,
        frame,
        top_down_mode,
        cursor_pos=None,
        active_preset=None,
        can_undo=False,
        can_redo=False,
        room=None,
        ar_camera_mode=False,
        active_slot=1,
        show_pip_camera=True,
    ):
        """
        Görünüm, Canlı AR, Oda ayarları, Şablonlar, Geri/İleri Al ve Kayıt araçlarını içeren
        üst araç çubuğunu PiP kamerayla çakışmayacak şekilde çizer.
        Dönüş: (buton_listesi, üzerindeki_buton_veya_None).
        """
        _, fw = frame.shape[:2]
        y1, y2 = 98, 130
        start_x = 18
        max_right = (fw - 208) if (show_pip_camera and not ar_camera_mode) else (fw - 18)

        items_spec = cls._toolbar_specs(top_down_mode, ar_camera_mode, active_preset, can_undo, can_redo, active_slot)
        available_width = max(320, max_right - start_x)
        font_scale, pad_x, gap, widths = cls._fit_toolbar(items_spec, available_width)
        buttons, hovered_btn = cls._draw_toolbar_backgrounds(
            frame, items_spec, widths, cursor_pos, start_x, max_right, y1, y2 - y1, pad_x, gap
        )
        cls._draw_toolbar_labels(frame, buttons, pad_x, font_scale)
        return buttons, hovered_btn

    @staticmethod
    def _toolbar_specs(top_down_mode, ar_camera_mode, active_preset, can_undo, can_redo, active_slot):
        return [
            {
                "id": "view_toggle",
                "label": "2B PLAN (P)" if top_down_mode else "3B STÜDYO (P)",
                "active": top_down_mode and not ar_camera_mode,
                "accent": (0, 255, 160) if top_down_mode else (0, 225, 255)
            },
            {
                "id": "ar_toggle",
                "label": "CANLI AR (A)",
                "active": ar_camera_mode,
                "accent": (0, 255, 200)
            },
            {"id": "room_floor",   "label": "ZEMİN (O)",  "active": False, "accent": (230, 185, 90)},
            {"id": "room_wall",    "label": "DUVAR (U)",  "active": False, "accent": (140, 215, 180)},
            {"id": "room_size",    "label": "BOYUT (B)",  "active": False, "accent": (160, 190, 255)},
            {"id": "rotate_room",  "label": "ODA 90° (G)", "active": False, "accent": (110, 230, 255)},
            {"id": "preset_salon", "label": "1: SALON",   "active": (active_preset == "salon"), "accent": (255, 200, 60)},
            {"id": "preset_ofis",  "label": "2: OFİS",    "active": (active_preset == "ofis"),  "accent": (255, 200, 60)},
            {"id": "preset_yatak", "label": "3: YATAK",   "active": (active_preset == "yatak"), "accent": (255, 200, 60)},
            {"id": "delete_item",  "label": "SİL (X)",    "active": False,                      "accent": (70, 70, 255)},
            {"id": "clear_room",   "label": "0: BOŞ",     "active": False,                      "accent": (140, 150, 255)},
            {"id": "undo",         "label": "GERİ (Z)",   "active": False,                      "accent": (0, 230, 255) if can_undo else (90, 95, 105)},
            {"id": "redo",         "label": "İLERİ (Y)",  "active": False,                      "accent": (0, 230, 255) if can_redo else (90, 95, 105)},
            {"id": "cycle_slot",   "label": f"SLOT {active_slot}", "active": False,             "accent": (255, 215, 100)},
            {"id": "save",         "label": "KAYDET (S)", "active": False,                      "accent": (80, 240, 140)},
            {"id": "load",         "label": "YÜKLE (L)",  "active": False,                      "accent": (80, 220, 255)},
            {"id": "snapshot",     "label": "FOTO (F)",   "active": False,                      "accent": (230, 140, 255)},
            {"id": "export_bom",   "label": "LİSTE (M)",  "active": False,                      "accent": (110, 255, 210)},
        ]

    @staticmethod
    def _fit_toolbar(items_spec, avail_w):
        font_scale, pad_x, gap = 0.33, 6, 4
        widths = [get_text_size(spec["label"], font_scale, 1)[0][0] for spec in items_spec]
        total_w = sum(w_ + pad_x * 2 for w_ in widths) + gap * (len(items_spec) - 1)

        if total_w > avail_w:
            for cand_scale, cand_pad, cand_gap in ((0.31, 4, 3), (0.30, 3, 2)):
                font_scale, pad_x, gap = cand_scale, cand_pad, cand_gap
                widths = [get_text_size(spec["label"], font_scale, 1)[0][0] for spec in items_spec]
                total_w = sum(w_ + pad_x * 2 for w_ in widths) + gap * (len(items_spec) - 1)
                if total_w <= avail_w:
                    break
        return font_scale, pad_x, gap, widths

    @staticmethod
    def _draw_toolbar_backgrounds(frame, items_spec, widths, cursor_pos, start_x, max_right, y1, row_h, pad_x, gap):
        curr_x = start_x
        curr_y = y1
        buttons = []
        hovered_btn = None

        for spec, tw in zip(items_spec, widths):
            bw = tw + pad_x * 2
            if curr_x > start_x and curr_x + bw > max_right:
                curr_x = start_x
                curr_y += row_h + 4
            x1, x2 = curr_x, curr_x + bw
            by1, by2 = curr_y, curr_y + row_h

            is_hov = False
            if cursor_pos is not None:
                cx, cy = cursor_pos
                is_hov = (x1 <= cx <= x2 and by1 <= cy <= by2)

            if spec["active"]:
                bg_col = (48, 95, 28) if not is_hov else (62, 125, 36)
            elif is_hov:
                bg_col = (45, 52, 68)
            else:
                bg_col = (22, 25, 32)

            blend_rect(frame, x1, by1, x2, by2, bg_col, 0.88)

            btn_info = {
                "id": spec["id"],
                "label": spec["label"],
                "bbox": (x1, by1, x2, by2),
                "accent": spec["accent"],
                "active": spec["active"],
                "hovered": is_hov
            }
            buttons.append(btn_info)
            if is_hov:
                hovered_btn = btn_info

            curr_x = x2 + gap
        return buttons, hovered_btn

    @staticmethod
    def _draw_toolbar_labels(frame, buttons, pad_x, font_scale):
        for b in buttons:
            x1, y1, x2, y2 = b["bbox"]
            border_col = b["accent"] if (b["active"] or b["hovered"]) else (70, 76, 90)
            thickness = 2 if b["hovered"] else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, thickness, cv2.LINE_AA)
            txt_col = (255, 255, 255) if (b["active"] or b["hovered"]) else (205, 210, 220)
            put_text(frame, b["label"], (x1 + pad_x, y1 + 20), font_scale, txt_col, 1)

    @classmethod
    def draw_ar_calibration_bar(cls, frame, room, cursor_pos=None, edge_overlay=False, picking_homography=False):
        """Canlı AR modunda eğim, yükseklik, Canny+Hough kenar ve 4-nokta homografi çubuğunu çizer."""
        specs = [
            ("ar_pitch_down",  "EĞİM - ([)", False),
            ("ar_pitch_up",    "EĞİM + (])", False),
            ("ar_height_up",   "YÜKSEL (W)", False),
            ("ar_height_dn",   "ALÇAL (N)",  False),
            ("ar_edges",       "KENAR (T)",  edge_overlay),
            ("ar_homography",  "4-NOKTA",    picking_homography or (room is not None and room._ar_H is not None)),
            ("ar_reset",       "SIFIRLA",    False),
        ]
        bx = 18
        by1, by2 = 138, 166
        buttons = []
        hovered = None

        for act_id, lbl, is_active in specs:
            (tw, _), _ = get_text_size(lbl, 0.32, 1)
            bw = tw + 14
            bx2 = bx + bw
            is_hov = False
            if cursor_pos is not None:
                cx, cy = cursor_pos
                is_hov = (bx <= cx <= bx2 and by1 <= cy <= by2)
            bg = (28, 92, 66) if is_active else ((24, 72, 82) if is_hov else (18, 32, 40))
            bdr = (0, 255, 180) if is_active else ((0, 255, 210) if is_hov else (0, 175, 200))
            blend_rect(frame, bx, by1, bx2, by2, bg, 0.88)
            cv2.rectangle(frame, (bx, by1), (bx2, by2), bdr, 2 if is_hov else 1, lineType=cv2.LINE_AA)
            put_text(frame, lbl, (bx + 7, by1 + 19), 0.32, (230, 255, 255), 1)
            info = {"id": act_id, "label": lbl, "bbox": (bx, by1, bx2, by2)}
            buttons.append(info)
            if is_hov:
                hovered = info
            bx = bx2 + 5

        return buttons, hovered
