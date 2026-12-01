"""
Kullanıcı Arayüzü (UI / HUD) Modülü
Üst bilgi çubuğunu, durum bandını, etkileşimli araç çubuğunu, mobilya renk/aksiyon paletini,
hizalama lazerlerini, kapı/pencere uyarı bölgelerini, sol el kadranını ve PiP kamerayı çizer.
"""

import math
import cv2
import numpy as np
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size


class UIOverlay:
    """Tüm ekran üstü (HUD) arayüz bileşenlerini çizen yardımcı sınıf."""

    # Renk paleti ve eylem seçenekleri (BGR değerleri)
    PALETTE = [
        {"name": "Kraliyet Mavisi", "bgr": (220, 110, 40),  "rgb_hex": "#286edc"},
        {"name": "Yakut Kırmızısı", "bgr": (45, 45, 215),   "rgb_hex": "#d72d2d"},
        {"name": "Orman Yeşili",    "bgr": (50, 160, 45),   "rgb_hex": "#2da032"},
        {"name": "Sıcak Bej",       "bgr": (175, 215, 235), "rgb_hex": "#ebd7af"},
        {"name": "Antrasit Gri",    "bgr": (50, 50, 50),    "rgb_hex": "#323232"},
        {"name": "Orijinal Renk",   "bgr": (175, 182, 192), "action": "reset_color"},
        {"name": "Döndür 45°",      "bgr": (200, 180, 70),  "action": "rotate"},
        {"name": "Kopyala (+)",     "bgr": (150, 210, 55),  "action": "duplicate"},
        {"name": "Duvara As",       "bgr": (215, 165, 65),  "action": "toggle_wall"},
        {"name": "Kilitle/Aç",      "bgr": (60, 145, 220),  "action": "toggle_lock"},
        {"name": "Eşyayı Sil",      "bgr": (40, 40, 220),   "action": "delete"},
        {"name": "Kapat",           "bgr": (80, 80, 100),   "action": "close"},
    ]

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

        items_spec = [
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

        # PiP kamera önizlemesiyle çakışmaması için sığan yazı ölçeği ve boşlukları seç
        avail_w = max(320, max_right - start_x)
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

        curr_x = start_x
        curr_y = y1
        row_h = y2 - y1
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

        for b in buttons:
            x1, y1, x2, y2 = b["bbox"]
            border_col = b["accent"] if (b["active"] or b["hovered"]) else (70, 76, 90)
            thickness = 2 if b["hovered"] else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, thickness, cv2.LINE_AA)
            txt_col = (255, 255, 255) if (b["active"] or b["hovered"]) else (205, 210, 220)
            put_text(frame, b["label"], (x1 + pad_x, y1 + 20), font_scale, txt_col, 1)

        return buttons, hovered_btn

    @staticmethod
    def draw_alignment_guides(frame, guides):
        """Taşınan eşya duvarlarla, merkezle veya diğer eşyalarla hizalandığında lazer kılavuz çizgilerini çizer."""
        if not guides:
            return

        h, w = frame.shape[:2]
        overlay_lines = []
        fg_items = []

        for g in guides:
            g_type = g["type"]
            coord = int(g.get("coord", 0))
            pt_from = (int(g["from"][0]), int(g["from"][1]))
            pt_to = (int(g["to"][0]), int(g["to"][1]))
            col = (255, 230, 0) if g.get("is_center") else (255, 100, 255)

            if g_type == "vertical":
                overlay_lines.append(((coord, 95), (coord, h - 40), col, 1))
            elif g_type == "horizontal":
                overlay_lines.append(((120, coord), (w - 120, coord), col, 1))
            elif g_type == "wall_3d":
                col = (0, 255, 190)
                overlay_lines.append((pt_from, pt_to, col, 3))
            elif g_type == "ruler":
                col = (80, 225, 255) if g.get("is_wall") else (255, 205, 90)
                overlay_lines.append((pt_from, pt_to, col, 2))

            fg_items.append((g_type, pt_from, pt_to, col, g.get("label", "HİZALI")))

        if overlay_lines:
            xs = [p[0] for p1, p2, _, _ in overlay_lines for p in (p1, p2)]
            ys = [p[1] for p1, p2, _, _ in overlay_lines for p in (p1, p2)]
            rx1, ry1 = max(0, min(xs) - 4), max(0, min(ys) - 4)
            rx2, ry2 = min(w, max(xs) + 5), min(h, max(ys) + 5)
            if rx2 > rx1 and ry2 > ry1:
                roi = frame[ry1:ry2, rx1:rx2]
                overlay_roi = roi.copy()
                for p1, p2, col, thick in overlay_lines:
                    cv2.line(
                        overlay_roi,
                        (p1[0] - rx1, p1[1] - ry1),
                        (p2[0] - rx1, p2[1] - ry1),
                        col,
                        thick,
                        cv2.LINE_AA,
                    )
                cv2.addWeighted(overlay_roi, 0.35, roi, 0.65, 0, roi)

        for g_type, pt_from, pt_to, col, label in fg_items:
            if g_type in ("vertical", "horizontal", "wall_3d"):
                cv2.line(frame, pt_from, pt_to, col, 2, cv2.LINE_AA)
            elif g_type == "ruler":
                cv2.circle(frame, pt_from, 3, col, -1, lineType=cv2.LINE_AA)
                cv2.circle(frame, pt_to, 3, col, -1, lineType=cv2.LINE_AA)

            mid_x = (pt_from[0] + pt_to[0]) // 2
            mid_y = (pt_from[1] + pt_to[1]) // 2
            (tw, th), _ = get_text_size(label, 0.33, 1)
            cv2.rectangle(frame, (mid_x - tw // 2 - 5, mid_y - th - 3), (mid_x + tw // 2 + 5, mid_y + 5), (18, 20, 28), -1)
            put_text(frame, label, (mid_x - tw // 2, mid_y + 2), 0.33, col, 1)

    @staticmethod
    def draw_architectural_zones(frame, room, scene_items, top_down_mode=False, ar_camera_mode=False):
        """Bir eşya kapı açılma alanını veya pencere önünü kapattığında zeminde uyarı bölgesini vurgular."""
        if room is None or ar_camera_mode:
            return
        warnings = {getattr(it, "obstruction_warning", None) for it in scene_items}
        block_door = "KAPI ÖNÜ ENGELLİ!" in warnings
        block_win = "PENCERE ÖNÜ ENGELLİ!" in warnings
        if not block_door and not block_win:
            return

        h, w = frame.shape[:2]
        zones = []
        if block_door:
            zones.append((room.get_door_uv_zone(), "KAPI AÇILMA ALANI"))
        if block_win:
            zones.append((room.get_window_uv_zone(), "PENCERE ÖNÜ"))

        zone_polys = []
        for z, label in zones:
            corners = [
                room.room_uv_to_screen(z["u_min"], z["v_min"], top_down_mode=top_down_mode, w=w, h=h),
                room.room_uv_to_screen(z["u_max"], z["v_min"], top_down_mode=top_down_mode, w=w, h=h),
                room.room_uv_to_screen(z["u_max"], z["v_max"], top_down_mode=top_down_mode, w=w, h=h),
                room.room_uv_to_screen(z["u_min"], z["v_max"], top_down_mode=top_down_mode, w=w, h=h),
            ]
            zone_polys.append((np.array(corners, dtype=np.int32), label))

        all_pts = np.vstack([pts for pts, _ in zone_polys])
        rx1 = max(0, int(np.min(all_pts[:, 0])) - 4)
        ry1 = max(0, int(np.min(all_pts[:, 1])) - 4)
        rx2 = min(w, int(np.max(all_pts[:, 0])) + 5)
        ry2 = min(h, int(np.max(all_pts[:, 1])) + 5)
        if rx2 > rx1 and ry2 > ry1:
            roi = frame[ry1:ry2, rx1:rx2]
            overlay_roi = roi.copy()
            offset = np.array([[rx1, ry1]], dtype=np.int32)
            for pts, _ in zone_polys:
                cv2.fillPoly(overlay_roi, [pts - offset], (20, 65, 220), lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay_roi, 0.28, roi, 0.72, 0, roi)

        for pts, label in zone_polys:
            cv2.polylines(frame, [pts], True, (40, 165, 255), 2, lineType=cv2.LINE_AA)
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            (tw, _), _ = get_text_size(label, 0.32, 1)
            put_text(frame, label, (cx - tw // 2, cy + 4), 0.32, (255, 230, 190), 1)

    @classmethod
    def draw_hud(cls, frame, fps, mode_text, instructions=None):
        """Yarı saydam cam görünümlü üst durum çubuğunu ve FPS sayacını çizer."""
        h, w = frame.shape[:2]

        bar_height = 46
        blend_rect(frame, 0, 0, w, bar_height, (18, 20, 25), 0.82)

        cv2.line(frame, (0, bar_height), (w, bar_height), (0, 215, 255), 2)

        put_text(frame, "InteriorAR Studio", (16, 31), 0.68, (255, 255, 255), 2)
        put_text(frame, f"|  Mod: {mode_text}", (240, 30), 0.52, (0, 255, 200), 2)

        fps_text = f"{int(fps)} FPS"
        put_text(frame, fps_text, (w - 105, 30), 0.56, (0, 255, 120), 2)

    @classmethod
    def draw_status_banner(cls, frame, message, status_type="INFO"):
        """Üst HUD çubuğunun hemen altına geri bildirim mesaj bandını çizer."""
        h, w = frame.shape[:2]
        banner_h = 36
        by = 54
        bx1 = 18
        bx2 = w - 210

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

        blend_rect(frame, bx1, by, bx2, by + banner_h, bg_col, 0.88)
        cv2.rectangle(frame, (bx1, by), (bx2, by + banner_h), border_col, 1, cv2.LINE_AA)

        put_text(frame, message, (bx1 + 14, by + 24), 0.45, (240, 240, 245), 1)

    @staticmethod
    def draw_pip_camera(frame, camera_feed, pos=(20, 60), size=(180, 115), clahe_active=False):
        """Sağ üst köşeye küçük resim-içinde-resim (PiP) canlı kamera önizlemesini çizer."""
        if camera_feed is None:
            return
        x, y = pos
        pw, ph = size
        h, w = frame.shape[:2]
        if y + ph > h or x + pw > w:
            return

        pip_small = cv2.resize(camera_feed, (pw, ph))
        frame[y:y+ph, x:x+pw] = pip_small
        cv2.rectangle(frame, (x, y), (x + pw, y + ph), (0, 255, 180) if clahe_active else (0, 215, 255), 1, cv2.LINE_AA)
        lbl = "KAMERA + CLAHE (E)" if clahe_active else "CANLI KAMERA (V: Gizle)"
        put_text(frame, lbl, (x + 8, y + 16), 0.33, (0, 255, 180) if clahe_active else (0, 215, 255), 1)

    @classmethod
    def draw_palette_menu(cls, frame, item_pos, is_locked=False, is_wall_item=False):
        """Seçili mobilya için renk, döndürme, kopyalama, kilitleme ve silme menüsünü çizer."""
        h, w = frame.shape[:2]
        ix, iy = int(item_pos[0]), int(item_pos[1])

        btn_size = 40
        gap = 10
        total_w = len(cls.PALETTE) * (btn_size + gap) - gap

        start_x = max(20, min(w - total_w - 20, ix - total_w // 2))
        # Paleti üst araç çubuğunun (y <= 130) altında tut; eşya yukarıdaysa altına aç
        if iy >= 326:
            start_y = iy - 160
        else:
            start_y = min(h - btn_size - 24, max(166, iy + 76))

        pad = 12
        blend_rect(
            frame,
            start_x - pad,
            start_y - pad - 20,
            start_x + total_w + pad,
            start_y + btn_size + pad,
            (22, 24, 30),
            0.88,
        )

        cv2.rectangle(
            frame,
            (start_x - pad, start_y - pad - 20),
            (start_x + total_w + pad, start_y + btn_size + pad),
            (0, 215, 255),
            1,
            cv2.LINE_AA
        )

        put_text(
            frame,
            "MOBİLYA RENK, DÖNDÜRME & KOPYALAMA MENÜSÜ",
            (start_x, start_y - 6),
            0.38,
            (0, 220, 255),
            1
        )

        buttons = []
        for i, item in enumerate(cls.PALETTE):
            bx = start_x + i * (btn_size + gap)
            by = start_y

            center = (bx + btn_size // 2, by + btn_size // 2)
            cv2.circle(frame, center, btn_size // 2, item["bgr"], -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, center, btn_size // 2, (255, 255, 255), 2, lineType=cv2.LINE_AA)

            if item.get("action") == "reset_color":
                put_text(frame, "ORJ", (bx + 8, by + 25), 0.34, (20, 25, 35), 2)
            elif item.get("action") == "rotate":
                put_text(frame, "45°", (bx + 9, by + 25), 0.35, (0, 0, 0), 2)
            elif item.get("action") == "duplicate":
                put_text(frame, "+KOPYA", (bx + 2, by + 24), 0.27, (0, 0, 0), 2)
            elif item.get("action") == "toggle_wall":
                lbl_w = "ZEMİN" if is_wall_item else "DUVAR"
                put_text(frame, lbl_w, (bx + 4, by + 25), 0.28, (0, 0, 0), 2)
            elif item.get("action") == "toggle_lock":
                lbl_l = "AÇ" if is_locked else "KİLİT"
                put_text(frame, lbl_l, (bx + (11 if is_locked else 6), by + 25), 0.31, (255, 255, 255), 2)
            elif item.get("action") == "delete":
                put_text(frame, "SİL", (bx + 10, by + 25), 0.35, (255, 255, 255), 2)
            elif item.get("action") == "close":
                put_text(frame, "X", (bx + 14, by + 26), 0.46, (255, 255, 255), 2)

            btn_data = item.copy()
            btn_data["bbox"] = (bx, by, bx + btn_size, by + btn_size)
            btn_data["center"] = center
            buttons.append(btn_data)

        return buttons

    @classmethod
    def draw_left_hand_controller(
        cls,
        frame,
        left_pt,
        is_active,
        item_pos=None,
        scale_val=135.0,
        rot_y=215.0,
        item_name="",
        active_axis=None,
        anchor_pt=None,
    ):
        """Sol el ile çapa tabanlı basılı tut-sürükle ölçekleme ve 360° döndürme kadranını çizer."""
        if left_pt is None:
            return

        lx, ly = int(left_pt[0]), int(left_pt[1])
        h, w = frame.shape[:2]

        if not is_active:
            if item_pos is not None:
                ix, iy = int(item_pos[0]), int(item_pos[1])
                pad = 26
                rx1, ry1 = max(0, min(lx, ix) - pad), max(0, min(ly, iy) - pad)
                rx2, ry2 = min(w, max(lx, ix) + pad), min(h, max(ly, iy) + pad)
                if rx2 > rx1 and ry2 > ry1:
                    roi = frame[ry1:ry2, rx1:rx2]
                    overlay_idle = roi.copy()
                    cv2.line(overlay_idle, (lx - rx1, ly - ry1), (ix - rx1, iy - ry1), (200, 120, 255), 1, lineType=cv2.LINE_AA)
                    cv2.circle(overlay_idle, (ix - rx1, iy - ry1), 22, (200, 120, 255), 2, lineType=cv2.LINE_AA)
                    cv2.addWeighted(overlay_idle, 0.45, roi, 0.55, 0, roi)

            cv2.circle(frame, (lx, ly), 16, (210, 130, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (lx, ly), 5, (0, 255, 180), -1, lineType=cv2.LINE_AA)
            lbl = f"SOL EL HEDEF: {item_name} (Çimdik Basılı Tut + Sürükle: Boyut / Yön)"
            (tw, th), _ = get_text_size(lbl, 0.35, 1)
            bx = max(10, min(w - tw - 16, lx - tw // 2))
            by = max(58, ly - 24)
            cv2.rectangle(frame, (bx - 5, by - th - 4), (bx + tw + 5, by + 4), (24, 18, 34), -1)
            put_text(frame, lbl, (bx, by), 0.35, (225, 180, 255), 1)
            return

        compass_r = 42
        pad = compass_r + 6
        if item_pos is not None:
            ix, iy = int(item_pos[0]), int(item_pos[1])
            rx1, ry1 = max(0, min(lx, ix) - pad), max(0, min(ly, iy) - pad)
            rx2, ry2 = min(w, max(lx, ix) + pad), min(h, max(ly, iy) + pad)
        else:
            ix, iy = None, None
            rx1, ry1 = max(0, lx - pad), max(0, ly - pad)
            rx2, ry2 = min(w, lx + pad), min(h, ly + pad)

        if rx2 > rx1 and ry2 > ry1:
            roi = frame[ry1:ry2, rx1:rx2]
            overlay = roi.copy()
            if ix is not None and iy is not None:
                cv2.line(overlay, (lx - rx1, ly - ry1), (ix - rx1, iy - ry1), (210, 120, 255), 2, lineType=cv2.LINE_AA)
                cv2.circle(overlay, (ix - rx1, iy - ry1), 26, (0, 255, 180), 2, lineType=cv2.LINE_AA)
            cv2.circle(overlay, (lx - rx1, ly - ry1), compass_r, (28, 22, 38), -1, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.55, roi, 0.45, 0, roi)

        # Başlangıç çapası (anchor) ve canlı çekme rayı
        if anchor_pt is not None:
            ax, ay = int(anchor_pt[0]), int(anchor_pt[1])
            if active_axis == "SCALE":
                cv2.line(frame, (ax, max(60, ay - 95)), (ax, min(h - 30, ay + 95)), (70, 115, 95), 2, lineType=cv2.LINE_AA)
                cv2.line(frame, (ax, ay), (ax, ly), (0, 255, 180), 4, lineType=cv2.LINE_AA)
            elif active_axis == "ROTATE":
                cv2.line(frame, (max(20, ax - 105), ay), (min(w - 20, ax + 105), ay), (95, 110, 75), 2, lineType=cv2.LINE_AA)
                cv2.line(frame, (ax, ay), (lx, ay), (0, 230, 255), 4, lineType=cv2.LINE_AA)
            else:
                cv2.line(frame, (ax, ay), (lx, ly), (190, 140, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (ax, ay), 7, (220, 160, 255), 2, lineType=cv2.LINE_AA)

        # Dış pusula halkası ve aktif açı yayı
        cv2.circle(frame, (lx, ly), compass_r, (210, 130, 255), 2, lineType=cv2.LINE_AA)
        deg = int(rot_y) % 360
        cv2.ellipse(frame, (lx, ly), (compass_r, compass_r), 0, -90, -90 + deg, (0, 255, 170), 3, lineType=cv2.LINE_AA)

        # Eş merkezli ölçek halkası
        depth_r = int(max(12, min(compass_r - 6, (scale_val / 350.0) * (compass_r - 4))))
        cv2.circle(frame, (lx, ly), depth_r, (0, 255, 180), 1, lineType=cv2.LINE_AA)

        # 360° döndürme için sağ/sol oklar ve ölçekleme için yukarı/aşağı oklar
        cv2.arrowedLine(frame, (lx - 12, ly), (lx - compass_r + 6, ly), (0, 225, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(frame, (lx + 12, ly), (lx + compass_r - 6, ly), (0, 225, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(frame, (lx, ly - 12), (lx, ly - compass_r + 6), (0, 255, 180), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(frame, (lx, ly + 12), (lx, ly + compass_r - 6), (0, 255, 180), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(frame, (lx, ly), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        # Kadran çevresindeki eksen etiketleri
        scale_col = (0, 255, 190) if active_axis == "SCALE" else ((95, 115, 110) if active_axis == "ROTATE" else (0, 255, 180))
        rot_col = (0, 235, 255) if active_axis == "ROTATE" else ((95, 110, 125) if active_axis == "SCALE" else (0, 225, 255))
        put_text(frame, "YUKARI: BÜYÜT (+)", (lx - 52, ly - compass_r - 8), 0.33, scale_col, 1)
        put_text(frame, "AŞAĞI: KÜÇÜLT (-)", (lx - 50, ly + compass_r + 15), 0.33, scale_col, 1)
        put_text(frame, "[SAĞ/SOL: 360° DÖNDÜR]", (lx + compass_r + 8, ly + 4), 0.34, rot_col, 1)

        pct = int((scale_val / 135.0) * 100)
        axis_tag = " [BOYUT KİLİTLİ]" if active_axis == "SCALE" else (" [YÖN KİLİTLİ]" if active_axis == "ROTATE" else "")
        badge_text = f"SOL EL [{item_name}]{axis_tag}  ÖLÇEK: %{pct} | YÖN: {deg}°  (Bırakınca Sabitlenir)"
        (tw, th), _ = get_text_size(badge_text, 0.38, 1)
        bw, bh = tw + 18, th + 12
        bx1 = max(10, min(w - bw - 10, lx - bw // 2))
        by1 = max(55, ly - compass_r - bh - 22)
        bx2, by2 = bx1 + bw, by1 + bh

        blend_rect(frame, bx1, by1, bx2, by2, (24, 18, 34), 0.90)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (210, 130, 255), 1, lineType=cv2.LINE_AA)
        put_text(frame, badge_text, (bx1 + 9, by1 + th + 4), 0.38, (245, 230, 255), 1)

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

    @classmethod
    def draw_room_summary_badge(cls, frame, scene_items, room, drawer_open=False):
        """Sağ alt köşeye eşya sayısı, oda alanı (m²) ve doluluk yüzdesi özet rozetini çizer."""
        if drawer_open or room is None:
            return
        h, w = frame.shape[:2]
        sz = room.current_size
        area_m2 = round(float(sz["w_m"]) * float(sz["d_m"]), 1)
        floor_items = [it for it in scene_items if not it.is_floor_item and not it.is_tabletop_item]
        # Oda boyutları ve eşya ölçeklerinden yaklaşık zemin doluluk oranını hesapla
        room_px_area = max(1.0, float(sz["w"]) * float(sz["d"]) * float(sz["scale"]) ** 2)
        occ_px_area = 0.0
        for it in floor_items:
            dx, _, dz = getattr(it.model, "dimensions", (0.6, 0.6, 0.6))
            occ_px_area += (float(dx) * it.scale) * (float(dz) * it.scale)
        occ_pct = min(99, int(round((occ_px_area / room_px_area) * 100.0)))
        locked_cnt = sum(1 for it in scene_items if getattr(it, "is_locked", False))
        lock_str = f" | Kilitli: {locked_cnt}" if locked_cnt else ""
        text = f"Eşya: {len(scene_items)} | Alan: {area_m2} m² | Doluluk: %{occ_pct}{lock_str}"
        (tw, th), _ = get_text_size(text, 0.35, 1)
        bw, bh = tw + 18, th + 12
        x2, y2 = w - 18, h - 10
        x1, y1 = x2 - bw, y2 - bh
        blend_rect(frame, x1, y1, x2, y2, (18, 22, 28), 0.85)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (65, 80, 100), 1, lineType=cv2.LINE_AA)
        put_text(frame, text, (x1 + 9, y2 - 6), 0.35, (185, 210, 230), 1)
