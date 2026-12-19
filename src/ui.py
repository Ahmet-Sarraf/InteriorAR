"""Ekran üstü arayüz bileşenleri ve mobilya paleti."""

import cv2
from src.draw_utils import blend_rect
from src.text_renderer import put_text
from src.ui_feedback import FeedbackOverlay
from src.ui_scene import SceneOverlay
from src.ui_toolbar import ToolbarOverlay

class UIOverlay(ToolbarOverlay, SceneOverlay, FeedbackOverlay):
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

        cls._draw_palette_panel(frame, start_x, start_y, total_w, btn_size)
        buttons = []
        for i, item in enumerate(cls.PALETTE):
            bx = start_x + i * (btn_size + gap)
            button = cls._draw_palette_button(frame, item, bx, start_y, btn_size, is_locked, is_wall_item)
            buttons.append(button)
        return buttons

    @staticmethod
    def _draw_palette_panel(frame, start_x, start_y, total_w, btn_size):
        """Palet düğmelerinin arkasındaki yarı saydam cam paneli, çerçeveyi ve başlık yazısını çizer."""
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

    @staticmethod
    def _draw_palette_button(frame, item, bx, by, btn_size, is_locked, is_wall_item):
        """Tek bir dairesel renk veya eylem düğmesini çizer ve tıklama testi için bbox/merkez bilgisini döner."""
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
        return btn_data
