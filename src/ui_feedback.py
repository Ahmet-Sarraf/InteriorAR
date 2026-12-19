"""Durum bandı, kamera önizlemesi ve sol el geri bildirimi."""

import cv2
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size

class FeedbackOverlay:
    """Üst HUD, durum bandı, PiP kamera önizlemesi ve sol el dönüşüm kadranı çizim mixin sınıfı."""

    @classmethod
    def draw_hud(cls, frame, fps, mode_text):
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
        lbl = "KAMERA + CLAHE" if clahe_active else "CANLI KAMERA"
        put_text(frame, lbl, (x + 8, y + 16), 0.33, (0, 255, 180) if clahe_active else (0, 215, 255), 1)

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
        if not is_active:
            cls._draw_idle_hand(frame, lx, ly, item_pos, item_name)
            return

        compass_r = 42
        cls._draw_hand_background(frame, lx, ly, item_pos, compass_r)
        cls._draw_hand_anchor(frame, lx, ly, anchor_pt, active_axis)
        deg = int(rot_y) % 360
        cls._draw_hand_dial(frame, lx, ly, compass_r, deg, scale_val, active_axis)
        cls._draw_hand_badge(frame, lx, ly, compass_r, deg, scale_val, item_name, active_axis)

    @staticmethod
    def _draw_idle_hand(frame, lx, ly, item_pos, item_name):
        """Sol el çimdik yapmadan hazır beklerken hedef mobilyaya bağlantı çizgisi ve kullanım ipucunu çizer."""
        h, w = frame.shape[:2]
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

    @staticmethod
    def _draw_hand_background(frame, lx, ly, item_pos, compass_r):
        """Aktif sol el kadranının koyu dairesel tabanını ve hedef mobilyaya yarı saydam bağlantı çizgisini çizer."""
        h, w = frame.shape[:2]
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

    @staticmethod
    def _draw_hand_anchor(frame, lx, ly, anchor_pt, active_axis):
        """Çimdik başlangıç çapası (anchor) ile güncel el konumu arasındaki kilitli eksen kılavuz rayını çizer."""
        h, w = frame.shape[:2]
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

    @staticmethod
    def _draw_hand_dial(frame, lx, ly, compass_r, deg, scale_val, active_axis):
        """360° dönüş yayını, eş merkezli ölçek halkasını ve 4 yön ok etiketlerini çizer."""
        cv2.circle(frame, (lx, ly), compass_r, (210, 130, 255), 2, lineType=cv2.LINE_AA)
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

    @staticmethod
    def _draw_hand_badge(frame, lx, ly, compass_r, deg, scale_val, item_name, active_axis):
        """Kadran üstünde seçili eşya adını, kilitli ekseni, yüzdelik ölçeği ve derece açısını gösteren rozeti çizer."""
        w = frame.shape[1]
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
