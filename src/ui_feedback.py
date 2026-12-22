"""Durum bandı, kamera önizlemesi ve sol el geri bildirimi."""

import cv2
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size

class FeedbackOverlay:
    """Üst HUD, durum bandı, PiP kamera önizlemesi ve sol el dönüşüm kadranı çizim mixin sınıfı."""

    @staticmethod
    def _fit_text_width(text, max_width, start_scale=0.44, min_scale=0.33, thickness=1):
        """Metni belirtilen piksel genişliğine sığdırır; gerekirse yazı ölçeğini küçültür ve kırpar."""
        text = str(text)
        scale = float(start_scale)
        while scale >= min_scale:
            (tw, _), _ = get_text_size(text, scale, thickness)
            if tw <= max_width:
                return text, scale
            scale = round(scale - 0.03, 2)

        scale = float(min_scale)
        ellipsis = "..."
        trimmed = text
        while len(trimmed) > 3:
            cand = trimmed.rstrip() + ellipsis
            (tw, _), _ = get_text_size(cand, scale, thickness)
            if tw <= max_width:
                return cand, scale
            trimmed = trimmed[:-2]
        return ellipsis, scale

    @classmethod
    def draw_hud(cls, frame, fps, mode_text):
        """Yarı saydam cam görünümlü üst durum çubuğunu ve FPS sayacını çizer."""
        _, w = frame.shape[:2]

        bar_height = 42
        blend_rect(frame, 0, 0, w, bar_height, (18, 20, 25), 0.88)

        cv2.line(frame, (0, bar_height), (w, bar_height), (0, 215, 255), 2)

        put_text(frame, "InteriorAR Studio", (16, 29), 0.64, (255, 255, 255), 2)
        fps_text = f"{int(fps)} FPS"
        (fps_w, _), _ = get_text_size(fps_text, 0.52, 2)
        fps_x = w - fps_w - 18
        mode_x = 232
        max_mode_w = max(160, fps_x - mode_x - 20)
        fitted_mode, mode_scale = cls._fit_text_width(f"|  Mod: {mode_text}", max_mode_w, start_scale=0.49, min_scale=0.36, thickness=2)
        put_text(frame, fitted_mode, (mode_x, 28), mode_scale, (0, 255, 200), 2)

        put_text(frame, fps_text, (fps_x, 28), 0.52, (0, 255, 120), 2)

    @classmethod
    def draw_status_banner(cls, frame, message, status_type="INFO"):
        """Üst HUD çubuğunun hemen altına taşma yapmayan geri bildirim mesaj bandını çizer."""
        _, w = frame.shape[:2]
        banner_h = 30
        by = 48
        bx1 = 18
        bx2 = w - 208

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

        max_msg_w = max(120, (bx2 - bx1) - 24)
        fitted_msg, msg_scale = cls._fit_text_width(message, max_msg_w, start_scale=0.42, min_scale=0.33, thickness=1)
        put_text(frame, fitted_msg, (bx1 + 12, by + 20), msg_scale, (240, 240, 245), 1)

    @staticmethod
    def draw_pip_camera(frame, camera_feed, pos=(20, 60), size=(180, 115), clahe_active=False, locked=False):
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
        if locked:
            border_col = (40, 150, 255)
            lbl = "KİLİTLİ • YUMRUK 2 sn"
        elif clahe_active:
            border_col = (0, 255, 180)
            lbl = "KAMERA + CLAHE"
        else:
            border_col = (0, 215, 255)
            lbl = "CANLI KAMERA"
        cv2.rectangle(frame, (x, y), (x + pw, y + ph), border_col, 2 if locked else 1, cv2.LINE_AA)
        put_text(frame, lbl, (x + 8, y + 16), 0.31 if locked else 0.33, border_col, 1)

    @classmethod
    def draw_fist_lock_overlay(cls, frame, is_locked=False, progress=0.0, hold_seconds=2.0):
        """Yumrukla el takibi kilitleme/açma sayacını ve kilitli durum rozetini üst orta alanda çizer."""
        prog = max(0.0, min(1.0, float(progress)))
        if not is_locked and prog <= 0.0:
            return

        _, w = frame.shape[:2]
        cx = w // 2

        if prog > 0.0:
            rem = max(0.0, float(hold_seconds) * (1.0 - prog))
            if is_locked:
                title = f"YUMRUK ALGILANDI  •  KİLİT AÇILIYOR ({rem:.1f} sn)"
                bg_col = (18, 42, 30)
                border_col = (60, 245, 155)
                bar_col = (60, 250, 160)
                txt_col = (210, 255, 230)
            else:
                title = f"YUMRUK ALGILANDI  •  EL KONTROLÜ KİLİTLENİYOR ({rem:.1f} sn)"
                bg_col = (22, 30, 52)
                border_col = (40, 175, 255)
                bar_col = (40, 185, 255)
                txt_col = (230, 245, 255)

            (tw, th), _ = get_text_size(title, 0.43, 2)
            box_w = max(380, tw + 36)
            box_h = 52
            x1 = max(18, cx - box_w // 2)
            x2 = min(w - 18, x1 + box_w)
            y1, y2 = 122, 122 + box_h

            blend_rect(frame, x1, y1, x2, y2, bg_col, 0.92)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2, cv2.LINE_AA)
            put_text(frame, title, (x1 + (x2 - x1 - tw) // 2, y1 + th + 9), 0.43, txt_col, 2)

            # Yatay ilerleme çubuğu
            bar_x1, bar_x2 = x1 + 16, x2 - 16
            bar_y1, bar_y2 = y2 - 14, y2 - 6
            cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (40, 46, 58), -1)
            fill_w = int((bar_x2 - bar_x1) * prog)
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), bar_col, -1)
            cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), border_col, 1, cv2.LINE_AA)
            return

        # Kilit etkin ve yumruk bekleniyor
        label = "EL KONTROLÜ KİLİTLİ  •  Açmak için 2.0 sn yumruk yapın"
        (tw, th), _ = get_text_size(label, 0.41, 2)
        box_w = tw + 32
        box_h = 32
        x1 = max(18, cx - box_w // 2)
        x2 = min(w - 18, x1 + box_w)
        y1, y2 = 122, 122 + box_h
        blend_rect(frame, x1, y1, x2, y2, (20, 28, 56), 0.92)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 165, 255), 2, cv2.LINE_AA)
        put_text(frame, label, (x1 + 16, y1 + th + 7), 0.41, (235, 245, 255), 2)

    @classmethod
    def draw_wave_exit_overlay(cls, frame, progress=0.0, exiting=False, countdown_s=None, total_s=3.0):
        """El sallama algılandığında veya 3 sn'lik kapanış geri sayımı sürerken görsel kart çizer."""
        prog = max(0.0, min(1.0, float(progress)))
        if not exiting and prog <= 0.0:
            return

        h, w = frame.shape[:2]
        cx = w // 2
        if exiting:
            rem = max(0.0, float(countdown_s)) if countdown_s is not None else 0.0
            title = (
                f"HOŞÇA KALIN  •  Uygulama {rem:.1f} sn içinde kapanıyor..."
                if countdown_s is not None
                else "HOŞÇA KALIN  •  Tasarım kaydedildi, uygulama kapatılıyor..."
            )
            sub = "Aktif oda otomatik olarak kaydedilecek"
            bg_col = (24, 24, 52)
            border_col = (80, 150, 255)
            bar_col = (80, 175, 255)
            txt_col = (240, 246, 255)
            (tw, th), _ = get_text_size(title, 0.50, 2)
            (sw, _), _ = get_text_size(sub, 0.36, 1)
            box_w = min(w - 40, max(440, tw + 52))
            box_h = 84 if countdown_s is not None else 60
            x1 = cx - box_w // 2
            y1 = h // 2 - box_h // 2
            blend_rect(frame, x1, y1, x1 + box_w, y1 + box_h, bg_col, 0.94)
            cv2.rectangle(frame, (x1, y1), (x1 + box_w, y1 + box_h), border_col, 2, cv2.LINE_AA)
            if countdown_s is not None:
                put_text(frame, title, (x1 + (box_w - tw) // 2, y1 + th + 14), 0.50, txt_col, 2)
                put_text(frame, sub, (x1 + (box_w - sw) // 2, y1 + th + 38), 0.36, (185, 210, 235), 1)
                bar_x1, bar_x2 = x1 + 20, x1 + box_w - 20
                bar_y1, bar_y2 = y1 + box_h - 18, y1 + box_h - 9
                cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (42, 46, 68), -1)
                ratio = max(0.0, min(1.0, 1.0 - (rem / max(0.1, float(total_s)))))
                fill_w = int((bar_x2 - bar_x1) * ratio)
                if fill_w > 0:
                    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), bar_col, -1)
                cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), border_col, 1, cv2.LINE_AA)
            else:
                put_text(frame, title, (x1 + (box_w - tw) // 2, y1 + (box_h + th) // 2 - 2), 0.50, txt_col, 2)
            return

        label = "EL SALLAMA ALGILANDI  •  Kapatmak için el sallamaya devam edin"
        (tw, th), _ = get_text_size(label, 0.40, 2)
        box_w = min(w - 40, tw + 32)
        box_h = 34
        x1 = cx - box_w // 2
        y1 = 122
        blend_rect(frame, x1, y1, x1 + box_w, y1 + box_h, (32, 22, 48), 0.92)
        cv2.rectangle(frame, (x1, y1), (x1 + box_w, y1 + box_h), (120, 150, 255), 2, cv2.LINE_AA)
        put_text(frame, label, (x1 + (box_w - tw) // 2, y1 + th + 7), 0.40, (240, 232, 255), 2)

    @classmethod
    def draw_clone_gesture_overlay(cls, frame, item_name="", progress=0.0):
        """İki parmak (V) klonlama jesti tutulurken üst ortada ilerleme kartını çizer."""
        prog = max(0.0, min(1.0, float(progress)))
        if prog <= 0.0 or not item_name:
            return

        _, w = frame.shape[:2]
        cx = w // 2
        title = f"V İŞARETİ  •  KLONLANIYOR: {item_name} (%{int(prog * 100)})"
        (tw, th), _ = get_text_size(title, 0.41, 2)
        box_w = max(360, tw + 36)
        box_h = 48
        x1 = max(18, cx - box_w // 2)
        x2 = min(w - 18, x1 + box_w)
        y1, y2 = 122, 122 + box_h

        blend_rect(frame, x1, y1, x2, y2, (16, 40, 30), 0.92)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (105, 240, 110), 2, cv2.LINE_AA)
        put_text(frame, title, (x1 + (x2 - x1 - tw) // 2, y1 + th + 8), 0.41, (215, 255, 220), 2)

        bar_x1, bar_x2 = x1 + 16, x2 - 16
        bar_y1, bar_y2 = y2 - 13, y2 - 6
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (34, 48, 40), -1)
        fill_w = int((bar_x2 - bar_x1) * prog)
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), (105, 245, 115), -1)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (105, 240, 110), 1, cv2.LINE_AA)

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
