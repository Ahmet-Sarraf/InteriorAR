"""
Paket İçi Oda Seçim Ekranı Modülü
Seçilen ev paketindeki 6 odayı 3B önizlemeli kartlar halinde sunar; sağ el hava faresiyle
(sabit çimdik veya 1.8 sn bekleme) oda seçmeyi ve ana sayfadaki ev paketlerine geri dönmeyi sağlar.
"""

import time
import cv2
from src.draw_utils import blend_rect
from src.gesture import DwellTimer
from src.pointer_filter import (
    MenuPointerTracker,
    build_studio_backdrop,
    draw_menu_pill,
    draw_menu_pip,
)
from src.room import VirtualRoom
from src.templates import SceneHistory
from src.text_renderer import get_text_size, put_text


# Aynı oda ve küçük resim boyutu için 3B önizleme üretimini tekilleştiren önbellek
_ROOM_PREVIEW_CACHE = {}


class RoomSelector:
    """Seçili ev paketi (veya doğrudan açılış) için 6 oda profilini sunan el kontrollü seçici."""

    # Kart/geri butonu bekleme süresi, açılış koruması ve ana sayfaya dönüş eylem kimliği
    DWELL_SECONDS = 1.80
    STARTUP_GUARD_SECONDS = 0.90
    BACK_ACTION = "__BACK__"

    def __init__(
        self,
        base_dir,
        w=1280,
        h=720,
        startup_guard=True,
        package_id=None,
        package_name=None,
        show_back_button=False,
    ):
        """Oda seçiciyi seçilen paket bilgisi, opsiyonel geri butonu ve 3B kart önizlemeleriyle başlatır."""
        self.base_dir = base_dir
        self.w = int(w)
        self.h = int(h)
        self.package_id = package_id
        self.package_name = package_name
        self.show_back_button = bool(show_back_button)
        self.back_button_bbox = (48, 56, 240, 138) if self.show_back_button else None

        self._pointer = MenuPointerTracker(w=self.w, h=self.h)
        self.cursor = self._pointer.cursor
        self.dwell_timer = DwellTimer(target_time=self.DWELL_SECONDS, max_drift_px=34)

        self.cursor_pos = None
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.hovered_card_id = None
        self.selected_room_id = None
        self.clahe_applied = False

        # Ekran yeni açıldığında anlık seçim kazalarını önleyen başlangıç koruma süresi
        self._startup_guard_until = (time.time() + self.STARTUP_GUARD_SECONDS) if startup_guard else 0.0

        self.cards = self._build_cards()
        self._bg_cache = build_studio_backdrop(self.w, self.h)

    @property
    def was_pinching_prev(self):
        """Ekran geçişlerinde çimdik kenar algılamasını korumak için önceki çimdik durumunu döner."""
        return self._pointer.was_pinching_prev

    @was_pinching_prev.setter
    def was_pinching_prev(self, value):
        self._pointer.was_pinching_prev = bool(value)

    def _read_room_saved_count(self, room_id):
        """Odanın geçerli bir kaydı olup olmadığını ve kayıtlı eşya sayısını döner."""
        info = SceneHistory.read_saved_summary(self.base_dir, room_id, package_id=self.package_id)
        return info["saved"], info["item_count"]

    def _build_cards(self):
        """6 standart oda profilini 3x2 kart ızgarasına yerleştirir, alan metni ve kayıt bilgisini hazırlar."""
        presets = VirtualRoom.get_presets()
        cols = 3
        card_w = 376
        card_h = 250
        gap_x = 28
        gap_y = 20
        total_w = cols * card_w + (cols - 1) * gap_x
        start_x = (self.w - total_w) // 2
        start_y = 152

        thumb_w = card_w - 20
        thumb_h = 166

        cards = []
        for idx, preset in enumerate(presets):
            row = idx // cols
            col = idx % cols
            x1 = start_x + col * (card_w + gap_x)
            y1 = start_y + row * (card_h + gap_y)
            x2 = x1 + card_w
            y2 = y1 + card_h

            preview = self._render_room_preview(preset["id"], thumb_w, thumb_h)
            sz = preset["size"]
            area_m2 = round(float(sz["w_m"]) * float(sz["d_m"]), 1)
            dim_label = f"{sz['w_m']:.1f}×{sz['d_m']:.1f}m • {area_m2} m²"
            has_saved, saved_count = self._read_room_saved_count(preset["id"])

            cards.append({
                "id": preset["id"],
                "title": preset["title"],
                "subtitle": preset["subtitle"],
                "badge": preset.get("badge"),
                "dim_label": dim_label,
                "has_saved": has_saved,
                "saved_item_count": saved_count,
                "bbox": (x1, y1, x2, y2),
                "preview": preview,
            })
        return cards

    def refresh_saved_badges(self, reset_guard=True):
        """Odadan çıkıldığında kayıtlı oda rozetlerini hızlıca günceller ve seçim durumunu sıfırlar."""
        for card in self.cards:
            has_saved, saved_count = self._read_room_saved_count(card["id"])
            card["has_saved"] = has_saved
            card["saved_item_count"] = saved_count
        self.selected_room_id = None
        self.hovered_card_id = None
        self.dwell_timer.reset()
        self.dwell_progress = 0.0
        if reset_guard:
            self._startup_guard_until = time.time() + self.STARTUP_GUARD_SECONDS
            self._pointer.reset_motion()

    @staticmethod
    def _render_room_preview(room_id, thumb_w, thumb_h):
        """İlgili odanın 3B izometrik önizlemesini üretir ve boyut/oda anahtarıyla önbelleğe alır."""
        key = (room_id, int(thumb_w), int(thumb_h))
        if key not in _ROOM_PREVIEW_CACHE:
            room = VirtualRoom(room_id=room_id)
            full = room.create_isometric_studio(1280, 720)
            # Damga metni dışarıda kalacak ve 1:1 oran korunacak şekilde tüm odaları aynı kadrajdan kırp
            cropped = full[70:668, 0:1280]
            _ROOM_PREVIEW_CACHE[key] = cv2.resize(cropped, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        return _ROOM_PREVIEW_CACHE[key]

    def is_over_back_button(self, pt):
        """Verilen ekran noktasının sol üst '← GERİ' buton alanı içinde olup olmadığını döner."""
        if pt is None or self.back_button_bbox is None:
            return False
        cx, cy = pt
        x1, y1, x2, y2 = self.back_button_bbox
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def find_card_at(self, pt):
        """Verilen ekran noktasının üzerinde bulunduğu oda kartını, yoksa None döner."""
        if pt is None:
            return None
        cx, cy = pt
        for card in self.cards:
            x1, y1, x2, y2 = card["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return card
        return None

    def update(self, right_hand, tracker, now=None):
        """
        Sağ el hava faresi girdisini işler.
        Bir oda seçildiğinde room_id, geri butonuna basıldığında BACK_ACTION ("__BACK__"), aksi halde None döner.
        """
        now_t = time.time() if now is None else float(now)
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.hovered_card_id = None

        cursor_pos, is_pinching, pinch_clicked, hand_moving = self._pointer.sample(right_hand, tracker)
        self.cursor_pos = cursor_pos
        if cursor_pos is None:
            self.dwell_timer.reset()
            return self.selected_room_id

        guard_passed = now_t >= self._startup_guard_until

        # Önce sol üst '← GERİ' butonuna odaklanılmış mı kontrol et
        if self.is_over_back_button(self.cursor_pos):
            self.hovered_card_id = self.BACK_ACTION
            if pinch_clicked and guard_passed:
                self.dwell_timer.reset()
                return self.BACK_ACTION
            if not is_pinching and guard_passed and not hand_moving:
                self.cursor_state = "DWELL"
                prog, trig = self.dwell_timer.update(self.cursor_pos, self.BACK_ACTION)
                self.dwell_progress = prog
                if trig:
                    self.dwell_timer.reset()
                    return self.BACK_ACTION
            else:
                self.cursor_state = "GRAB" if is_pinching else "HOVER"
                self.dwell_timer.reset()
            return self.selected_room_id

        # Geri butonu dışındaysa oda kartlarını tara
        hovered = self.find_card_at(self.cursor_pos)
        if hovered is None:
            self.dwell_timer.reset()
            self.cursor_state = "GRAB" if is_pinching else "DEFAULT"
            return self.selected_room_id

        self.hovered_card_id = hovered["id"]

        if pinch_clicked and guard_passed:
            self.selected_room_id = hovered["id"]
            self.dwell_timer.reset()
            return self.selected_room_id

        if not is_pinching and guard_passed and not hand_moving:
            self.cursor_state = "DWELL"
            prog, trig = self.dwell_timer.update(self.cursor_pos, hovered["id"])
            self.dwell_progress = prog
            if trig:
                self.selected_room_id = hovered["id"]
                self.dwell_timer.reset()
                return self.selected_room_id
        else:
            self.cursor_state = "GRAB" if is_pinching else "HOVER"
            self.dwell_timer.reset()

        return self.selected_room_id

    def render(self, proc_frame=None, tracker=None, hands=None, fps=60.0):
        """Oda seçim ekranını, geri butonunu, 3B oda önizleme kartlarını, canlı kamerayı ve imleci çizer."""
        frame = self._bg_cache.copy()
        self._draw_header(frame, fps)
        self._draw_cards(frame)
        self._draw_footer(frame)
        self._draw_pip(frame, proc_frame, tracker, hands)

        if self.cursor_pos is not None:
            self.cursor.draw(frame, state=self.cursor_state, progress=self.dwell_progress)
        return frame

    def _draw_header(self, frame, fps):
        """Üst başlık çubuğunu, geri butonunu ve paket bazlı yönlendirme bandını çizer."""
        bar_h = 46
        blend_rect(frame, 0, 0, self.w, bar_h, (18, 20, 26), 0.88)
        cv2.line(frame, (0, bar_h), (self.w, bar_h), (0, 215, 255), 2)

        put_text(frame, "InteriorAR Studio", (18, 31), 0.68, (255, 255, 255), 2)
        header_tag = (
            f"|  {self.package_name.upper()}  •  6 ODA"
            if self.package_name
            else "|  ODA SEÇİMİ"
        )
        put_text(frame, header_tag, (240, 30), 0.52, (0, 240, 255), 2)
        put_text(frame, f"{int(fps)} FPS", (self.w - 102, 30), 0.54, (0, 255, 120), 2)

        if self.back_button_bbox is not None:
            self._draw_back_button(frame)
            bx1 = self.back_button_bbox[2] + 16
        else:
            bx1 = 48

        by1, bx2, by2 = 56, self.w - 202, 138
        blend_rect(frame, bx1, by1, bx2, by2, (24, 28, 38), 0.90)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (65, 82, 104), 1, cv2.LINE_AA)

        saved_cnt = sum(1 for c in self.cards if c["has_saved"])
        if self.package_name:
            headline = f"{self.package_name} ({saved_cnt}/6 oda kayıtlı) — Tasarlamak istediğiniz odayı seçin"
            subline = "Kart üzerinde 1.8 sn bekleyin veya sabit çimdik yapın. Diğer paketler için soldaki GERİ butonunu kullanın."
        else:
            headline = "Başlamak için tasarlamak istediğiniz odayı seçin"
            subline = "Her odanın kendine özgü boyutu ve mimarisi vardır. Sağ elle kart üzerinde 1.8 sn bekleyin veya sabit çimdik yapın."

        put_text(frame, headline, (bx1 + 16, by1 + 31), 0.48 if self.package_name else 0.52, (240, 244, 250), 2)
        put_text(frame, subline, (bx1 + 16, by1 + 61), 0.35 if self.package_name else 0.37, (165, 190, 212), 1)

    def _draw_back_button(self, frame):
        """Ev paketleri ana sayfasına dönen '← GERİ' butonunu ve bekleme çubuğunu çizer."""
        x1, y1, x2, y2 = self.back_button_bbox
        is_hov = self.hovered_card_id == self.BACK_ACTION
        bg_col = (44, 52, 72) if is_hov else (26, 30, 42)
        border_col = (0, 240, 255) if is_hov else (86, 102, 128)
        blend_rect(frame, x1, y1, x2, y2, bg_col, 0.94)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if is_hov else 1, cv2.LINE_AA)

        put_text(frame, "← GERİ", (x1 + 22, y1 + 38), 0.62, (255, 255, 255) if is_hov else (220, 232, 246), 2)
        put_text(frame, "Ev Paketleri", (x1 + 22, y1 + 64), 0.36, (150, 225, 245) if is_hov else (155, 175, 198), 1)

        if is_hov and self.dwell_progress > 0.0:
            fill_w = int((x2 - x1 - 4) * min(1.0, self.dwell_progress))
            if fill_w > 0:
                cv2.rectangle(frame, (x1 + 2, y2 - 6), (x1 + 2 + fill_w, y2 - 2), (0, 245, 185), -1)

    def _draw_cards(self, frame):
        """Tüm oda kartlarını 3B önizleme, kayıt rozeti, metrik ölçü ve bekleme çubuğuyla çizer."""
        for card in self.cards:
            x1, y1, x2, y2 = card["bbox"]
            is_hov = card["id"] == self.hovered_card_id

            bg_col = (34, 42, 56) if is_hov else (24, 27, 35)
            border_col = (0, 240, 255) if is_hov else (62, 68, 84)
            blend_rect(frame, x1, y1, x2, y2, bg_col, 0.94)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if is_hov else 1, cv2.LINE_AA)

            # 3B oda önizleme görüntüsü
            preview = card["preview"]
            ph, pw = preview.shape[:2]
            px1, py1 = x1 + 10, y1 + 10
            frame[py1:py1 + ph, px1:px1 + pw] = preview
            cv2.rectangle(frame, (px1, py1), (px1 + pw, py1 + ph), (48, 56, 70), 1, cv2.LINE_AA)

            # Opsiyonel etiket rozetleri
            if card["badge"]:
                self._draw_pill(frame, px1 + 8, py1 + 8, card["badge"], (18, 62, 74), (0, 240, 255), (170, 250, 255))
            if card["has_saved"]:
                cnt = card.get("saved_item_count", 0)
                lbl = f"KAYITLI ({cnt})" if self.package_id else "KAYITLI"
                (tw, _), _ = get_text_size(lbl, 0.30, 1)
                self._draw_pill(frame, px1 + pw - tw - 22, py1 + 8, lbl, (18, 56, 32), (80, 235, 140), (190, 255, 210))

            # Oda başlığı, metrik ölçüsü ve tasarım açıklaması
            title_y = py1 + ph + 28
            put_text(frame, card["title"], (x1 + 14, title_y), 0.52, (255, 255, 255) if is_hov else (232, 236, 244), 2)

            dim_lbl = card["dim_label"]
            (dw, dh), _ = get_text_size(dim_lbl, 0.33, 1)
            dx2 = x2 - 12
            dx1 = dx2 - dw - 14
            dy1 = title_y - dh - 4
            dy2 = title_y + 5
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (20, 32, 44), -1)
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (0, 185, 215) if is_hov else (64, 82, 102), 1, cv2.LINE_AA)
            put_text(frame, dim_lbl, (dx1 + 7, title_y - 1), 0.33, (150, 230, 250), 1)

            put_text(frame, card["subtitle"], (x1 + 14, y2 - 18), 0.35, (175, 188, 205), 1)

            # Bekleme ilerleme çubuğu
            if is_hov and self.dwell_progress > 0.0:
                fill_w = int((x2 - x1 - 4) * min(1.0, self.dwell_progress))
                if fill_w > 0:
                    cv2.rectangle(frame, (x1 + 2, y2 - 6), (x1 + 2 + fill_w, y2 - 2), (0, 245, 185), -1)

    @staticmethod
    def _draw_pill(frame, x1, y1, text, bg_col, border_col, text_col):
        """Kart köşeleri için yarı saydam durum rozeti çizer."""
        draw_menu_pill(frame, x1, y1, text, bg_col, border_col, text_col, alpha=0.88)

    def _draw_footer(self, frame):
        """Ekranın alt kısmına sağ el kullanım ve çıkış kısayolu ipucunu çizer."""
        if self.show_back_button:
            hint = "SAĞ EL: Oda seçin veya ← GERİ ile paketlere dönün (1.8 sn bekle / çimdik)   •   ÇIKIŞ: El Salla / Q / ESC"
        else:
            hint = "SAĞ EL: Oda kartını seçin (1.8 sn bekle / çimdik)   •   ÇIKIŞ: El Salla / Q / ESC"
        (tw, _), _ = get_text_size(hint, 0.38, 1)
        put_text(frame, hint, ((self.w - tw) // 2, self.h - 18), 0.38, (145, 160, 178), 1)

    def _draw_pip(self, frame, proc_frame, tracker, hands):
        """Sağ üst köşeye canlı kamera önizlemesini ve el iskeletini (PiP) çizer."""
        draw_menu_pip(frame, proc_frame, tracker, hands, self.w, clahe_active=self.clahe_applied)
