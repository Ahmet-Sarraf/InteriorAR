"""
Başlangıç Oda Seçim Ekranı Modülü
Uygulama açıldığında kullanıcının tasarlamak istediği oda profilini yalnızca sağ el
hava faresi (çimdik veya 0.9 sn bekleme) ile seçmesini sağlar.
"""

import time
import cv2
import numpy as np
from src.cursor import AirCursor
from src.draw_utils import blend_rect
from src.gesture import DwellTimer
from src.room import VirtualRoom
from src.templates import SceneHistory
from src.text_renderer import get_text_size, put_text
from src.ui import UIOverlay


class RoomSelector:
    """Açılışta 6 farklı oda profilini 3B önizlemeli kartlar halinde sunan el kontrollü seçici."""

    DWELL_SECONDS = 0.90
    STARTUP_GUARD_SECONDS = 0.45

    def __init__(self, base_dir, w=1280, h=720, startup_guard=True):
        self.base_dir = base_dir
        self.w = int(w)
        self.h = int(h)
        self.cursor = AirCursor()
        self.dwell_timer = DwellTimer(target_time=self.DWELL_SECONDS, max_drift_px=55)

        self.cursor_pos = None
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.hovered_card_id = None
        self.selected_room_id = None
        self.clahe_applied = False

        self.was_pinching_prev = False
        self._pinch_streak = 0
        self._pointing_vec = None
        self._prev_pinch_dist = None
        self._startup_guard_until = (time.time() + self.STARTUP_GUARD_SECONDS) if startup_guard else 0.0

        self.cards = self._build_cards()
        self._bg_cache = self._build_background()

    def _build_background(self):
        bg = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        y_norm = (np.arange(self.h, dtype=np.float32) / float(self.h))[:, np.newaxis]
        x_norm = ((np.arange(self.w, dtype=np.float32) - self.w * 0.5) / (self.w * 0.5))[np.newaxis, :]
        vig = np.clip(1.0 - 0.28 * (x_norm ** 2 + (y_norm - 0.5) ** 2), 0.68, 1.04)
        bg[:, :, 0] = np.clip((18.0 + y_norm * 10.0) * vig, 0, 255).astype(np.uint8)
        bg[:, :, 1] = np.clip((20.0 + y_norm * 11.0) * vig, 0, 255).astype(np.uint8)
        bg[:, :, 2] = np.clip((26.0 + y_norm * 12.0) * vig, 0, 255).astype(np.uint8)
        return bg

    def _build_cards(self):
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

            cards.append({
                "id": preset["id"],
                "title": preset["title"],
                "subtitle": preset["subtitle"],
                "badge": preset.get("badge"),
                "dim_label": dim_label,
                "has_saved": SceneHistory.has_saved_design(self.base_dir, preset["id"]),
                "bbox": (x1, y1, x2, y2),
                "preview": preview,
            })
        return cards

    @staticmethod
    def _render_room_preview(room_id, thumb_w, thumb_h):
        room = VirtualRoom(room_id=room_id)
        full = room.create_isometric_studio(1280, 720)
        # Damga metni dışarıda kalacak ve 1:1 oran korunacak şekilde tüm odaları aynı kadrajdan kırp
        cropped = full[70:668, 0:1280]
        return cv2.resize(cropped, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

    def find_card_at(self, pt):
        if pt is None:
            return None
        cx, cy = pt
        for card in self.cards:
            x1, y1, x2, y2 = card["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return card
        return None

    def update(self, right_hand, tracker, now=None):
        """Sağ el hava faresi girdisini işler; bir oda seçildiğinde room_id, aksi halde None döner."""
        now_t = time.time() if now is None else float(now)
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.hovered_card_id = None

        if right_hand is None or tracker is None:
            self.cursor_pos = None
            self.was_pinching_prev = False
            self._pinch_streak = 0
            self._pointing_vec = None
            self._prev_pinch_dist = None
            self.dwell_timer.reset()
            return self.selected_room_id

        raw_pinching, _, _, pinch_dist = tracker.get_pinch(
            right_hand,
            threshold_px=36,
            adaptive=True,
            was_pinching=self.was_pinching_prev,
        )
        palm_sz = tracker.get_hand_depth_size(right_hand) if hasattr(tracker, "get_hand_depth_size") else 110.0
        safe_psz = max(25.0, float(palm_sz))

        ix, iy = float(right_hand[8][0]), float(right_hand[8][1])
        kx = 0.5 * (float(right_hand[5][0]) + float(right_hand[9][0]))
        ky = 0.5 * (float(right_hand[5][1]) + float(right_hand[9][1]))
        curr_off = (ix - kx, iy - ky)

        pinch_closing = (
            self._prev_pinch_dist is not None
            and (pinch_dist - self._prev_pinch_dist) < -2.0
            and (pinch_dist / safe_psz) < 0.48
        )
        in_pinch = raw_pinching or self.was_pinching_prev or pinch_closing
        if self._pointing_vec is None:
            self._pointing_vec = curr_off
        elif not in_pinch:
            self._pointing_vec = (
                0.15 * self._pointing_vec[0] + 0.85 * curr_off[0],
                0.15 * self._pointing_vec[1] + 0.85 * curr_off[1],
            )
        self._prev_pinch_dist = pinch_dist

        raw_cx = kx + self._pointing_vec[0]
        raw_cy = ky + self._pointing_vec[1]
        if not isinstance(tracker, type):
            x_min, x_max = self.w * 0.16, self.w * 0.88
            y_min, y_max = self.h * 0.10, self.h * 0.84
            raw_cx = max(0.0, min(float(self.w - 1), (raw_cx - x_min) / max(1.0, x_max - x_min) * self.w))
            raw_cy = max(0.0, min(float(self.h - 1), (raw_cy - y_min) / max(1.0, y_max - y_min) * self.h))

        self.cursor_pos = self.cursor.update((raw_cx, raw_cy))

        if raw_pinching:
            self._pinch_streak += 1
        else:
            self._pinch_streak = 0
        is_pinching = self._pinch_streak >= 2
        pinch_clicked = is_pinching and not self.was_pinching_prev
        self.was_pinching_prev = is_pinching

        hovered = self.find_card_at(self.cursor_pos)
        if hovered is None:
            self.dwell_timer.reset()
            self.cursor_state = "GRAB" if is_pinching else "DEFAULT"
            return self.selected_room_id

        self.hovered_card_id = hovered["id"]
        guard_passed = now_t >= self._startup_guard_until

        if pinch_clicked and guard_passed:
            self.selected_room_id = hovered["id"]
            self.dwell_timer.reset()
            return self.selected_room_id

        if not is_pinching and guard_passed:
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
        """Oda seçim ekranını, 3B oda önizleme kartlarını, canlı kamerayı ve imleci çizer."""
        frame = self._bg_cache.copy()
        self._draw_header(frame, fps)
        self._draw_cards(frame)
        self._draw_footer(frame)
        self._draw_pip(frame, proc_frame, tracker, hands)

        if self.cursor_pos is not None:
            self.cursor.draw(frame, state=self.cursor_state, progress=self.dwell_progress)
        return frame

    def _draw_header(self, frame, fps):
        bar_h = 46
        blend_rect(frame, 0, 0, self.w, bar_h, (18, 20, 26), 0.88)
        cv2.line(frame, (0, bar_h), (self.w, bar_h), (0, 215, 255), 2)

        put_text(frame, "InteriorAR Studio", (18, 31), 0.68, (255, 255, 255), 2)
        put_text(frame, "|  ODA SEÇİMİ", (240, 30), 0.54, (0, 240, 255), 2)
        put_text(frame, f"{int(fps)} FPS", (self.w - 102, 30), 0.54, (0, 255, 120), 2)

        bx1, by1, bx2, by2 = 48, 56, self.w - 202, 138
        blend_rect(frame, bx1, by1, bx2, by2, (24, 28, 38), 0.90)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (65, 82, 104), 1, cv2.LINE_AA)
        put_text(
            frame,
            "Başlamak için tasarlamak istediğiniz odayı seçin",
            (bx1 + 16, by1 + 31),
            0.52,
            (240, 244, 250),
            2,
        )
        put_text(
            frame,
            "Her odanın kendine özgü boyutu ve mimarisi vardır. Sağ elle kart üzerinde 0.9 sn bekleyin veya çimdik yapın.",
            (bx1 + 16, by1 + 61),
            0.37,
            (165, 190, 212),
            1,
        )

    def _draw_cards(self, frame):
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
                lbl = "KAYITLI"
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
        (tw, th), _ = get_text_size(text, 0.30, 1)
        x2 = x1 + tw + 14
        y2 = y1 + th + 9
        blend_rect(frame, x1, y1, x2, y2, bg_col, 0.88)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 1, cv2.LINE_AA)
        put_text(frame, text, (x1 + 7, y2 - 4), 0.30, text_col, 1)

    def _draw_footer(self, frame):
        hint = "SAĞ EL: Oda kartını seçin (Çimdik veya 0.9 sn bekle)   •   ÇIKIŞ: Q / ESC"
        (tw, _), _ = get_text_size(hint, 0.38, 1)
        put_text(frame, hint, ((self.w - tw) // 2, self.h - 18), 0.38, (145, 160, 178), 1)

    def _draw_pip(self, frame, proc_frame, tracker, hands):
        if tracker is not None and proc_frame is not None:
            pip_view = cv2.resize(proc_frame, (336, 172), interpolation=cv2.INTER_LINEAR)
            tracker.draw_landmarks(pip_view, hands=hands, source_shape=frame.shape[:2])
            UIOverlay.draw_pip_camera(
                frame,
                pip_view,
                pos=(self.w - 186, 54),
                size=(168, 86),
                clahe_active=self.clahe_applied,
            )
