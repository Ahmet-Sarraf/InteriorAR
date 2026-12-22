"""
Ana Sayfa (Ev Paketleri) Ekranı Modülü
Uygulama açıldığında kullanıcının mevcut ev paketlerini görmesini, yeni bir 6 odalı
ev paketi oluşturmasını veya mevcut bir pakete girmesini yalnızca sağ el hava faresiyle sağlar.
"""

import math
import time
import cv2
import numpy as np
from src.draw_utils import blend_rect
from src.gesture import DwellTimer
from src.house_packages import HousePackageManager
from src.pointer_filter import (
    MenuPointerTracker,
    build_studio_backdrop,
    draw_menu_pill,
    draw_menu_pip,
)
from src.room import VirtualRoom
from src.text_renderer import get_text_size, put_text


# 6 odanın küçük önizleme mozaikleri için ortak önbellek (uygulama boyunca bir kez çizilir)
_MINI_ROOM_THUMBS = {}


class HomeScreen:
    """Açılışta ev paketlerini ve '+ Yeni Paket Oluştur' kartını sunan el kontrollü ana sayfa."""

    # Seçim bekleme süresi, ekran geçişi koruma süresi ve sayfa başına 3x2 kart sınırı
    DWELL_SECONDS = 1.80
    STARTUP_GUARD_SECONDS = 0.90
    CREATE_ACTION_ID = "__CREATE_PACKAGE__"
    PAGE_PREV_ID = "__PAGE_PREV__"
    PAGE_NEXT_ID = "__PAGE_NEXT__"
    SLOTS_PER_PAGE = 6

    def __init__(self, base_dir, w=1280, h=720, startup_guard=True):
        """Ana sayfa ekranını, paket yöneticisini, imleç filtresini ve kart düzenini başlatır."""
        self.base_dir = base_dir
        self.w = int(w)
        self.h = int(h)
        self.manager = HousePackageManager(base_dir=base_dir)
        self._pointer = MenuPointerTracker(w=self.w, h=self.h)
        self.cursor = self._pointer.cursor
        self.dwell_timer = DwellTimer(target_time=self.DWELL_SECONDS, max_drift_px=34)

        self.cursor_pos = None
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.hovered_target_id = None
        self.clahe_applied = False

        # Ekran yeni açıldığında anlık çimdik/bekleme tetiklenmesini engelleyen koruma zaman damgası
        self._startup_guard_until = (time.time() + self.STARTUP_GUARD_SECONDS) if startup_guard else 0.0

        self.page = 0
        self.packages = []
        self.cards = []
        self.nav_buttons = []
        self._bg_cache = build_studio_backdrop(self.w, self.h)
        self._ensure_mini_thumbs()
        self.refresh(reset_guard=False)

    @property
    def was_pinching_prev(self):
        """Ekran geçişlerinde çimdik kenar tetikleme durumunu paylaşmak için önceki çimdik bilgisini döner."""
        return self._pointer.was_pinching_prev

    @was_pinching_prev.setter
    def was_pinching_prev(self, value):
        self._pointer.was_pinching_prev = bool(value)

    @staticmethod
    def _ensure_mini_thumbs():
        """Tüm ev paket kartlarında kullanılacak 6 küçük oda önizlemesini tek seferde üretir."""
        if _MINI_ROOM_THUMBS:
            return
        for preset in VirtualRoom.get_presets():
            rid = preset["id"]
            room = VirtualRoom(room_id=rid)
            full = room.create_isometric_studio(1280, 720)
            # Alt damga yazısı ve üst boşluk dışarıda kalacak biçimde kırpıp mozaik boyutuna ölçekle
            cropped = full[70:668, 0:1280]
            _MINI_ROOM_THUMBS[rid] = cv2.resize(cropped, (114, 78), interpolation=cv2.INTER_AREA)

    def refresh(self, reset_guard=True):
        """Diskteki ev paketlerini yeniden tarar ve mevcut sayfanın kartlarını günceller."""
        self.packages = self.manager.list_packages()
        total_items = 1 + len(self.packages)  # 0. slot her zaman "Yeni Paket Oluştur"
        total_pages = max(1, int(math.ceil(total_items / float(self.SLOTS_PER_PAGE))))
        self.page = max(0, min(self.page, total_pages - 1))
        self._build_page_layout(total_pages)
        self.dwell_timer.reset()
        self.hovered_target_id = None
        if reset_guard:
            self._startup_guard_until = time.time() + self.STARTUP_GUARD_SECONDS
            self._pointer.reset_motion()

    def _build_page_layout(self, total_pages):
        """İlk yuvaya 'Yeni Paket Oluştur' kartını yerleştirip aktif sayfanın 3x2 ızgara ve gezinme butonlarını hesaplar."""
        all_entries = [{"kind": "create", "id": self.CREATE_ACTION_ID}]
        for pkg in self.packages:
            all_entries.append({"kind": "package", "id": pkg["id"], "pkg": pkg})

        start_idx = self.page * self.SLOTS_PER_PAGE
        page_entries = all_entries[start_idx : start_idx + self.SLOTS_PER_PAGE]

        cols = 3
        card_w = 376
        card_h = 244
        gap_x = 28
        gap_y = 18
        total_w = cols * card_w + (cols - 1) * gap_x
        start_x = (self.w - total_w) // 2
        start_y = 152

        self.cards = []
        for idx, entry in enumerate(page_entries):
            row = idx // cols
            col = idx % cols
            x1 = start_x + col * (card_w + gap_x)
            y1 = start_y + row * (card_h + gap_y)
            x2 = x1 + card_w
            y2 = y1 + card_h

            card = dict(entry)
            card["bbox"] = (x1, y1, x2, y2)
            self.cards.append(card)

        self.nav_buttons = []
        if total_pages > 1:
            nav_y1, nav_y2 = 664, 696
            if self.page > 0:
                self.nav_buttons.append({
                    "id": self.PAGE_PREV_ID,
                    "label": "<< ÖNCEKİ SAYFA",
                    "bbox": (48, nav_y1, 224, nav_y2),
                })
            if self.page < total_pages - 1:
                self.nav_buttons.append({
                    "id": self.PAGE_NEXT_ID,
                    "label": "SONRAKİ SAYFA >>",
                    "bbox": (self.w - 224, nav_y1, self.w - 48, nav_y2),
                })

    def find_target_at(self, pt):
        """Verilen ekran noktasının (x, y) üzerinde bulunduğu paket kartını veya sayfa butonunu döner."""
        if pt is None:
            return None
        cx, cy = pt
        for card in self.cards:
            x1, y1, x2, y2 = card["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return card
        for nav in self.nav_buttons:
            x1, y1, x2, y2 = nav["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return {"kind": "nav", "id": nav["id"], "bbox": nav["bbox"]}
        return None

    def _activate_target(self, target):
        """Seçilen kartı veya sayfa geçiş butonunu çalıştırır; paket açılacaksa olay demeti döner."""
        kind = target["kind"]
        tid = target["id"]
        if kind == "create":
            new_pkg = self.manager.create_package()
            self.page = 0
            self.refresh(reset_guard=True)
            return ("OPEN_PACKAGE", new_pkg["id"])
        if kind == "package":
            return ("OPEN_PACKAGE", tid)
        if kind == "nav":
            if tid == self.PAGE_PREV_ID and self.page > 0:
                self.page -= 1
            elif tid == self.PAGE_NEXT_ID:
                self.page += 1
            self.refresh(reset_guard=False)
            # Sayfa değişimi sonrası çift geçişi önlemek için kısa bekleme süresi uygula
            self._startup_guard_until = time.time() + 0.25
        return None

    def update(self, right_hand, tracker, now=None):
        """
        Sağ el hava faresi girdisini işler.
        Bir paket oluşturulduğunda veya seçildiğinde ("OPEN_PACKAGE", package_id), aksi halde None döner.
        """
        now_t = time.time() if now is None else float(now)
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.hovered_target_id = None

        cursor_pos, is_pinching, pinch_clicked, hand_moving = self._pointer.sample(right_hand, tracker)
        self.cursor_pos = cursor_pos
        if cursor_pos is None:
            self.dwell_timer.reset()
            return None

        hovered = self.find_target_at(self.cursor_pos)
        if hovered is None:
            self.dwell_timer.reset()
            self.cursor_state = "GRAB" if is_pinching else "DEFAULT"
            return None

        self.hovered_target_id = hovered["id"]
        guard_passed = now_t >= self._startup_guard_until

        # Koruma süresi dolduysa sabit çimdik anında hedefi tetikler
        if pinch_clicked and guard_passed:
            self.dwell_timer.reset()
            return self._activate_target(hovered)

        # Çimdik yoksa ve el sabit duruyorsa bekleme (dwell) sayacını ilerlet
        if not is_pinching and guard_passed and not hand_moving:
            self.cursor_state = "DWELL"
            prog, trig = self.dwell_timer.update(self.cursor_pos, hovered["id"])
            self.dwell_progress = prog
            if trig:
                self.dwell_timer.reset()
                return self._activate_target(hovered)
        else:
            self.cursor_state = "GRAB" if is_pinching else "HOVER"
            self.dwell_timer.reset()

        return None

    def render(self, proc_frame=None, tracker=None, hands=None, fps=60.0):
        """Ana sayfayı, paket kartlarını, sayfalama butonlarını, canlı kamerayı ve imleci çizer."""
        frame = self._bg_cache.copy()
        self._draw_header(frame, fps)
        self._draw_cards(frame)
        self._draw_nav_and_footer(frame)
        self._draw_pip(frame, proc_frame, tracker, hands)

        if self.cursor_pos is not None:
            self.cursor.draw(frame, state=self.cursor_state, progress=self.dwell_progress)
        return frame

    def _draw_header(self, frame, fps):
        """Üst durum çubuğunu, FPS göstergesini ve ana sayfa bilgilendirme bandını çizer."""
        bar_h = 46
        blend_rect(frame, 0, 0, self.w, bar_h, (18, 20, 26), 0.88)
        cv2.line(frame, (0, bar_h), (self.w, bar_h), (0, 215, 255), 2)

        put_text(frame, "InteriorAR Studio", (18, 31), 0.68, (255, 255, 255), 2)
        put_text(frame, "|  ANA SAYFA  •  EV PAKETLERİ", (240, 30), 0.52, (0, 240, 255), 2)
        put_text(frame, f"{int(fps)} FPS", (self.w - 102, 30), 0.54, (0, 255, 120), 2)

        bx1, by1, bx2, by2 = 48, 56, self.w - 202, 138
        blend_rect(frame, bx1, by1, bx2, by2, (24, 28, 38), 0.90)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (65, 82, 104), 1, cv2.LINE_AA)

        pkg_count = len(self.packages)
        title_str = (
            f"Ev Paketleriniz ({pkg_count} Paket) — Yeni paket oluşturun veya bir eve girin"
            if pkg_count > 0
            else "Hoş geldiniz! Başlamak için ilk 6 odalı Ev Paketinizi oluşturun"
        )
        put_text(frame, title_str, (bx1 + 16, by1 + 31), 0.50, (240, 244, 250), 2)
        put_text(
            frame,
            "Her ev paketi 6 odanın tamamını içerir ve tasarımları ayrı saklar. Sağ elle kart üzerinde 1.8 sn bekleyin veya sabit çimdik yapın.",
            (bx1 + 16, by1 + 61),
            0.35,
            (165, 190, 212),
            1,
        )

    def _draw_cards(self, frame):
        """Mevcut sayfadaki oluşturma ve ev paketi kartlarını sırayla çizer."""
        for card in self.cards:
            if card["kind"] == "create":
                self._draw_create_card(frame, card)
            else:
                self._draw_package_card(frame, card)

    def _draw_create_card(self, frame, card):
        """Yeni 6 odalı ev paketi oluşturan '+' aksiyon kartını ve bekleme ilerleme çubuğunu çizer."""
        x1, y1, x2, y2 = card["bbox"]
        is_hov = card["id"] == self.hovered_target_id

        bg_col = (22, 54, 62) if is_hov else (18, 36, 44)
        border_col = (0, 255, 200) if is_hov else (0, 175, 205)
        blend_rect(frame, x1, y1, x2, y2, bg_col, 0.94)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if is_hov else 1, cv2.LINE_AA)

        # İç görsel alan ve + simgesi
        px1, py1, px2, py2 = x1 + 10, y1 + 10, x2 - 10, y1 + 170
        blend_rect(frame, px1, py1, px2, py2, (16, 42, 50) if is_hov else (14, 28, 36), 0.92)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 220, 200) if is_hov else (36, 86, 102), 1, cv2.LINE_AA)

        self._draw_pill(frame, px1 + 8, py1 + 8, "6 ODA DAHİL", (16, 62, 54), (0, 240, 190), (185, 255, 235))

        cx = (px1 + px2) // 2
        cy = (py1 + py2) // 2 + 4
        r = 34 if is_hov else 30
        cv2.circle(frame, (cx, cy), r, (0, 245, 195) if is_hov else (0, 195, 220), 2, cv2.LINE_AA)
        cv2.line(frame, (cx - 15, cy), (cx + 15, cy), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 15), (cx, cy + 15), (255, 255, 255), 3, cv2.LINE_AA)

        title_y = py2 + 28
        put_text(frame, "+ Yeni Paket Oluştur", (x1 + 14, title_y), 0.54, (255, 255, 255), 2)
        put_text(
            frame,
            "Eski paketler korunur • 6 oda sıfırdan eklenir",
            (x1 + 14, y2 - 18),
            0.35,
            (175, 225, 230),
            1,
        )

        if is_hov and self.dwell_progress > 0.0:
            fill_w = int((x2 - x1 - 4) * min(1.0, self.dwell_progress))
            if fill_w > 0:
                cv2.rectangle(frame, (x1 + 2, y2 - 6), (x1 + 2 + fill_w, y2 - 2), (0, 245, 185), -1)

    def _draw_package_card(self, frame, card):
        """Kayıtlı bir ev paketini 3x2 oda mozaiği, kayıt rozeti, eşya sayısı ve tarih bilgisiyle çizer."""
        x1, y1, x2, y2 = card["bbox"]
        pkg = card["pkg"]
        is_hov = card["id"] == self.hovered_target_id

        bg_col = (34, 42, 56) if is_hov else (24, 27, 35)
        border_col = (0, 240, 255) if is_hov else (62, 68, 84)
        blend_rect(frame, x1, y1, x2, y2, bg_col, 0.94)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if is_hov else 1, cv2.LINE_AA)

        # 3x2 oda mozaik önizlemesi
        px1, py1 = x1 + 10, y1 + 10
        cell_w, cell_h, gap = 114, 78, 6
        designed_set = set(pkg["designed_rooms"])
        presets = VirtualRoom.get_presets()
        for r_idx, preset in enumerate(presets):
            row = r_idx // 3
            col = r_idx % 3
            tx = px1 + col * (cell_w + gap)
            ty = py1 + row * (cell_h + gap)
            thumb = _MINI_ROOM_THUMBS.get(preset["id"])
            if thumb is not None:
                # Tasarlanmış odalar parlak ve yeşil çerçeveli, boş odalar ise karartılmış gösterilir
                is_done = preset["id"] in designed_set
                tile = thumb if is_done else (thumb * 0.62).astype(np.uint8)
                frame[ty : ty + cell_h, tx : tx + cell_w] = tile
                tile_bdr = (80, 235, 140) if is_done else (48, 56, 70)
                cv2.rectangle(frame, (tx, ty), (tx + cell_w, ty + cell_h), tile_bdr, 2 if is_done else 1, cv2.LINE_AA)
                if is_done:
                    cv2.circle(frame, (tx + cell_w - 10, ty + 10), 5, (80, 235, 140), -1, cv2.LINE_AA)

        # Üst sağ ilerleme rozeti
        done_cnt = pkg["designed_count"]
        tot_cnt = pkg["total_rooms"]
        badge_lbl = f"{done_cnt}/{tot_cnt} ODA KAYITLI" if done_cnt > 0 else "YENİ PAKET • 6 ODA"
        (tw, _), _ = get_text_size(badge_lbl, 0.30, 1)
        if done_cnt > 0:
            self._draw_pill(frame, x2 - 16 - tw - 14, py1 + 6, badge_lbl, (18, 56, 32), (80, 235, 140), (190, 255, 210))
        else:
            self._draw_pill(frame, x2 - 16 - tw - 14, py1 + 6, badge_lbl, (24, 34, 48), (95, 130, 165), (185, 215, 240))

        title_y = py1 + 2 * cell_h + gap + 26
        put_text(frame, pkg["name"], (x1 + 14, title_y), 0.54, (255, 255, 255) if is_hov else (232, 236, 244), 2)

        items_lbl = f"{pkg['total_items']} Eşya"
        (iw, ih), _ = get_text_size(items_lbl, 0.33, 1)
        ix2 = x2 - 12
        ix1 = ix2 - iw - 14
        iy1 = title_y - ih - 4
        iy2 = title_y + 5
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (20, 32, 44), -1)
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (0, 185, 215) if is_hov else (64, 82, 102), 1, cv2.LINE_AA)
        put_text(frame, items_lbl, (ix1 + 7, title_y - 1), 0.33, (150, 230, 250), 1)

        sub = f"Son kayıt: {pkg['updated_at']}" if pkg["updated_at"] else "6 oda tasarıma hazır"
        put_text(frame, sub, (x1 + 14, y2 - 16), 0.34, (175, 188, 205), 1)

        if is_hov and self.dwell_progress > 0.0:
            fill_w = int((x2 - x1 - 4) * min(1.0, self.dwell_progress))
            if fill_w > 0:
                cv2.rectangle(frame, (x1 + 2, y2 - 6), (x1 + 2 + fill_w, y2 - 2), (0, 245, 185), -1)

    @staticmethod
    def _draw_pill(frame, x1, y1, text, bg_col, border_col, text_col):
        """Kart köşeleri için yarı saydam rozet etiketi çizer."""
        draw_menu_pill(frame, x1, y1, text, bg_col, border_col, text_col, alpha=0.90)

    def _draw_nav_and_footer(self, frame):
        """Çoklu sayfa gezinme butonlarını ve alt kısım el kontrol ipucu metnini çizer."""
        for nav in self.nav_buttons:
            x1, y1, x2, y2 = nav["bbox"]
            is_hov = nav["id"] == self.hovered_target_id
            bg = (36, 48, 66) if is_hov else (24, 28, 38)
            bdr = (0, 240, 255) if is_hov else (70, 84, 104)
            blend_rect(frame, x1, y1, x2, y2, bg, 0.92)
            cv2.rectangle(frame, (x1, y1), (x2, y2), bdr, 2 if is_hov else 1, cv2.LINE_AA)
            (tw, _), _ = get_text_size(nav["label"], 0.37, 1)
            put_text(frame, nav["label"], ((x1 + x2 - tw) // 2, y1 + 22), 0.37, (0, 245, 255) if is_hov else (210, 220, 232), 1)
            if is_hov and self.dwell_progress > 0.0:
                fill_w = int((x2 - x1 - 4) * min(1.0, self.dwell_progress))
                if fill_w > 0:
                    cv2.rectangle(frame, (x1 + 2, y2 - 4), (x1 + 2 + fill_w, y2 - 1), (0, 245, 185), -1)

        total_items = 1 + len(self.packages)
        total_pages = max(1, int(math.ceil(total_items / float(self.SLOTS_PER_PAGE))))
        page_str = f"   •   Sayfa {self.page + 1}/{total_pages}" if total_pages > 1 else ""
        hint = f"SAĞ EL: Paket seçin veya yeni paket oluşturun (1.8 sn bekle / çimdik){page_str}   •   ÇIKIŞ: El Salla / Q / ESC"
        (tw, _), _ = get_text_size(hint, 0.37, 1)
        put_text(frame, hint, ((self.w - tw) // 2, self.h - 14), 0.37, (145, 160, 178), 1)

    def _draw_pip(self, frame, proc_frame, tracker, hands):
        """Sağ üst köşeye canlı kamera önizlemesini ve el iskeleti çizimini (PiP) yerleştirir."""
        draw_menu_pip(frame, proc_frame, tracker, hands, self.w, clahe_active=self.clahe_applied)
