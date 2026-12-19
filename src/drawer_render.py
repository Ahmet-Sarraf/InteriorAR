"""Çekmece tutamağı, katalog kontrolleri, sol/sağ boş kaydırma bölgeleri ve kart çizimi."""

import cv2
import numpy as np
from src.catalog import AssetCatalog
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size


class DrawerRender:
    """FurnitureDrawer için alt panel, kategori çipleri, kartlar ve kaydırma çubuğu çizim mixin sınıfı."""

    def draw(self, frame, cursor_pos=None):
        """Çekmece gövdesini, kategori çiplerini, orta kart alanını ve sol/sağ kaydırma bölgelerini çizer."""
        # Açılma/kapanma yüksekliğini üstel yumuşatma ile animasyonlu güncelle
        target_h = float(self.max_height) if self.is_open else 0.0
        self.current_height = 0.82 * self.current_height + 0.18 * target_h

        self._draw_tab(frame, cursor_pos)
        if self.current_height <= 10:
            return

        drawer_top = self.h - int(self.current_height)
        blend_rect(frame, 0, drawer_top, self.w, self.h, (16, 18, 24), 0.93)
        cv2.line(frame, (0, drawer_top), (self.w, drawer_top), (0, 215, 255), 2, cv2.LINE_AA)
        self._draw_catalog_controls(frame, cursor_pos, drawer_top)
        self._draw_cards(frame, cursor_pos, drawer_top)
        self._draw_side_scroll_zones(frame, cursor_pos, drawer_top)
        self._draw_scrollbar(frame)

    def _draw_tab(self, frame, cursor_pos):
        """Çekmecenin üst kenarına yapışık aç/kapa kulakçığını (tab) çizer."""
        tab_w = 285
        tab_h = 28
        tab_x = (self.w - tab_w) // 2
        tab_y = int(self.h - self.current_height - tab_h)

        tab_hovered = self.check_tab_click(cursor_pos)
        tab_bg = (35, 40, 50) if tab_hovered else (24, 26, 32)
        blend_rect(frame, tab_x, tab_y, tab_x + tab_w, tab_y + tab_h, tab_bg, 0.9)

        tab_border = (0, 230, 255) if tab_hovered else (75, 80, 95)
        cv2.rectangle(frame, (tab_x, tab_y), (tab_x + tab_w, tab_y + tab_h), tab_border, 1, cv2.LINE_AA)

        count_text = f" ({len(self.filtered_items)} Eşya)"
        tab_text = " [ v ÇEKMECEYİ KAPAT ] " if self.is_open else f" [ ^ MOBİLYA ÇEKMECESİ{count_text} ] "
        text_col = (0, 230, 255) if tab_hovered else (200, 205, 215)
        put_text(frame, tab_text, (tab_x + 12, tab_y + 19), 0.40, text_col, 1)

    def _draw_catalog_controls(self, frame, cursor_pos, drawer_top):
        """Kategori filtre şeridini ve sağ üst sayfalama düğmelerini çizer, tıklama kutularını sıfırlar."""
        chip_y = drawer_top + 8
        chip_h = 24
        self.category_chips = []
        self.nav_buttons = []
        self._draw_categories(frame, cursor_pos, chip_y, chip_h)
        nav_start_x = self.w - 222
        self._draw_pagination(frame, cursor_pos, chip_y, chip_h, nav_start_x)

    def _draw_categories(self, frame, cursor_pos, chip_y, chip_h):
        """Tüm kategori filtre çiplerini eşya sayılarıyla çizer ve tıklama alanlarını kaydeder."""
        curr_chip_x = self.padding_x
        cat_counts = self._get_category_counts()

        for cat in AssetCatalog.CATEGORIES:
            cat_count = cat_counts.get(cat, 0)
            cat_label = f"{cat} ({cat_count})"
            text_size, _ = get_text_size(cat_label, 0.34, 1)
            chip_w = text_size[0] + 12

            is_active = (cat == self.active_category)
            is_chip_hovered = False
            if cursor_pos:
                cx, cy = cursor_pos
                is_chip_hovered = (curr_chip_x <= cx <= curr_chip_x + chip_w and chip_y <= cy <= chip_y + chip_h)

            chip_bg = (0, 140, 160) if is_active else ((36, 42, 54) if is_chip_hovered else (22, 24, 30))
            chip_border = (0, 230, 255) if (is_active or is_chip_hovered) else (60, 65, 75)

            cv2.rectangle(frame, (curr_chip_x, chip_y), (curr_chip_x + chip_w, chip_y + chip_h), chip_bg, -1)
            cv2.rectangle(frame, (curr_chip_x, chip_y), (curr_chip_x + chip_w, chip_y + chip_h), chip_border, 1, cv2.LINE_AA)
            chip_txt_col = (255, 255, 255) if is_active else ((0, 230, 255) if is_chip_hovered else (180, 185, 195))
            put_text(frame, cat_label, (curr_chip_x + 6, chip_y + 17), 0.34, chip_txt_col, 1)

            self.category_chips.append({
                "name": cat,
                "bbox": (curr_chip_x, chip_y, curr_chip_x + chip_w, chip_y + chip_h),
            })
            curr_chip_x += chip_w + 5
        return curr_chip_x

    def _draw_pagination(self, frame, cursor_pos, chip_y, chip_h, nav_start_x):
        """Önceki/Sonraki sayfa düğmelerini ve güncel sayfa göstergesini (örn. 2/5) çizer."""
        vx1, vx2 = self._viewport_bounds()
        viewport_w = max(1.0, float(vx2 - vx1))
        max_scr = self._max_scroll()
        total_pages = max(1, int(np.ceil((max_scr + viewport_w) / viewport_w)))
        curr_page = min(total_pages, int(round(self.scroll_x / max(1.0, viewport_w * 0.85))) + 1)

        nav_specs = [
            ("PAGE_PREV", "<< Önceki"),
            ("PAGE_NEXT", "Sonraki >>"),
        ]
        nav_x = nav_start_x
        for action_id, lbl in nav_specs:
            (tw, _), _ = get_text_size(lbl, 0.36, 1)
            bw = tw + 16
            is_hov = False
            if cursor_pos:
                cx, cy = cursor_pos
                is_hov = (nav_x <= cx <= nav_x + bw and chip_y <= cy <= chip_y + chip_h)
            bg = (42, 52, 68) if is_hov else (26, 30, 38)
            bdr = (0, 230, 255) if is_hov else (75, 85, 105)
            cv2.rectangle(frame, (nav_x, chip_y), (nav_x + bw, chip_y + chip_h), bg, -1)
            cv2.rectangle(frame, (nav_x, chip_y), (nav_x + bw, chip_y + chip_h), bdr, 1, cv2.LINE_AA)
            put_text(frame, lbl, (nav_x + 8, chip_y + 17), 0.36, (0, 235, 255) if is_hov else (210, 215, 225), 1)
            self.nav_buttons.append({
                "action": action_id,
                "bbox": (nav_x, chip_y, nav_x + bw, chip_y + chip_h),
            })
            nav_x += bw + 8

        page_lbl = f"{curr_page}/{total_pages}"
        put_text(frame, page_lbl, (nav_x + 2, chip_y + 17), 0.35, (150, 165, 185), 1)

    def _draw_cards(self, frame, cursor_pos, drawer_top):
        """Orta görünüm penceresine giren katalog kartlarını yatay kaydırmaya göre çizer."""
        vx1, vx2 = self._viewport_bounds()
        card_y = drawer_top + 42
        # İmleç yan kaydırma bölgelerindeyken kartların yanlışlıkla vurgulanmasını önle
        in_viewport = cursor_pos is not None and (vx1 < cursor_pos[0] < vx2)
        eff_cursor = cursor_pos if in_viewport else None

        for i, item in enumerate(self.filtered_items):
            card_x = int(vx1 + self.card_inner_pad + i * (self.card_w + self.card_gap) - self.scroll_x)
            # Görünüm penceresi tamamen dışında kalan kartları atla
            if card_x + self.card_w < vx1 - 4 or card_x > vx2 + 4:
                continue
            self._draw_card(frame, eff_cursor, card_x, card_y, item)

    def _draw_card(self, frame, cursor_pos, card_x, card_y, item):
        """Tek bir mobilya katalog kartının arka planını, çerçevesini, ikonunu ve adını çizer."""
        is_card_hovered = False
        if cursor_pos:
            cx, cy = cursor_pos
            is_card_hovered = (card_x <= cx <= card_x + self.card_w) and (card_y <= cy <= card_y + self.card_h)

        card_bg = (40, 48, 62) if is_card_hovered else (26, 28, 36)
        blend_rect(frame, card_x, card_y, card_x + self.card_w, card_y + self.card_h, card_bg, 0.9)

        card_border = (0, 255, 220) if is_card_hovered else (55, 60, 72)
        cv2.rectangle(frame, (card_x, card_y), (card_x + self.card_w, card_y + self.card_h), card_border, 1, cv2.LINE_AA)
        self._draw_card_thumbnail(frame, card_x, card_y, item)
        self._draw_card_name(frame, card_x, card_y, item)

    def _draw_card_thumbnail(self, frame, card_x, card_y, item):
        """Önbellekli 2B küçük resmi alfa kanalıyla harmanlayarak kartın üst ortasına yerleştirir."""
        icon = self.catalog.get_thumbnail(item, size=(58, 58))
        if icon is not None and icon.shape[0] > 0:
            iw, ih = icon.shape[1], icon.shape[0]
            ix = card_x + (self.card_w - iw) // 2
            iy = card_y + 10

            if 0 <= ix and ix + iw <= self.w and 0 <= iy and iy + ih <= self.h:
                if icon.shape[2] == 4:
                    alpha = icon[:, :, 3] / 255.0
                    for c in range(3):
                        frame[iy:iy + ih, ix:ix + iw, c] = (
                            alpha * icon[:, :, c] + (1.0 - alpha) * frame[iy:iy + ih, ix:ix + iw, c]
                        )
                else:
                    frame[iy:iy + ih, ix:ix + iw] = icon[:, :, :3]

    def _draw_card_name(self, frame, card_x, card_y, item):
        """Mobilya adını kart genişliğine sığacak şekilde 1 veya 2 satır olarak alt kısma yazar."""
        name_words = item["name"].split()
        if len(name_words) == 1:
            put_text(frame, name_words[0], (card_x + 6, card_y + self.card_h - 14), 0.34, (235, 235, 245), 1)
        else:
            line1 = name_words[0]
            line2 = " ".join(name_words[1:])
            if len(line2) > 15 and len(name_words) >= 3:
                line1 = " ".join(name_words[:2])
                line2 = " ".join(name_words[2:])
            put_text(frame, line1, (card_x + 6, card_y + self.card_h - 23), 0.33, (235, 235, 245), 1)
            put_text(frame, line2, (card_x + 6, card_y + self.card_h - 8), 0.32, (195, 205, 220), 1)

    def _draw_side_scroll_zones(self, frame, cursor_pos, drawer_top):
        """Sol ve sağda kartlardan arındırılmış boş kaydırma bölgelerini çizer (kart taşmalarını da temiz maskeler)."""
        vx1, vx2 = self._viewport_bounds()
        zy1 = drawer_top + 38
        zy2 = self.h - 2
        if zy2 <= zy1 + 10:
            return

        max_scr = self._max_scroll()
        can_left = self.scroll_x > 2.0
        can_right = self.scroll_x < max_scr - 2.0
        hov_dir = self.get_scroll_zone_dir(cursor_pos)

        zones = [
            (0, vx1, -1, can_left, "<<", "SOLA KAYDIR"),
            (vx2, self.w, 1, can_right, ">>", "SAĞA KAYDIR"),
        ]
        mid_y = (zy1 + zy2) // 2

        for x1, x2, z_dir, can_move, arrow, sub_lbl in zones:
            # Kart taşmalarını temiz kapatmak için önce opak taban, ardından kenar vurgusu çiz
            cv2.rectangle(frame, (x1, zy1), (x2, zy2), (16, 18, 24), -1)
            is_active = (hov_dir == z_dir) and can_move
            pad = 8
            bx1, by1 = x1 + pad, zy1 + 4
            bx2, by2 = x2 - pad, zy2 - 14

            if is_active:
                box_bg = (22, 64, 74)
                bdr_col = (0, 255, 200)
                txt_col = (0, 255, 210)
            elif can_move:
                box_bg = (22, 26, 35)
                bdr_col = (60, 74, 92)
                txt_col = (155, 195, 215)
            else:
                box_bg = (19, 21, 28)
                bdr_col = (40, 44, 54)
                txt_col = (75, 82, 95)

            cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_bg, -1)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), bdr_col, 2 if is_active else 1, cv2.LINE_AA)

            cx_box = (bx1 + bx2) // 2
            (aw, _), _ = get_text_size(arrow, 0.72, 2)
            put_text(frame, arrow, (cx_box - aw // 2, mid_y - 2), 0.72, txt_col, 2)
            (sw, _), _ = get_text_size(sub_lbl, 0.28, 1)
            put_text(frame, sub_lbl, (cx_box - sw // 2, mid_y + 22), 0.28, txt_col, 1)

    def _draw_scrollbar(self, frame):
        """Orta kart alanının altına mevcut kaydırma konumunu ve görünen oranı gösteren ince çubuğu çizer."""
        vx1, vx2 = self._viewport_bounds()
        max_scr = self._max_scroll()
        track_x1 = vx1 + self.card_inner_pad
        track_x2 = vx2 - self.card_inner_pad
        track_y1 = self.h - 14
        track_y2 = self.h - 6
        track_w = max(1, track_x2 - track_x1)

        cv2.rectangle(frame, (track_x1, track_y1), (track_x2, track_y2), (34, 38, 48), -1)
        cv2.rectangle(frame, (track_x1, track_y1), (track_x2, track_y2), (62, 70, 86), 1, cv2.LINE_AA)

        if max_scr <= 1.0:
            thumb_x1, thumb_x2 = track_x1, track_x2
        else:
            viewport_w = float(vx2 - vx1)
            total_w = max_scr + viewport_w
            thumb_w = max(48, int(track_w * (viewport_w / total_w)))
            ratio = max(0.0, min(1.0, self.scroll_x / max_scr))
            thumb_x1 = track_x1 + int(ratio * (track_w - thumb_w))
            thumb_x2 = thumb_x1 + thumb_w

        thumb_col = (0, 255, 190) if self.edge_scroll_dir != 0 else (0, 190, 235)
        cv2.rectangle(frame, (thumb_x1, track_y1), (thumb_x2, track_y2), thumb_col, -1)
