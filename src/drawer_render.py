"""Çekmece tutamağı, katalog kontrolleri ve kart çizimi."""

import cv2
import numpy as np
from src.catalog import AssetCatalog
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size

class DrawerRender:
    def draw(self, frame, cursor_pos=None):
        """Çekmece gövdesini, kategori çiplerini, arama kutusunu, sayfalama butonlarını ve kartları çizer."""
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
        self._draw_scroll_indicators(frame, drawer_top)

    def _draw_tab(self, frame, cursor_pos):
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
        tab_text = " [ v ÇEKMECEYİ KAPAT (D) ] " if self.is_open else f" [ ^ MOBİLYA ÇEKMECESİ{count_text} ] "
        text_col = (0, 230, 255) if tab_hovered else (200, 205, 215)
        put_text(frame, tab_text, (tab_x + 12, tab_y + 19), 0.40, text_col, 1)

    def _draw_catalog_controls(self, frame, cursor_pos, drawer_top):
        chip_y = drawer_top + 8
        chip_h = 24
        self.category_chips = []
        self.nav_buttons = []
        self.search_box_bbox = None
        self.clear_btn_bbox = None
        curr_chip_x = self._draw_categories(frame, cursor_pos, chip_y, chip_h)
        nav_start_x = self.w - 222
        self._draw_search(frame, cursor_pos, chip_y, chip_h, curr_chip_x + 6, nav_start_x)
        self._draw_pagination(frame, cursor_pos, chip_y, chip_h, nav_start_x)

    def _draw_categories(self, frame, cursor_pos, chip_y, chip_h):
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
                "bbox": (curr_chip_x, chip_y, curr_chip_x + chip_w, chip_y + chip_h)
            })
            curr_chip_x += chip_w + 5
        return curr_chip_x

    def _draw_search(self, frame, cursor_pos, chip_y, chip_h, search_x, nav_start_x):
        search_w = min(215, nav_start_x - search_x - 10)
        if search_w >= 85:
            is_search_hov = False
            if cursor_pos:
                cx, cy = cursor_pos
                is_search_hov = (search_x <= cx <= search_x + search_w and chip_y <= cy <= chip_y + chip_h)
            s_bg = (28, 42, 56) if self.search_active else ((32, 38, 48) if is_search_hov else (20, 22, 28))
            s_bdr = (0, 255, 200) if self.search_active else ((0, 220, 255) if is_search_hov else (70, 80, 96))
            cv2.rectangle(frame, (search_x, chip_y), (search_x + search_w, chip_y + chip_h), s_bg, -1)
            cv2.rectangle(frame, (search_x, chip_y), (search_x + search_w, chip_y + chip_h), s_bdr, 1, cv2.LINE_AA)
            if self.search_query:
                s_lbl = f"Ara: {self.search_query}" + ("|" if self.search_active else "")
                s_col = (240, 255, 255)
            elif self.search_active:
                s_lbl = "Yazın... (Enter: Bitir)"
                s_col = (0, 255, 200)
            else:
                s_lbl = "Ara (/) ..."
                s_col = (145, 155, 175)
            put_text(frame, s_lbl, (search_x + 8, chip_y + 17), 0.34, s_col, 1)
            self.search_box_bbox = (search_x, chip_y, search_x + search_w, chip_y + chip_h)

            if self.search_query:
                cl_x1 = search_x + search_w - 22
                cl_x2 = search_x + search_w - 2
                cv2.rectangle(frame, (cl_x1, chip_y + 2), (cl_x2, chip_y + chip_h - 2), (45, 35, 55), -1)
                put_text(frame, "X", (cl_x1 + 6, chip_y + 16), 0.33, (255, 150, 150), 1)
                self.clear_btn_bbox = (cl_x1, chip_y + 2, cl_x2, chip_y + chip_h - 2)

    def _draw_pagination(self, frame, cursor_pos, chip_y, chip_h, nav_start_x):
        max_scr = self._max_scroll()
        total_pages = max(1, int(np.ceil((max_scr + self.w) / float(self.w))))
        curr_page = min(total_pages, int(round(self.scroll_x / max(1.0, float(self.w) * 0.75))) + 1)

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
                "bbox": (nav_x, chip_y, nav_x + bw, chip_y + chip_h)
            })
            nav_x += bw + 8

        page_lbl = f"{curr_page}/{total_pages}"
        put_text(frame, page_lbl, (nav_x + 2, chip_y + 17), 0.35, (150, 165, 185), 1)

    def _draw_cards(self, frame, cursor_pos, drawer_top):
        card_y = drawer_top + 42
        if not self.filtered_items:
            empty_msg = f"'{self.search_query}' aramasıyla eşleşen eşya bulunamadı."
            (tw, _), _ = get_text_size(empty_msg, 0.44, 1)
            put_text(frame, empty_msg, ((self.w - tw) // 2, card_y + 68), 0.44, (170, 180, 200), 1)
        for i, item in enumerate(self.filtered_items):
            card_x = int(self.padding_x + i * (self.card_w + self.card_gap) - self.scroll_x)

            if card_x + self.card_w < -20 or card_x > self.w + 20:
                continue
            self._draw_card(frame, cursor_pos, card_x, card_y, item)

    def _draw_card(self, frame, cursor_pos, card_x, card_y, item):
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
        icon = self.catalog.get_thumbnail(item, size=(58, 58))
        if icon is not None and icon.shape[0] > 0:
            iw, ih = icon.shape[1], icon.shape[0]
            ix = card_x + (self.card_w - iw) // 2
            iy = card_y + 10

            if 0 <= ix and ix + iw <= self.w and 0 <= iy and iy + ih <= self.h:
                if icon.shape[2] == 4:
                    alpha = icon[:, :, 3] / 255.0
                    for c in range(3):
                        frame[iy:iy+ih, ix:ix+iw, c] = (
                            alpha * icon[:, :, c] + (1.0 - alpha) * frame[iy:iy+ih, ix:ix+iw, c]
                        )
                else:
                    frame[iy:iy+ih, ix:ix+iw] = icon[:, :, :3]

    def _draw_card_name(self, frame, card_x, card_y, item):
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

    def _draw_scroll_indicators(self, frame, drawer_top):
        max_scr = self._max_scroll()
        if self.scroll_x > 10:
            put_text(frame, "<", (10, drawer_top + 105), 0.75, (0, 220, 255), 2)
        if self.scroll_x < max_scr - 10:
            put_text(frame, ">", (self.w - 24, drawer_top + 105), 0.75, (0, 220, 255), 2)
