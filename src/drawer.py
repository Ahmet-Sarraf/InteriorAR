"""
Drawer Module
Handles the slide-up Asset Drawer, dynamic furniture catalog loading,
category filter chips, fast pagination buttons (<< Önceki / Sonraki >>),
horizontal edge scrolling, and deliberate dwell-time item selection.
"""

import cv2
import numpy as np
from src.catalog import AssetCatalog
from src.text_renderer import put_text, get_text_size


class FurnitureDrawer:
    def __init__(self, assets_dir=None, screen_w=1280, screen_h=720):
        self.w = screen_w
        self.h = screen_h

        # Dynamic Catalog
        self.catalog = AssetCatalog(assets_dir=assets_dir)
        self.active_category = "TÜMÜ"
        self.search_query = ""
        self.search_active = False
        self.filtered_items = self.catalog.get_items(self.active_category, self.search_query)

        # Drawer State & Animation
        self.is_open = False
        self.max_height = 192
        self.current_height = 0.0

        # Horizontal Scroll
        self.scroll_x = 0.0
        self.target_scroll_x = 0.0
        self.card_w = 106
        self.card_h = 124
        self.card_gap = 12
        self.padding_x = 24

        # Swipe gesture tracking
        self.wrist_history = []

        # Category chip regions, search box, & pagination button regions
        self.category_chips = []
        self.nav_buttons = []
        self.search_box_bbox = None
        self.clear_btn_bbox = None

    def _refresh_items(self):
        self.filtered_items = self.catalog.get_items(self.active_category, self.search_query)
        self.scroll_x = 0.0
        self.target_scroll_x = 0.0

    def set_category(self, cat_name):
        """Switches active category and resets scroll."""
        if cat_name == "TUMU":
            cat_name = "TÜMÜ"
        if cat_name in AssetCatalog.CATEGORIES and cat_name != self.active_category:
            self.active_category = cat_name
            self._refresh_items()

    def set_search_query(self, query):
        """Updates catalog search query and refreshes filtered items."""
        self.search_query = str(query)[:24]
        self._refresh_items()

    def clear_search(self):
        """Clears the search query and deactivates typing mode."""
        self.search_query = ""
        self.search_active = False
        self._refresh_items()

    def append_search_char(self, ch):
        if len(self.search_query) < 24:
            self.search_query += ch
            self._refresh_items()

    def backspace_search(self):
        if self.search_query:
            self.search_query = self.search_query[:-1]
            self._refresh_items()

    def toggle(self):
        self.is_open = not self.is_open
        if not self.is_open:
            self.search_active = False

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False
        self.search_active = False

    def _max_scroll(self):
        total_content_w = len(self.filtered_items) * (self.card_w + self.card_gap) + self.padding_x * 2
        return max(0.0, float(total_content_w - self.w))

    def page_prev(self):
        """Jumps one screen width to the left."""
        step = float((self.card_w + self.card_gap) * 7)
        self.target_scroll_x = max(0.0, self.target_scroll_x - step)

    def page_next(self):
        """Jumps one screen width to the right."""
        step = float((self.card_w + self.card_gap) * 7)
        self.target_scroll_x = min(self._max_scroll(), self.target_scroll_x + step)

    def update_gesture(self, landmarks, fingers):
        """
        Detects flat hand moving upwards to open drawer,
        or flat hand moving downwards to close drawer.
        """
        if not landmarks or len(landmarks) < 21:
            self.wrist_history.clear()
            return

        wrist_y = landmarks[0][1]
        self.wrist_history.append(wrist_y)
        if len(self.wrist_history) > 6:
            self.wrist_history.pop(0)

        is_flat_hand = (
            fingers.get('index', False) and
            fingers.get('middle', False) and
            fingers.get('ring', False) and
            fingers.get('pinky', False)
        )

        if is_flat_hand and len(self.wrist_history) >= 4:
            dy = self.wrist_history[-1] - self.wrist_history[0]
            if dy < -30 and not self.is_open:
                self.open()
                self.wrist_history.clear()
            elif dy > 32 and self.is_open:
                self.close()
                self.wrist_history.clear()

    def update_scroll(self, cursor_pos):
        """Smoothly scrolls the drawer cards if cursor is near left or right edges."""
        if not self.is_open or self.current_height < 80:
            return

        max_scroll = self._max_scroll()

        if cursor_pos is not None:
            cx, cy = cursor_pos
            drawer_top = self.h - self.current_height
            if cy >= drawer_top + 36:
                if cx > self.w - 175:
                    speed = ((cx - (self.w - 175)) / 175.0) * 20.0
                    self.target_scroll_x = min(max_scroll, self.target_scroll_x + speed)
                elif cx < 175:
                    speed = ((175 - cx) / 175.0) * 20.0
                    self.target_scroll_x = max(0.0, self.target_scroll_x - speed)

        self.scroll_x = 0.80 * self.scroll_x + 0.20 * self.target_scroll_x

    def check_tab_click(self, cursor_pos):
        """Checks if cursor clicked on the toggle tab."""
        if cursor_pos is None:
            return False
        cx, cy = cursor_pos
        tab_w = 285
        tab_h = 32
        tab_x = (self.w - tab_w) // 2
        tab_y = int(self.h - self.current_height - tab_h)

        return (tab_x <= cx <= tab_x + tab_w) and (tab_y <= cy <= tab_y + tab_h)

    def check_category_click(self, cursor_pos):
        """Checks if cursor clicked any category filter chip, search box, or pagination button."""
        if not self.is_open or cursor_pos is None or self.current_height < 100:
            return None
        cx, cy = cursor_pos
        if self.clear_btn_bbox is not None:
            x1, y1, x2, y2 = self.clear_btn_bbox
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return "SEARCH_CLEAR"
        if self.search_box_bbox is not None:
            x1, y1, x2, y2 = self.search_box_bbox
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return "SEARCH_BOX"
        for nav in self.nav_buttons:
            x1, y1, x2, y2 = nav["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return nav["action"]
        for chip in self.category_chips:
            x1, y1, x2, y2 = chip["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return chip["name"]
        return None

    def get_hovered_card(self, cursor_pos):
        """Returns the catalog item dict under cursor if drawer is open."""
        if not self.is_open or cursor_pos is None or self.current_height < 130:
            return None

        cx, cy = cursor_pos
        drawer_top = int(self.h - self.current_height)
        card_y = drawer_top + 42

        for i, item in enumerate(self.filtered_items):
            card_x = int(self.padding_x + i * (self.card_w + self.card_gap) - self.scroll_x)
            if (card_x <= cx <= card_x + self.card_w) and (card_y <= cy <= card_y + self.card_h):
                return item

        return None

    @staticmethod
    def _blend_rect(frame, x1, y1, x2, y2, bg_bgr, alpha):
        """Alpha-blends a solid rectangle directly in-place on its clipped ROI without copying the full frame."""
        fh, fw = frame.shape[:2]
        rx1, ry1 = max(0, int(x1)), max(0, int(y1))
        rx2, ry2 = min(fw, int(x2)), min(fh, int(y2))
        if rx2 <= rx1 or ry2 <= ry1:
            return
        roi = frame[ry1:ry2, rx1:rx2]
        fill = np.empty_like(roi)
        fill[:] = bg_bgr
        cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0, roi)

    def draw(self, frame, cursor_pos=None):
        """Renders the drawer, category chips, pagination buttons, bottom tab, and cards."""
        target_h = float(self.max_height) if self.is_open else 0.0
        self.current_height = 0.82 * self.current_height + 0.18 * target_h

        # 1. DRAW BOTTOM HANDLE TAB
        tab_w = 285
        tab_h = 28
        tab_x = (self.w - tab_w) // 2
        tab_y = int(self.h - self.current_height - tab_h)

        tab_hovered = self.check_tab_click(cursor_pos)
        tab_bg = (35, 40, 50) if tab_hovered else (24, 26, 32)
        self._blend_rect(frame, tab_x, tab_y, tab_x + tab_w, tab_y + tab_h, tab_bg, 0.9)

        tab_border = (0, 230, 255) if tab_hovered else (75, 80, 95)
        cv2.rectangle(frame, (tab_x, tab_y), (tab_x + tab_w, tab_y + tab_h), tab_border, 1, cv2.LINE_AA)

        count_text = f" ({len(self.filtered_items)} Eşya)"
        tab_text = " [ v ÇEKMECEYİ KAPAT (D) ] " if self.is_open else f" [ ^ MOBİLYA ÇEKMECESİ{count_text} ] "
        text_col = (0, 230, 255) if tab_hovered else (200, 205, 215)
        put_text(frame, tab_text, (tab_x + 12, tab_y + 19), 0.40, text_col, 1)

        # 2. DRAW DRAWER BODY
        if self.current_height > 10:
            dh = int(self.current_height)
            drawer_top = self.h - dh

            self._blend_rect(frame, 0, drawer_top, self.w, self.h, (16, 18, 24), 0.93)
            cv2.line(frame, (0, drawer_top), (self.w, drawer_top), (0, 215, 255), 2, cv2.LINE_AA)

            # Draw Category Chips Bar at top of drawer
            chip_y = drawer_top + 8
            chip_h = 24
            curr_chip_x = self.padding_x
            self.category_chips = []
            self.nav_buttons = []
            self.search_box_bbox = None
            self.clear_btn_bbox = None

            for cat in AssetCatalog.CATEGORIES:
                cat_count = len(self.catalog.get_items(cat, self.search_query))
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

            # Search Box between category chips and pagination controls
            nav_start_x = self.w - 222
            search_x = curr_chip_x + 6
            search_w = min(215, max(120, nav_start_x - search_x - 10))
            if search_w >= 110:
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

            # Fast Pagination Buttons on top-right of drawer bar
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

            # Draw Cards
            card_y = drawer_top + 42
            if not self.filtered_items:
                empty_msg = f"'{self.search_query}' aramasıyla eşleşen eşya bulunamadı."
                (tw, _), _ = get_text_size(empty_msg, 0.44, 1)
                put_text(frame, empty_msg, ((self.w - tw) // 2, card_y + 68), 0.44, (170, 180, 200), 1)
            for i, item in enumerate(self.filtered_items):
                card_x = int(self.padding_x + i * (self.card_w + self.card_gap) - self.scroll_x)

                if card_x + self.card_w < -20 or card_x > self.w + 20:
                    continue

                is_card_hovered = False
                if cursor_pos:
                    cx, cy = cursor_pos
                    is_card_hovered = (card_x <= cx <= card_x + self.card_w) and (card_y <= cy <= card_y + self.card_h)

                card_bg = (40, 48, 62) if is_card_hovered else (26, 28, 36)
                self._blend_rect(frame, card_x, card_y, card_x + self.card_w, card_y + self.card_h, card_bg, 0.9)

                card_border = (0, 255, 220) if is_card_hovered else (55, 60, 72)
                cv2.rectangle(frame, (card_x, card_y), (card_x + self.card_w, card_y + self.card_h), card_border, 1, cv2.LINE_AA)

                # Draw 2D Icon from catalog thumbnail cache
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

                # Draw Turkish Name cleanly wrapped on 1 or 2 lines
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

            # Scroll edge indicators
            if self.scroll_x > 10:
                put_text(frame, "<", (10, drawer_top + 105), 0.75, (0, 220, 255), 2)
            if self.scroll_x < max_scr - 10:
                put_text(frame, ">", (self.w - 24, drawer_top + 105), 0.75, (0, 220, 255), 2)
