"""
Drawer Module
Handles the slide-up Asset Drawer, dynamic 140-item catalog loading,
category filter chips, horizontal scrolling, and deliberate dwell-time item selection.
"""

import os
import cv2
import numpy as np
from src.catalog import AssetCatalog


class FurnitureDrawer:
    def __init__(self, assets_dir=None, screen_w=1280, screen_h=720):
        self.w = screen_w
        self.h = screen_h

        # Dynamic Catalog
        self.catalog = AssetCatalog(assets_dir=assets_dir)
        self.active_category = "TUMU"
        self.filtered_items = self.catalog.get_items(self.active_category)

        # Drawer State & Animation
        self.is_open = False
        self.max_height = 188
        self.current_height = 0.0

        # Horizontal Scroll
        self.scroll_x = 0.0
        self.target_scroll_x = 0.0
        self.card_w = 104
        self.card_h = 124
        self.card_gap = 12
        self.padding_x = 36

        # Swipe gesture tracking
        self.wrist_history = []

        # Category chip regions: [{'name', 'bbox'}]
        self.category_chips = []

    def set_category(self, cat_name):
        """Switches active category and resets scroll."""
        if cat_name in AssetCatalog.CATEGORIES and cat_name != self.active_category:
            self.active_category = cat_name
            self.filtered_items = self.catalog.get_items(cat_name)
            self.scroll_x = 0.0
            self.target_scroll_x = 0.0

    def toggle(self):
        self.is_open = not self.is_open

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False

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
        if not self.is_open or cursor_pos is None or self.current_height < 80:
            return

        cx, cy = cursor_pos
        drawer_top = self.h - self.current_height
        # Only scroll if cursor is in the card area (below category bar)
        if cy < drawer_top + 34:
            return

        total_content_w = len(self.filtered_items) * (self.card_w + self.card_gap) + self.padding_x * 2
        max_scroll = max(0.0, total_content_w - self.w)

        if cx > self.w - 180:
            speed = ((cx - (self.w - 180)) / 180.0) * 18.0
            self.target_scroll_x = min(max_scroll, self.target_scroll_x + speed)
        elif cx < 180:
            speed = (((180 - cx)) / 180.0) * 18.0
            self.target_scroll_x = max(0.0, self.target_scroll_x - speed)

        self.scroll_x = 0.82 * self.scroll_x + 0.18 * self.target_scroll_x

    def check_tab_click(self, cursor_pos):
        """Checks if cursor clicked on the toggle tab."""
        if cursor_pos is None:
            return False
        cx, cy = cursor_pos
        tab_w = 270
        tab_h = 32
        tab_x = (self.w - tab_w) // 2
        tab_y = int(self.h - self.current_height - tab_h)

        return (tab_x <= cx <= tab_x + tab_w) and (tab_y <= cy <= tab_y + tab_h)

    def check_category_click(self, cursor_pos):
        """Checks if cursor clicked any category filter chip."""
        if not self.is_open or cursor_pos is None or self.current_height < 100:
            return None
        cx, cy = cursor_pos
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

    def draw(self, frame, cursor_pos=None):
        """Renders the drawer, category chips, bottom tab, and cards."""
        target_h = float(self.max_height) if self.is_open else 0.0
        self.current_height = 0.82 * self.current_height + 0.18 * target_h

        # 1. DRAW BOTTOM HANDLE TAB
        tab_w = 270
        tab_h = 28
        tab_x = (self.w - tab_w) // 2
        tab_y = int(self.h - self.current_height - tab_h)

        tab_hovered = self.check_tab_click(cursor_pos)
        overlay = frame.copy()
        tab_bg = (35, 40, 50) if tab_hovered else (24, 26, 32)
        cv2.rectangle(overlay, (tab_x, tab_y), (tab_x + tab_w, tab_y + tab_h), tab_bg, -1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)

        tab_border = (0, 230, 255) if tab_hovered else (75, 80, 95)
        cv2.rectangle(frame, (tab_x, tab_y), (tab_x + tab_w, tab_y + tab_h), tab_border, 1, cv2.LINE_AA)

        count_text = f" ({len(self.filtered_items)} Aset)"
        tab_text = " [ v CEKMECEYI KAPAT ] " if self.is_open else f" [ ^ MOBILYA CEKMECESI{count_text} ] "
        text_col = (0, 230, 255) if tab_hovered else (200, 205, 215)
        cv2.putText(frame, tab_text, (tab_x + 10, tab_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_col, 1, cv2.LINE_AA)

        # 2. DRAW DRAWER BODY
        if self.current_height > 10:
            dh = int(self.current_height)
            drawer_top = self.h - dh

            # Glass background
            overlay_d = frame.copy()
            cv2.rectangle(overlay_d, (0, drawer_top), (self.w, self.h), (16, 18, 24), -1)
            cv2.addWeighted(overlay_d, 0.93, frame, 0.07, 0, frame)
            cv2.line(frame, (0, drawer_top), (self.w, drawer_top), (0, 215, 255), 2, cv2.LINE_AA)

            # Draw Category Chips Bar at top of drawer
            chip_y = drawer_top + 8
            chip_h = 24
            curr_chip_x = self.padding_x
            self.category_chips = []

            for cat in AssetCatalog.CATEGORIES:
                cat_count = len(self.catalog.get_items(cat))
                cat_label = f"{cat} ({cat_count})"
                text_size = cv2.getTextSize(cat_label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
                chip_w = text_size[0] + 16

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
                cv2.putText(frame, cat_label, (curr_chip_x + 8, chip_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, chip_txt_col, 1, cv2.LINE_AA)

                self.category_chips.append({
                    "name": cat,
                    "bbox": (curr_chip_x, chip_y, curr_chip_x + chip_w, chip_y + chip_h)
                })
                curr_chip_x += chip_w + 10

            # Draw Cards
            card_y = drawer_top + 42
            for i, item in enumerate(self.filtered_items):
                card_x = int(self.padding_x + i * (self.card_w + self.card_gap) - self.scroll_x)

                if card_x + self.card_w < -20 or card_x > self.w + 20:
                    continue

                is_card_hovered = False
                if cursor_pos:
                    cx, cy = cursor_pos
                    is_card_hovered = (card_x <= cx <= card_x + self.card_w) and (card_y <= cy <= card_y + self.card_h)

                card_overlay = frame.copy()
                card_bg = (40, 48, 62) if is_card_hovered else (26, 28, 36)
                cv2.rectangle(card_overlay, (card_x, card_y), (card_x + self.card_w, card_y + self.card_h), card_bg, -1)
                cv2.addWeighted(card_overlay, 0.9, frame, 0.1, 0, frame)

                card_border = (0, 255, 220) if is_card_hovered else (55, 60, 72)
                cv2.rectangle(frame, (card_x, card_y), (card_x + self.card_w, card_y + self.card_h), card_border, 1, cv2.LINE_AA)

                # Draw 2D Icon from catalog thumbnail cache
                icon = self.catalog.get_thumbnail(item, size=(58, 58))
                if icon is not None and icon.shape[0] > 0:
                    iw, ih = icon.shape[1], icon.shape[0]
                    ix = card_x + (self.card_w - iw) // 2
                    iy = card_y + 12

                    if 0 <= ix and ix + iw <= self.w and 0 <= iy and iy + ih <= self.h:
                        if icon.shape[2] == 4:
                            alpha = icon[:, :, 3] / 255.0
                            for c in range(3):
                                frame[iy:iy+ih, ix:ix+iw, c] = (
                                    alpha * icon[:, :, c] + (1.0 - alpha) * frame[iy:iy+ih, ix:ix+iw, c]
                                )
                        else:
                            frame[iy:iy+ih, ix:ix+iw] = icon[:, :, :3]

                # Draw Name
                name_words = item["name"].split()
                if len(name_words) == 1:
                    cv2.putText(frame, name_words[0], (card_x + 6, card_y + self.card_h - 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 240), 1, cv2.LINE_AA)
                else:
                    cv2.putText(frame, name_words[0], (card_x + 6, card_y + self.card_h - 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 240), 1, cv2.LINE_AA)
                    cv2.putText(frame, " ".join(name_words[1:]), (card_x + 6, card_y + self.card_h - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 210), 1, cv2.LINE_AA)

            # Scroll indicators
            if self.scroll_x > 10:
                cv2.putText(frame, "<", (12, drawer_top + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
            total_content_w = len(self.filtered_items) * (self.card_w + self.card_gap) + self.padding_x * 2
            if self.scroll_x < total_content_w - self.w - 10:
                cv2.putText(frame, ">", (self.w - 24, drawer_top + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
