"""Yalnızca sağ el hava faresi imleç girdileri."""

import math
import time


class PointerInput:
    def process_pointer(self, right_hand, left_hand, tracker, base_bg, w, h):
        self._reset_pointer_frame()
        if right_hand is None or tracker is None:
            self.was_pinching_prev = False
            self._right_pinch_streak = 0
            self._prev_right_palm = None
            self._reset_all_dwell_timers()
            self.drawer.update_gesture(None, {})
            self.drawer.update_scroll(None)
            return

        now = time.time()
        fingers, is_pinching, pinch_clicked, pinch_released = self._read_pointer(right_hand, tracker)
        scaling = self._prepare_pointer_drag(pinch_clicked)

        # Çekmece jestini tıklamadan önce işle ki açma/kapatma hareketi sırasında sahnedeki eşya tutulmasın
        if self.held_item is None and (left_hand is None or self.drawer.is_open):
            drawer_evt = self.drawer.update_gesture(right_hand, fingers, is_pinching=is_pinching, now=now)
            if drawer_evt in ("OPENED", "CLOSED"):
                self._drawer_gesture_lock_until = now + 0.38
                self._right_pinch_streak = 0
                pinch_clicked = False
                self.set_status("Çekmece Açıldı" if drawer_evt == "OPENED" else "Çekmece Kapatıldı", "INFO")

        self.drawer.update_scroll(self.cursor_pos)

        self._update_toolbar_hover()
        hovered_menu_btn = self._find_hovered_menu_btn(self.cursor_pos)
        self._update_toolbar_dwell(hovered_menu_btn, is_pinching, base_bg)
        self._release_pointer_drag(pinch_released, scaling)
        self._update_drawer_dwell(is_pinching)

        if pinch_clicked and not scaling and now >= self._drawer_gesture_lock_until:
            self._handle_primary_click(base_bg, w, h)
        self._update_scene_pointer(is_pinching, hovered_menu_btn, w, h)

    def _reset_pointer_frame(self):
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.cursor_pos = None
        self.active_guides = []
        self.hovered_scene_item = None

    def _read_pointer(self, right_hand, tracker):
        fingers = tracker.get_fingers_up(right_hand)
        self.cursor_pos = self.cursor.update((right_hand[8][0], right_hand[8][1]))

        palm_pt = tracker.get_stable_palm_anchor(right_hand) if hasattr(tracker, "get_stable_palm_anchor") else None
        palm_speed = 0.0
        if palm_pt is not None:
            if self._prev_right_palm is not None:
                palm_speed = math.hypot(palm_pt[0] - self._prev_right_palm[0], palm_pt[1] - self._prev_right_palm[1])
            self._prev_right_palm = palm_pt

        raw_pinching, _, _, _ = tracker.get_pinch(
            right_hand,
            threshold_px=42,
            adaptive=False,
            was_pinching=self.was_pinching_prev,
        )

        # Yalnızca çok hızlı el kaldırma/savurma sırasında sahte çimdik başlangıcını yok say
        if not self.was_pinching_prev and raw_pinching and palm_speed > 34.0:
            raw_pinching = False

        if raw_pinching:
            self._right_pinch_streak += 1
        else:
            self._right_pinch_streak = 0

        # Tek karelik perspektif kısalmasını elemek için 2 ardışık kararlı çimdik karesi iste
        is_pinching = self.was_pinching_prev if raw_pinching else False
        if self._right_pinch_streak >= 2:
            is_pinching = True

        pinch_clicked = is_pinching and not self.was_pinching_prev
        pinch_released = not is_pinching and self.was_pinching_prev
        self.was_pinching_prev = is_pinching
        return fingers, is_pinching, pinch_clicked, pinch_released

    def _prepare_pointer_drag(self, pinch_clicked):
        is_scaling_active_or_cooldown = self.is_scaling_mode or (time.time() < self.scaling_cooldown_until)
        if pinch_clicked and self.is_scaling_mode:
            self.finish_left_hand_scaling()
            is_scaling_active_or_cooldown = False

        if self.is_scaling_mode and self.held_item is not None and self.cursor_pos is not None:
            eff_y = self.held_item.pos[1] - (self.held_item.elevation_px if self.held_item.is_wall_item else 0.0)
            self.offset_x = self.held_item.pos[0] - self.cursor_pos[0]
            self.offset_y = eff_y - self.cursor_pos[1]
        return is_scaling_active_or_cooldown

    def _update_toolbar_hover(self):
        self.hovered_toolbar_btn = None
        if not self.drawer.is_open and self.cursor_pos is not None:
            for tb in self.toolbar_buttons:
                bx1, by1, bx2, by2 = tb["bbox"]
                if bx1 <= self.cursor_pos[0] <= bx2 and by1 <= self.cursor_pos[1] <= by2:
                    self.hovered_toolbar_btn = tb
                    break

    def _update_toolbar_dwell(self, hovered_menu_btn, is_pinching, base_bg):
        if hovered_menu_btn is None and self.hovered_toolbar_btn is not None and self.held_item is None and not is_pinching:
            self.cursor_state = "DWELL"
            t_prog, t_trig = self.toolbar_dwell_timer.update(self.cursor_pos, self.hovered_toolbar_btn["id"])
            self.dwell_progress = t_prog
            if t_trig:
                self.trigger_toolbar_action(self.hovered_toolbar_btn["id"], base_bg)
                self.toolbar_dwell_timer.reset()
        else:
            self.toolbar_dwell_timer.reset()

    def _release_pointer_drag(self, pinch_released, is_scaling_active_or_cooldown):
        if pinch_released and self.held_item is not None and not is_scaling_active_or_cooldown:
            if self.grabbed_via_pinch and (time.time() - self.grabbed_at_time >= 0.35):
                self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
            else:
                self.grabbed_via_pinch = False

    def _update_drawer_dwell(self, is_pinching):
        if self.drawer.is_open and self.held_item is None and not is_pinching:
            self._handle_drawer_dwell()
        elif not self.drawer.is_open and self.held_item is None and not is_pinching and not self.menu_open and self.hovered_toolbar_btn is None:
            self.card_dwell_timer.reset()
            if self.drawer.check_tab_click(self.cursor_pos):
                self.cursor_state = "DWELL"
                n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, "DRAWER_TAB_OPEN")
                self.dwell_progress = n_prog
                if n_trig:
                    self.drawer.open()
                    self.set_status("Çekmece Açıldı", "INFO")
                    self.drawer_nav_dwell_timer.reset()
            else:
                self.drawer_nav_dwell_timer.reset()
        else:
            self.card_dwell_timer.reset()
            self.drawer_nav_dwell_timer.reset()

    def _handle_drawer_dwell(self):
        if self.drawer.edge_scroll_dir != 0:
            self.card_dwell_timer.reset()
            self.drawer_nav_dwell_timer.reset()
            self.cursor_state = "HOVER"
            self.current_mode = (
                "ÇEKMECE SAĞA KAYIYOR" if self.drawer.edge_scroll_dir > 0 else "ÇEKMECE SOLA KAYIYOR"
            )
            return

        hovered_card = self.drawer.get_hovered_card(self.cursor_pos)
        if hovered_card:
            self.drawer_nav_dwell_timer.reset()
            self.cursor_state = "DWELL"
            c_prog, c_trig = self.card_dwell_timer.update(self.cursor_pos, hovered_card["name"])
            self.dwell_progress = c_prog
            self.current_mode = f"MOBİLYA SEÇİLİYOR (%{int(c_prog * 100)})"
            if c_trig:
                self.spawn_catalog_item(hovered_card, self.cursor_pos)
            return

        self.card_dwell_timer.reset()
        nav_or_cat = self.drawer.check_category_click(self.cursor_pos)
        if nav_or_cat in ("PAGE_PREV", "PAGE_NEXT"):
            self.cursor_state = "DWELL"
            n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, nav_or_cat)
            self.dwell_progress = n_prog
            if n_trig:
                if nav_or_cat == "PAGE_PREV":
                    self.drawer.page_prev()
                else:
                    self.drawer.page_next()
                self.drawer_nav_dwell_timer.reset()
        elif nav_or_cat and nav_or_cat != self.drawer.active_category:
            self.cursor_state = "DWELL"
            n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, f"CAT:{nav_or_cat}")
            self.dwell_progress = n_prog
            if n_trig:
                self.drawer.set_category(nav_or_cat)
                self.set_status(f"Kategori Değişti: {nav_or_cat} ({len(self.drawer.filtered_items)} Eşya)", "INFO")
                self.drawer_nav_dwell_timer.reset()
        elif self.drawer.check_tab_click(self.cursor_pos):
            self.cursor_state = "DWELL"
            n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, "DRAWER_TAB_CLOSE")
            self.dwell_progress = n_prog
            if n_trig:
                self.drawer.close()
                self.set_status("Çekmece Kapatıldı", "INFO")
                self.drawer_nav_dwell_timer.reset()
        else:
            self.drawer_nav_dwell_timer.reset()
