"""El ve fare imleci girdileri."""

import time

class PointerInput:
    def process_pointer(self, right_hand, left_hand, tracker, mouse_state, base_bg, w, h, curr_time):
        m_clicked = mouse_state["clicked"]
        m_released = mouse_state["released"]
        m_right_clicked = mouse_state["right_clicked"]
        m_wheel = mouse_state["wheel_delta"]
        mouse_state["clicked"] = False
        mouse_state["released"] = False
        mouse_state["right_clicked"] = False
        mouse_state["wheel_delta"] = 0

        mouse_active = (
            mouse_state["pos"] is not None
            and (
                not self.has_camera
                or mouse_state["down"]
                or m_clicked
                or m_right_clicked
                or m_wheel != 0
                or (curr_time - mouse_state["last_move_time"] < 6.0)
            )
        )
        input_is_mouse = (right_hand is None) and mouse_active
        has_pointer = (right_hand is not None) or input_is_mouse

        self._reset_pointer_frame()
        if not has_pointer:
            self.was_pinching_prev = False
            self._reset_all_dwell_timers()
            return

        fingers, is_pinching, pinch_clicked, pinch_released = self._read_pointer(
            right_hand, tracker, mouse_state, m_clicked, m_released
        )
        scaling = self._prepare_pointer_drag(pinch_clicked)
        self._update_toolbar_hover()
        hovered_menu_btn = self._find_hovered_menu_btn(self.cursor_pos)
        self._update_toolbar_dwell(input_is_mouse, hovered_menu_btn, is_pinching, base_bg)
        self._release_pointer_drag(pinch_released, scaling)

        if right_hand is not None and left_hand is None and self.held_item is None:
            self.drawer.update_gesture(right_hand, fingers)
        self._handle_pointer_wheel(m_wheel)
        self.drawer.update_scroll(self.cursor_pos)
        self._update_drawer_dwell(input_is_mouse, is_pinching)
        self._handle_secondary_click(m_right_clicked)

        if pinch_clicked and not scaling:
            self._handle_primary_click(base_bg, w, h)
        self._update_scene_pointer(input_is_mouse, is_pinching, hovered_menu_btn, w, h)

    def _reset_pointer_frame(self):
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.cursor_pos = None
        self.active_guides = []
        self.hovered_scene_item = None
        self.hovered_ar_btn = None

    def _read_pointer(self, right_hand, tracker, mouse_state, m_clicked, m_released):
        if right_hand is not None:
            fingers = tracker.get_fingers_up(right_hand)
            self.cursor_pos = self.cursor.update((right_hand[8][0], right_hand[8][1]))
            is_pinching, _, _, _ = tracker.get_pinch(right_hand, threshold_px=42, was_pinching=self.was_pinching_prev)
            pinch_clicked = is_pinching and not self.was_pinching_prev
            pinch_released = not is_pinching and self.was_pinching_prev
            self.was_pinching_prev = is_pinching
        else:
            fingers = {}
            self.cursor_pos = mouse_state["pos"]
            self.cursor.x, self.cursor.y = float(self.cursor_pos[0]), float(self.cursor_pos[1])
            is_pinching = mouse_state["down"]
            pinch_clicked = m_clicked or (is_pinching and not self.was_pinching_prev)
            pinch_released = m_released or (not is_pinching and self.was_pinching_prev)
            self.was_pinching_prev = is_pinching
        return fingers, is_pinching, pinch_clicked, pinch_released

    def _prepare_pointer_drag(self, pinch_clicked):
        is_scaling_active_or_cooldown = self.is_scaling_mode or (time.time() < self.scaling_cooldown_until)
        if pinch_clicked and self.is_scaling_mode:
            self.finish_left_hand_scaling()
            is_scaling_active_or_cooldown = False

        if self.is_scaling_mode and self.held_item is not None and self.cursor_pos is not None:
            eff_y = self.held_item.pos[1] - (self.held_item.elevation_px if (self.held_item.is_wall_item and not self.top_down_mode) else 0.0)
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
            if self.ar_camera_mode and self.hovered_toolbar_btn is None:
                for ab in self.ar_cal_buttons:
                    bx1, by1, bx2, by2 = ab["bbox"]
                    if bx1 <= self.cursor_pos[0] <= bx2 and by1 <= self.cursor_pos[1] <= by2:
                        self.hovered_ar_btn = ab
                        break

    def _update_toolbar_dwell(self, input_is_mouse, hovered_menu_btn, is_pinching, base_bg):
        if not input_is_mouse and hovered_menu_btn is None and self.hovered_toolbar_btn is not None and self.held_item is None and not is_pinching:
            self.cursor_state = "DWELL"
            t_prog, t_trig = self.toolbar_dwell_timer.update(self.cursor_pos, self.hovered_toolbar_btn["id"])
            self.dwell_progress = t_prog
            if t_trig:
                self.trigger_toolbar_action(self.hovered_toolbar_btn["id"], base_bg)
                self.toolbar_dwell_timer.reset()
            self.ar_cal_dwell_timer.reset()
        elif not input_is_mouse and hovered_menu_btn is None and self.hovered_ar_btn is not None and self.held_item is None and not is_pinching:
            self.cursor_state = "DWELL"
            a_prog, a_trig = self.ar_cal_dwell_timer.update(self.cursor_pos, self.hovered_ar_btn["id"])
            self.dwell_progress = a_prog
            if a_trig:
                self.trigger_toolbar_action(self.hovered_ar_btn["id"], base_bg)
                self.ar_cal_dwell_timer.reset()
            self.toolbar_dwell_timer.reset()
        else:
            self.toolbar_dwell_timer.reset()
            self.ar_cal_dwell_timer.reset()
            if input_is_mouse and (self.hovered_toolbar_btn is not None or self.hovered_ar_btn is not None):
                self.cursor_state = "HOVER"

    def _release_pointer_drag(self, pinch_released, is_scaling_active_or_cooldown):
        if pinch_released and self.held_item is not None and not is_scaling_active_or_cooldown:
            if self.grabbed_via_pinch and (time.time() - self.grabbed_at_time >= 0.35):
                self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
            else:
                self.grabbed_via_pinch = False

    def _handle_pointer_wheel(self, m_wheel):
        if self.drawer.is_open and m_wheel != 0:
            self.drawer.target_scroll_x = max(0.0, min(self.drawer._max_scroll(), self.drawer.target_scroll_x - m_wheel * 140.0))
        elif not self.drawer.is_open and m_wheel != 0:
            wheel_target = self.held_item if self.held_item is not None else self.active_menu_item
            if wheel_target is not None and wheel_target in self.scene_items and not wheel_target.is_locked:
                now_w = time.time()
                if (wheel_target is not self._last_wheel_undo_item) or (now_w - self._last_wheel_undo_time > 0.45):
                    self.push_undo()
                self._last_wheel_undo_time = now_w
                self._last_wheel_undo_item = wheel_target
                wheel_target.update_transform(delta_scale=m_wheel * 12.0)

    def _update_drawer_dwell(self, input_is_mouse, is_pinching):
        if not input_is_mouse and self.drawer.is_open and self.held_item is None and not is_pinching:
            self._handle_drawer_dwell()
        elif not input_is_mouse and not self.drawer.is_open and self.held_item is None and not is_pinching and not self.menu_open and self.hovered_toolbar_btn is None and self.hovered_ar_btn is None:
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

    def _handle_secondary_click(self, m_right_clicked):
        if m_right_clicked and self.held_item is None and not self.drawer.is_open:
            r_item = self._find_hit_item(self.cursor_pos)
            if r_item is not None:
                self.active_menu_item = r_item
                self.menu_open = True
                self.set_status(f"Ayar Menüsü: {r_item.name} (Renk, Döndür, Duvara As, +Kopyala)", "INFO")
            else:
                self.menu_open = False

    def _handle_drawer_dwell(self):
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
        if nav_or_cat in ("PAGE_PREV", "PAGE_NEXT", "SEARCH_CLEAR"):
            self.cursor_state = "DWELL"
            n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, nav_or_cat)
            self.dwell_progress = n_prog
            if n_trig:
                if nav_or_cat == "PAGE_PREV":
                    self.drawer.page_prev()
                elif nav_or_cat == "PAGE_NEXT":
                    self.drawer.page_next()
                else:
                    self.drawer.clear_search()
                self.drawer_nav_dwell_timer.reset()
        elif nav_or_cat == "SEARCH_BOX":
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
