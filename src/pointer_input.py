"""Yalnızca sağ el hava faresi imleç girdileri."""

import math
import time


class PointerInput:
    def process_pointer(self, right_hand, left_hand, tracker, base_bg, w, h):
        self._reset_pointer_frame()
        now = time.time()
        if right_hand is None or tracker is None:
            # Sürükleme sırasında kısa süreli (<0.28sn) kamera/takip kaybında eşyayı düşürme
            if not (
                self.held_item is not None
                and self.grabbed_via_pinch
                and (now - self._last_right_hand_ts) < 0.28
            ):
                self.was_pinching_prev = False
            self._right_pinch_streak = 0
            self._right_release_streak = 0
            self._prev_right_palm = None
            self._prev_pinch_dist = None
            if (now - self._last_right_hand_ts) >= 0.28:
                self._pointing_vec = None
                self._post_pinch_blend_frames = 0
                self._palm_speed_ema = 0.0
            self._reset_all_dwell_timers()
            self.drawer.update_gesture(None, {})
            self.drawer.update_scroll(None)
            return

        self._last_right_hand_ts = now
        fingers, is_pinching, pinch_clicked, pinch_released = self._read_pointer(right_hand, tracker, w=w, h=h)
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

    def _read_pointer(self, right_hand, tracker, w=1280, h=720):
        fingers = tracker.get_fingers_up(right_hand)

        palm_pt = tracker.get_stable_palm_anchor(right_hand) if hasattr(tracker, "get_stable_palm_anchor") else None
        palm_speed = 0.0
        if palm_pt is not None:
            if self._prev_right_palm is not None:
                palm_speed = math.hypot(palm_pt[0] - self._prev_right_palm[0], palm_pt[1] - self._prev_right_palm[1])
                self._palm_speed_ema = 0.55 * palm_speed + 0.45 * self._palm_speed_ema
            else:
                self._palm_speed_ema = 0.0
            self._prev_right_palm = palm_pt

        raw_pinching, _, _, pinch_dist = tracker.get_pinch(
            right_hand,
            threshold_px=36,
            adaptive=True,
            was_pinching=self.was_pinching_prev,
        )
        palm_sz = tracker.get_hand_depth_size(right_hand) if hasattr(tracker, "get_hand_depth_size") else 110.0

        # Düşük gürültülü eklem köprüsü (5 + 9 ortalaması) + parmak ofseti:
        # Kemik uzatımının 2x titreşim çarpanını ortadan kaldırır, çimdikte kaymaz ve sola tam uzanır.
        ix, iy = float(right_hand[8][0]), float(right_hand[8][1])
        safe_psz = max(25.0, float(palm_sz))
        kx = 0.5 * (float(right_hand[5][0]) + float(right_hand[9][0]))
        ky = 0.5 * (float(right_hand[5][1]) + float(right_hand[9][1]))
        curr_off = (ix - kx, iy - ky)

        pinch_ratio = pinch_dist / safe_psz
        pinch_closing = (
            self._prev_pinch_dist is not None
            and (pinch_dist - self._prev_pinch_dist) < -2.0
            and pinch_ratio < 0.48
        )
        in_pinch = raw_pinching or self.was_pinching_prev or pinch_closing
        if self._pointing_vec is None:
            self._pointing_vec = curr_off
        elif not in_pinch:
            alpha_off = 0.45 if self._post_pinch_blend_frames > 0 else 0.88
            if self._post_pinch_blend_frames > 0:
                self._post_pinch_blend_frames -= 1
            self._pointing_vec = (
                (1.0 - alpha_off) * self._pointing_vec[0] + alpha_off * curr_off[0],
                (1.0 - alpha_off) * self._pointing_vec[1] + alpha_off * curr_off[1],
            )
        else:
            self._post_pinch_blend_frames = 5

        raw_cx = kx + self._pointing_vec[0]
        raw_cy = ky + self._pointing_vec[1]
        self._prev_pinch_dist = pinch_dist

        # Canlı kamerada sağ elin göğüs önüne (sola) doğal erişim aralığını tüm ekrana yay
        if not isinstance(tracker, type):
            x_min, x_max = w * 0.16, w * 0.88
            y_min, y_max = h * 0.10, h * 0.84
            raw_cx = (raw_cx - x_min) / max(1.0, (x_max - x_min)) * w
            raw_cy = (raw_cy - y_min) / max(1.0, (y_max - y_min)) * h
            raw_cx = max(0.0, min(float(w - 1), raw_cx))
            raw_cy = max(0.0, min(float(h - 1), raw_cy))

        self.cursor_pos = self.cursor.update((raw_cx, raw_cy))

        # El sahnede hareket halindeyken (gezdirirken) sahte çimdik başlangıcını yok say
        if not self.was_pinching_prev and raw_pinching and (palm_speed > 13.5 or self._palm_speed_ema > 15.0):
            raw_pinching = False

        if raw_pinching:
            self._right_pinch_streak += 1
            self._right_release_streak = 0
        else:
            self._right_pinch_streak = 0
            if self.was_pinching_prev:
                self._right_release_streak += 1
            else:
                self._right_release_streak = 0

        if self.was_pinching_prev:
            if raw_pinching:
                is_pinching = True
            elif self.held_item is not None and self.grabbed_via_pinch:
                on_t = min(42.0, max(18.0, palm_sz * 0.27))
                off_t = on_t + min(14.0, max(7.0, palm_sz * 0.10))
                clearly_open = pinch_dist > (off_t * 1.28)
                is_pinching = False if (clearly_open or self._right_release_streak >= 3) else True
            else:
                is_pinching = False
        else:
            req_streak = 2 if (palm_speed <= 4.5 and self._palm_speed_ema <= 6.0) else 3
            is_pinching = self._right_pinch_streak >= req_streak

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
            eff_y = self.held_item.get_visual_anchor_y()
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
            drag_dist = 0.0
            if self._grab_cursor_origin is not None and self.cursor_pos is not None:
                drag_dist = math.hypot(
                    self.cursor_pos[0] - self._grab_cursor_origin[0],
                    self.cursor_pos[1] - self._grab_cursor_origin[1],
                )
            held_dur = time.time() - self.grabbed_at_time
            if self.grabbed_via_pinch and (held_dur >= 0.32 or drag_dist >= 20.0):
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
