"""
Sağ El Hava Faresi Girdi Modülü
Sağ elin imleç konumunu, çimdik başlangıç/bırakma filtrelerini ve bekleme (dwell)
zamanlayıcılarını koordine ederek arayüz ve sahne etkileşimlerini sürer.
"""

import math
import time


from src.pointer_filter import map_ergonomic_screen_point


class PointerInput:
    """StudioController için sağ el imleç takibi, çimdik süzgeci ve bekleme (dwell) karışım sınıfı."""

    def process_pointer(self, right_hand, left_hand, tracker, base_bg, w, h):
        """Tek karede sağ el imlecini okur; çekmece jesti, bekleme tetikleri, tıklama ve sahne etkileşimini sırayla işler."""
        self._reset_pointer_frame()
        now = time.time()
        if not self._fist_lock_updated_this_frame:
            self.process_fist_lock(right_hand, left_hand, tracker, frame_h=h, now=now)
        self._fist_lock_updated_this_frame = False

        # Kilit etkinse veya 2 sn yumruk sayacı sürüyorsa sağ el etkileşimlerini tamamen dondur
        if self.is_input_locked or self.fist_hold_active:
            self.hovered_toolbar_btn = None
            self.was_pinching_prev = False
            self._right_pinch_streak = 0
            self._right_release_streak = 0
            self._prev_right_palm = None
            self._prev_pinch_dist = None
            self._pointing_vec = None
            self._palm_speed_ema = 0.0
            self._reset_all_dwell_timers()
            self.drawer.update_gesture(None, {})
            self.drawer.update_scroll(None)
            if self.is_input_locked:
                if self.fist_lock_progress > 0.0:
                    rem = max(0.0, self.fist_lock_timer.hold_time * (1.0 - self.fist_lock_progress))
                    self.current_mode = f"KİLİT AÇILIYOR ({rem:.1f} sn)"
                else:
                    self.current_mode = "EL KONTROLÜ KİLİTLİ"
            elif self.fist_lock_progress > 0.0:
                rem = max(0.0, self.fist_lock_timer.hold_time * (1.0 - self.fist_lock_progress))
                self.current_mode = f"KİLİTLENİYOR ({rem:.1f} sn)"
            else:
                self.current_mode = "KİLİT AÇILDI (Yumruğu Bırakın)"
            return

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

        # İki parmak (V) klonlama jesti aktifse çekmece ve palet beklemelerini bekletip hedefi klonla
        if self._update_peace_clone_gesture(right_hand, left_hand, tracker, is_pinching, now):
            self.drawer.update_gesture(None, {})
            self.item_dwell_timer.reset()
            return

        # Çekmece jestini tıklamadan önce işle ki açma/kapatma hareketi sırasında sahnedeki eşya tutulmasın
        if self.held_item is None and (left_hand is None or self.drawer.is_open):
            drawer_evt = self.drawer.update_gesture(right_hand, fingers, is_pinching=is_pinching, now=now)
            if drawer_evt in ("OPENED", "CLOSED"):
                self._drawer_gesture_lock_until = now + 0.38
                self._right_pinch_streak = 0
                pinch_clicked = False
                self.set_status("Çekmece Açıldı" if drawer_evt == "OPENED" else "Çekmece Kapatıldı", "INFO")

        self.drawer.update_scroll(self.cursor_pos)

        # Öncelik sırası: üst araç çubuğu -> sürükleme bırakma -> çekmece ve çıkış beklemeleri -> tıklama -> sahne
        self._update_toolbar_hover()
        hovered_menu_btn = self._find_hovered_menu_btn(self.cursor_pos)
        self._update_toolbar_dwell(hovered_menu_btn, is_pinching, base_bg)
        self._release_pointer_drag(pinch_released, scaling)
        self._update_drawer_dwell(is_pinching)
        self._update_exit_room_dwell(hovered_menu_btn, is_pinching)

        if pinch_clicked and not scaling and now >= self._drawer_gesture_lock_until and now >= self._unlock_guard_until:
            self._handle_primary_click(base_bg, w, h)
        self._update_scene_pointer(is_pinching, hovered_menu_btn, w, h)

    def _reset_pointer_frame(self):
        """Her karenin başında geçici imleç, vurgu ve kılavuz çizgisi durumlarını sıfırlar."""
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.cursor_pos = None
        self.active_guides = []
        self.hovered_scene_item = None
        self.exit_hovered = False
        self.exit_dwell_progress = 0.0

    def _update_peace_clone_gesture(self, right_hand, left_hand, tracker, is_pinching, now):
        """
        İşaret + orta parmak açık (V / zafer işareti) 0.80 sn tutulduğunda hedef mobilyayı
        mevcut boyutu, yönü ve rengiyle klonlayıp ele alır.
        """
        can_clone = (
            not self.drawer.is_open
            and self.held_item is None
            and not self.is_scaling_mode
            and not is_pinching
            and not self.menu_open
            and now >= self._unlock_guard_until
            and now >= self._drawer_gesture_lock_until
            and bool(self.scene_items)
        )
        is_peace_fn = getattr(tracker, "is_peace_sign", None) if tracker is not None else None
        is_peace = bool(
            can_clone
            and is_peace_fn is not None
            and (
                (right_hand is not None and is_peace_fn(right_hand))
                or (left_hand is not None and is_peace_fn(left_hand))
            )
        )

        if is_peace:
            if self.clone_gesture_target is None or self.clone_gesture_target not in self.scene_items:
                hit = self._find_hit_item(self.cursor_pos) if self.cursor_pos is not None else None
                if hit is not None:
                    self.clone_gesture_target = hit
                elif self.active_menu_item is not None and self.active_menu_item in self.scene_items:
                    self.clone_gesture_target = self.active_menu_item
                else:
                    self.clone_gesture_target = self.scene_items[-1]
            if self.clone_gesture_target is None:
                is_peace = False

        prog, trig, holding = self.clone_gesture_timer.update(is_peace, now=now)
        self.clone_gesture_progress = prog
        self.clone_gesture_active = holding
        if not holding:
            self.clone_gesture_target = None
            return False

        target_item = self.clone_gesture_target
        if trig and target_item is not None and target_item in self.scene_items:
            self.clone_gesture_target = None
            self.clone_gesture_progress = 0.0
            self.clone_and_hold(
                target_item,
                offset=(48, 22),
                cursor_pt=self.cursor_pos,
                msg_suffix="İstediğiniz yere götürüp çimdikle bırakın.",
            )
            return True

        if prog > 0.0 and target_item is not None:
            self.hovered_scene_item = target_item
            self.cursor_state = "DWELL"
            self.dwell_progress = prog
            self.current_mode = f"KLONLANIYOR: {target_item.name} (%{int(prog * 100)})"
            return True
        return False

    def _read_pointer(self, right_hand, tracker, w=1280, h=720):
        """
        Sağ el eklemlerinden yumuşatılmış imleç konumunu ve gürültüsüz çimdik olaylarını üretir.
        Dönüş: (fingers, is_pinching, pinch_clicked, pinch_released).
        """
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
            and (pinch_dist - self._prev_pinch_dist) < -2.5
            and pinch_ratio < 0.36
            and palm_speed < 12.0
        )
        in_pinch = raw_pinching or self.was_pinching_prev or pinch_closing
        if self._pointing_vec is None:
            self._pointing_vec = curr_off
        elif not in_pinch:
            alpha_off = 0.60 if self._post_pinch_blend_frames > 0 else 0.94
            if self._post_pinch_blend_frames > 0:
                self._post_pinch_blend_frames -= 1
            self._pointing_vec = (
                (1.0 - alpha_off) * self._pointing_vec[0] + alpha_off * curr_off[0],
                (1.0 - alpha_off) * self._pointing_vec[1] + alpha_off * curr_off[1],
            )
        else:
            self._post_pinch_blend_frames = 3

        raw_cx = kx + self._pointing_vec[0]
        raw_cy = ky + self._pointing_vec[1]
        self._prev_pinch_dist = pinch_dist

        # Canlı kamerada sağ elin göğüs önüne (sola) doğal erişim aralığını tüm ekrana yay
        if not isinstance(tracker, type):
            raw_cx, raw_cy = map_ergonomic_screen_point(raw_cx, raw_cy, w, h)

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

        # Çimdik durum makinesi: sürüklerken anlık parmak açılmasını 3 kare tolere et, başlangıçta ardışık kare iste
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
        """Sol el ölçekleme/döndürme moduyla çakışmayı yönetir ve gerekirse tutma ofsetini günceller."""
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
        """Çekmece kapalıyken imlecin üst araç çubuğundaki hangi düğme üzerinde olduğunu belirler."""
        self.hovered_toolbar_btn = None
        if not self.drawer.is_open and self.cursor_pos is not None:
            for tb in self.toolbar_buttons:
                bx1, by1, bx2, by2 = tb["bbox"]
                if bx1 <= self.cursor_pos[0] <= bx2 and by1 <= self.cursor_pos[1] <= by2:
                    self.hovered_toolbar_btn = tb
                    break

    def _update_toolbar_dwell(self, hovered_menu_btn, is_pinching, base_bg):
        """Üst araç çubuğu düğmesi üzerinde çimdiksiz bekleyerek eylem tetiklenmesini yönetir."""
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
        """
        Çimdik bırakıldığında eşyayı serbest bırakır.
        Yeterli süre (>=0.32 sn) veya mesafe (>=20 px) sürüklendiyse bırakılır; kısa dokunuşsa
        tıkla-taşı moduna geçerek eşya bir sonraki çimdik tıklamasına kadar elde kalır.
        """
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

    def _update_exit_room_dwell(self, hovered_menu_btn, is_pinching):
        """Sol alttaki 'ODADAN ÇIK' düğmesi üzerinde 2 sn bekleme ile otomatik kayıtlı çıkışı yönetir."""
        can_use_exit = (
            not self.drawer.is_open
            and self.held_item is None
            and not self.menu_open
            and hovered_menu_btn is None
            and self.hovered_toolbar_btn is None
            and self.is_over_exit_button(self.cursor_pos)
        )
        if not can_use_exit:
            self.exit_hovered = False
            self.exit_dwell_progress = 0.0
            self.exit_dwell_timer.reset()
            return

        self.exit_hovered = True
        if is_pinching:
            self.exit_dwell_progress = 0.0
            self.exit_dwell_timer.reset()
            return

        self.cursor_state = "DWELL"
        prog, trig = self.exit_dwell_timer.update(self.cursor_pos, "EXIT_ROOM")
        self.dwell_progress = prog
        self.exit_dwell_progress = prog
        rem = max(0.0, self.exit_dwell_timer.target_time * (1.0 - prog))
        self.current_mode = f"ODADAN ÇIKILIYOR ({rem:.1f} sn)"
        if trig:
            self.save_and_exit_room()

    def _update_drawer_dwell(self, is_pinching):
        """Çekmece açıkken katalog kartı/gezinme beklemelerini, kapalıyken çekmece kulpu beklemesini yönetir."""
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
        """Açık çekmecede kenar kaydırma, mobilya kartı seçimi, sayfa/kategori geçişi ve kapatma beklemelerini işler."""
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
