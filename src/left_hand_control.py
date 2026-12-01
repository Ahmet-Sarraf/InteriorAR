"""Sol elle mobilya boyutlandırma ve döndürme."""

import time
from src.physics import compute_left_hand_anchor_transform

class LeftHandControl:
    def process_left_hand(self, left_hand, tracker, frame_h=720):
        now_t = time.time()
        if self.drawer.is_open or tracker is None:
            if self.is_scaling_mode:
                self.finish_left_hand_scaling()
            self.was_left_pinching_prev = False
            self.left_pinch_streak = 0
            self._prev_left_drive_y = None
            self.left_ctrl_pt = None
            self.left_drive_pt = None
            self.target_scale_item = self.active_menu_item
            return
        if left_hand is None:
            self._handle_missing_left_hand(now_t)
            return

        left_pinch, pinch_dist, palm_vy = self._sample_left_hand(left_hand, tracker)
        hovered_left_item = self._find_hit_item((int(self.left_ctrl_pt[0]), int(self.left_ctrl_pt[1])))
        self._arm_left_hand(left_pinch, palm_vy, frame_h, now_t, hovered_left_item)
        if self.is_scaling_mode:
            self._update_left_hand_transform(left_hand, tracker, left_pinch, pinch_dist, now_t)
        else:
            self.target_scale_item = self.held_item or hovered_left_item or self.active_menu_item
        self.was_left_pinching_prev = left_pinch

    def finish_left_hand_scaling(self):
        if not self.is_scaling_mode:
            return
        now_f = time.time()
        if self.left_locked_item is not None and self.left_locked_item in self.scene_items:
            if self.left_active_axis == "ROTATE":
                for cardinal in (35.0, 125.0, 215.0, 305.0):
                    diff = ((self.left_locked_item.rotation_y - cardinal + 180.0) % 360.0) - 180.0
                    if abs(diff) <= 5.5:
                        self.left_locked_item.rotation_y = cardinal
                        break
            deg_now = int(self.left_locked_item.rotation_y) % 360
            pct_now = int((self.left_locked_item.scale / 135.0) * 100)
            self.set_status(
                f"SOL EL SABİTLENDİ: {self.left_locked_item.name} (Ölçek: %{pct_now}, Yön: {deg_now}°) - Devam için tekrar çimdikleyin.",
                "SUCCESS",
            )

        self.is_scaling_mode = False
        self.left_locked_item = None
        self.left_active_axis = None
        self.left_anchor_drive_pt = None
        self.left_anchor_visual_pt = None
        self.left_release_grace_since = 0.0
        self.left_pinch_streak = 0
        self.left_rearm_until = now_f + 0.28
        self.scaling_cooldown_until = now_f + 0.14
        if self.held_item is not None and self.cursor.get_pos() is not None:
            cpos = self.cursor.get_pos()
            eff_y = self.held_item.pos[1] - (self.held_item.elevation_px if (self.held_item.is_wall_item and not self.top_down_mode) else 0.0)
            self.offset_x = self.held_item.pos[0] - cpos[0]
            self.offset_y = eff_y - cpos[1]

    def _sample_left_hand(self, left_hand, tracker):
        left_pinch, lx_raw, ly_raw, pinch_dist = tracker.get_pinch(
            left_hand,
            threshold_px=40,
            adaptive=True,
            was_pinching=(self.was_left_pinching_prev or self.is_scaling_mode),
        )
        raw_lx, raw_ly = (lx_raw, ly_raw) if left_pinch else (left_hand[8][0], left_hand[8][1])
        palm_raw = tracker.get_stable_palm_anchor(left_hand) or (float(lx_raw), float(ly_raw))

        if self.left_ctrl_pt is None:
            self.left_ctrl_pt = (float(raw_lx), float(raw_ly))
        else:
            self.left_ctrl_pt = (
                0.42 * float(raw_lx) + 0.58 * self.left_ctrl_pt[0],
                0.42 * float(raw_ly) + 0.58 * self.left_ctrl_pt[1],
            )

        if self.left_drive_pt is None:
            self.left_drive_pt = (float(palm_raw[0]), float(palm_raw[1]))
            palm_vy = 0.0
        else:
            prev_y = self._prev_left_drive_y if self._prev_left_drive_y is not None else self.left_drive_pt[1]
            self.left_drive_pt = (
                0.45 * float(palm_raw[0]) + 0.55 * self.left_drive_pt[0],
                0.45 * float(palm_raw[1]) + 0.55 * self.left_drive_pt[1],
            )
            palm_vy = self.left_drive_pt[1] - prev_y
        self._prev_left_drive_y = self.left_drive_pt[1]
        return left_pinch, pinch_dist, palm_vy

    def _arm_left_hand(self, left_pinch, palm_vy, frame_h, now_t, hovered_left_item):
        in_rest_zone = self.left_drive_pt[1] > (float(frame_h) * 0.78)
        dropping_down = palm_vy > 5.0
        if not self.is_scaling_mode:
            if left_pinch and (now_t >= self.left_rearm_until) and not in_rest_zone and not dropping_down:
                self.left_pinch_streak += 1
            else:
                self.left_pinch_streak = 0

        # 1. Ardışık 3 kare boyunca kararlı çimdik onaylandığında sürüklemeyi başlat
        if not self.is_scaling_mode and self.left_pinch_streak >= 3:
            chosen = self.held_item or hovered_left_item or self.active_menu_item
            if chosen is not None and chosen in self.scene_items:
                if chosen.is_locked:
                    if self.left_pinch_streak == 3:
                        self.set_status(
                            f"KİLİTLİ: {chosen.name} boyut/yön kilitli (Menüden kilidi açabilirsiniz).", "WARNING"
                        )
                else:
                    self.push_undo()
                    self.left_locked_item = chosen
                    self.active_menu_item = chosen
                    self.is_scaling_mode = True
                    self.left_anchor_drive_pt = self.left_drive_pt
                    self.left_anchor_visual_pt = self.left_ctrl_pt
                    self.left_start_scale = float(chosen.scale)
                    self.left_start_rot = float(chosen.rotation_y)
                    self.left_active_axis = None
                    self.left_release_grace_since = 0.0
                    self.left_pinch_streak = 0
                    self.set_status(
                        f"SOL EL SÜRÜKLÜYOR: {chosen.name} | Yukarı/Aşağı: Boyut, Sağ/Sol: Yön (Bırakınca Sabitlenir)",
                        "HOLDING",
                    )

    def _update_left_hand_transform(self, left_hand, tracker, left_pinch, pinch_dist, now_t):
        is_loosening = tracker.is_pinch_loosening(left_hand, pinch_dist) if hasattr(tracker, "is_pinch_loosening") else False
        if self.left_locked_item is None or self.left_locked_item not in self.scene_items:
            self.finish_left_hand_scaling()
        elif left_pinch and not is_loosening:
            self.left_release_grace_since = 0.0
            total_dx = self.left_drive_pt[0] - self.left_anchor_drive_pt[0]
            total_dy_up = self.left_anchor_drive_pt[1] - self.left_drive_pt[1]
            new_scale, new_rot, self.left_active_axis = compute_left_hand_anchor_transform(
                total_dx,
                total_dy_up,
                self.left_start_scale,
                self.left_start_rot,
                active_axis=self.left_active_axis,
            )
            self.left_locked_item.scale = new_scale
            self.left_locked_item.rotation_y = new_rot
            self.target_scale_item = self.left_locked_item
            self.current_mode = f"SOL EL AKTİF: {self.left_locked_item.name} (Bırakınca Sabitlenir)"
        else:
            # Parmaklar gevşemeye/açılmaya başladığında boyutu dondur; 0.08 sn sonra temizce sabitle
            if self.left_release_grace_since == 0.0:
                self.left_release_grace_since = now_t
            elif (not left_pinch and now_t - self.left_release_grace_since >= 0.08) or (now_t - self.left_release_grace_since >= 0.16):
                self.finish_left_hand_scaling()
            if self.is_scaling_mode and self.left_locked_item is not None:
                self.target_scale_item = self.left_locked_item

    def _handle_missing_left_hand(self, now_t):
        self.left_pinch_streak = 0
        self._prev_left_drive_y = None
        # El kadraj kenarında 1-2 kare kaybolursa hemen kesme; devam ederse sabitle
        if self.is_scaling_mode:
            if self.left_release_grace_since == 0.0:
                self.left_release_grace_since = now_t
            elif now_t - self.left_release_grace_since >= 0.16:
                self.finish_left_hand_scaling()
        if not self.is_scaling_mode:
            self.was_left_pinching_prev = False
            self.left_ctrl_pt = None
            self.left_drive_pt = None
            self.left_active_axis = None
            self.target_scale_item = self.active_menu_item
