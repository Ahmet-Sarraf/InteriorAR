"""
Sol El Ölçekleme ve Döndürme Kontrol Modülü
Sol el çimdik sürüklemesiyle seçili veya yakındaki mobilyanın boyutunu (yukarı/aşağı)
ve 360° yatay dönüş açısını (sağ/sol) tek eksene kilitlenerek hassas biçimde ayarlar.
"""

import math
import time
from src.cursor import _OneEuroAxis
from src.physics import compute_left_hand_anchor_transform

class LeftHandControl:
    """StudioController için sol el hedef seçimi, ölçekleme ve döndürme karışım sınıfı."""

    def process_left_hand(self, left_hand, tracker, frame_h=720, frame_w=1280):
        """Sol elin konum ve çimdik durumunu işler; hedef mobilyayı kilitler ve dönüşümü günceller."""
        now_t = time.time()
        if self.is_input_locked or self.fist_hold_active or self.drawer.is_open or tracker is None:
            if self.is_scaling_mode:
                self.finish_left_hand_scaling()
            self.was_left_pinching_prev = False
            self.left_pinch_streak = 0
            self._prev_left_drive_pt = None
            self._prev_left_drive_y = None
            self._left_pointing_vec = None
            self._left_prev_pinch_dist = None
            self._left_pinch_candidate = None
            self.left_ctrl_pt = None
            self.left_drive_pt = None
            self.target_scale_item = None if self.is_input_locked else self.active_menu_item
            return
        if left_hand is None:
            self._handle_missing_left_hand(now_t)
            return

        left_pinch, pinch_dist, palm_vy, palm_speed = self._sample_left_hand(
            left_hand, tracker, frame_w=frame_w, frame_h=frame_h
        )
        hovered_left_item = self._find_left_hand_target(self.left_ctrl_pt)
        if not left_pinch:
            self._left_pinch_candidate = hovered_left_item
        # Hedef önceliği: sağ elde tutulan -> çimdik öncesi aday -> sol el altındaki -> son aktif eşya
        effective_target = (
            self.held_item
            or (self._left_pinch_candidate if left_pinch and self._left_pinch_candidate in self.scene_items else None)
            or hovered_left_item
            or self.active_menu_item
        )
        self._arm_left_hand(left_pinch, palm_vy, palm_speed, frame_h, now_t, effective_target)
        if self.is_scaling_mode:
            self._update_left_hand_transform(left_hand, tracker, left_pinch, pinch_dist, now_t)
        else:
            self.target_scale_item = effective_target
        self.was_left_pinching_prev = left_pinch

    def finish_left_hand_scaling(self):
        """Sol el dönüşüm oturumunu kapatır, yakın oda yönlerine mıknatıslı açı hizalaması yapar ve soğuma süresi başlatır."""
        if not self.is_scaling_mode:
            return
        now_f = time.time()
        if self.left_locked_item is not None and self.left_locked_item in self.scene_items:
            if self.left_active_axis == "ROTATE":
                # İzometrik odanın 4 ana duvar yönüne (35°, 125°, 215°, 305°) ±5.5° içindeyse mıknatıslı hizala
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
        # İki el eşzamanlı kullanımından çıkarken sağ elin tutma ofsetini yeni boyuta göre yeniden hizala
        if self.held_item is not None and self.cursor.get_pos() is not None:
            cpos = self.cursor.get_pos()
            eff_y = self.held_item.get_visual_anchor_y()
            self.offset_x = self.held_item.pos[0] - cpos[0]
            self.offset_y = eff_y - cpos[1]

    def _find_left_hand_target(self, pt):
        """
        Sol el hedef seçiminde masa üzerindeki küçük eşyalara (bilgisayar, kitap, lamba vb.)
        ve sol elin yakın çevresindeki nesnelere öncelik verir.
        """
        if pt is None or not self.scene_items:
            return None
        lx, ly = float(pt[0]), float(pt[1])
        direct_hit = self._find_hit_item((int(round(lx)), int(round(ly))))

        if direct_hit is not None and (direct_hit.is_tabletop_item or direct_hit.is_wall_item):
            return direct_hit

        # Masa/ünite üzerindeyken veya hemen yanındayken üstteki küçük eşyayı (bilgisayar, kitap vb.) yakala
        best_elevated = None
        best_elev_dist = float("inf")
        for it in self.scene_items:
            if not (it.is_tabletop_item or it.is_wall_item):
                continue
            if it.bounding_box == (0, 0, 0, 0) and len(it.model.vertices) > 0:
                it._compute_frame_transform((720, 1280))
            if it.contains_point((lx, ly), pad=28):
                vcx = float(it.pos[0])
                vcy = float(it.pos[1]) - float(it.elevation_px)
                dist = math.hypot(lx - vcx, ly - vcy)
                if dist < best_elev_dist:
                    best_elev_dist = dist
                    best_elevated = it
        if best_elevated is not None:
            return best_elevated

        if direct_hit is not None:
            return direct_hit

        # Doğrudan temas yoksa uzaktaki son menü eşyasına atlamak yerine sol ele en yakın (<=115px) eşyayı seç
        best_near = None
        best_near_dist = 115.0
        for it in self.scene_items:
            if it.bounding_box == (0, 0, 0, 0) and len(it.model.vertices) > 0:
                it._compute_frame_transform((720, 1280))
            x1, y1, x2, y2 = it.bounding_box
            dx = max(float(x1) - lx, 0.0, lx - float(x2))
            dy = max(float(y1) - ly, 0.0, ly - float(y2))
            box_dist = math.hypot(dx, dy)
            if box_dist < best_near_dist:
                best_near_dist = box_dist
                best_near = it
        return best_near

    def _sample_left_hand(self, left_hand, tracker, frame_w=1280, frame_h=720):
        """
        Sol el için görsel hedef imlecini (`left_ctrl_pt`, 1€ filtreli) ve dönüşüm sürme
        noktasını (`left_drive_pt`, kararlı avuç merkezi EMA) hesaplar.
        """
        left_pinch, lx_raw, ly_raw, pinch_dist = tracker.get_pinch(
            left_hand,
            threshold_px=40,
            adaptive=True,
            was_pinching=(self.was_left_pinching_prev or self.is_scaling_mode),
        )
        palm_sz = tracker.get_hand_depth_size(left_hand) if hasattr(tracker, "get_hand_depth_size") else 110.0
        safe_psz = max(25.0, float(palm_sz))

        # Sol elde de çimdik anında işaret parmağının aşağı bükülmesiyle hedeften kaymayı önle
        ix, iy = float(left_hand[8][0]), float(left_hand[8][1])
        kx = 0.5 * (float(left_hand[5][0]) + float(left_hand[9][0]))
        ky = 0.5 * (float(left_hand[5][1]) + float(left_hand[9][1]))
        curr_off = (ix - kx, iy - ky)

        pinch_closing = (
            self._left_prev_pinch_dist is not None
            and (pinch_dist - self._left_prev_pinch_dist) < -2.5
            and (pinch_dist / safe_psz) < 0.36
        )
        in_pinch = left_pinch or self.was_left_pinching_prev or self.is_scaling_mode or pinch_closing
        if self._left_pointing_vec is None:
            self._left_pointing_vec = curr_off
        elif not in_pinch:
            self._left_pointing_vec = (
                0.10 * self._left_pointing_vec[0] + 0.90 * curr_off[0],
                0.10 * self._left_pointing_vec[1] + 0.90 * curr_off[1],
            )
        self._left_prev_pinch_dist = pinch_dist

        raw_lx = kx + self._left_pointing_vec[0]
        raw_ly = ky + self._left_pointing_vec[1]
        if not isinstance(tracker, type):
            x_min, x_max = frame_w * 0.14, frame_w * 0.76
            y_min, y_max = frame_h * 0.12, frame_h * 0.82
            raw_lx = max(0.0, min(float(frame_w - 1), (raw_lx - x_min) / max(1.0, (x_max - x_min)) * frame_w))
            raw_ly = max(0.0, min(float(frame_h - 1), (raw_ly - y_min) / max(1.0, (y_max - y_min)) * frame_h))

        palm_raw = tracker.get_stable_palm_anchor(left_hand) or (float(lx_raw), float(ly_raw))

        if not hasattr(self, "_left_vis_fx") or self._left_vis_fx is None:
            self._left_vis_fx = _OneEuroAxis(min_cutoff=2.4, beta=0.045, d_cutoff=2.5)
            self._left_vis_fy = _OneEuroAxis(min_cutoff=2.4, beta=0.045, d_cutoff=2.5)
        now_f = time.time()
        if self.left_ctrl_pt is None:
            self._left_vis_fx = _OneEuroAxis(min_cutoff=2.4, beta=0.045, d_cutoff=2.5)
            self._left_vis_fy = _OneEuroAxis(min_cutoff=2.4, beta=0.045, d_cutoff=2.5)
        self.left_ctrl_pt = (
            self._left_vis_fx.filter(raw_lx, now_f),
            self._left_vis_fy.filter(raw_ly, now_f),
        )

        # Sürükleme deltası için parmak ucu yerine çimdikte sabit kalan avuç içi merkezini EMA ile takip et
        if self.left_drive_pt is None:
            self.left_drive_pt = (float(palm_raw[0]), float(palm_raw[1]))
            palm_vy = 0.0
            palm_speed = 0.0
        else:
            prev_pt = self._prev_left_drive_pt if self._prev_left_drive_pt is not None else self.left_drive_pt
            prev_y = self._prev_left_drive_y if self._prev_left_drive_y is not None else self.left_drive_pt[1]
            self.left_drive_pt = (
                0.45 * float(palm_raw[0]) + 0.55 * self.left_drive_pt[0],
                0.45 * float(palm_raw[1]) + 0.55 * self.left_drive_pt[1],
            )
            palm_vy = self.left_drive_pt[1] - prev_y
            palm_speed = math.hypot(self.left_drive_pt[0] - prev_pt[0], self.left_drive_pt[1] - prev_pt[1])
        self._prev_left_drive_pt = self.left_drive_pt
        self._prev_left_drive_y = self.left_drive_pt[1]
        return left_pinch, pinch_dist, palm_vy, palm_speed

    def _arm_left_hand(self, left_pinch, palm_vy, palm_speed, frame_h, now_t, hovered_left_item):
        """İstemsiz tetiklemeleri eleyerek ardışık 3 kararlı çimdik karesinde sol el dönüşüm modunu başlatır."""
        # Alt dinlenme bölgesinde, el aşağı indirilirken veya hızlı sallanırken çimdik başlatma
        in_rest_zone = self.left_drive_pt[1] > (float(frame_h) * 0.78)
        dropping_down = palm_vy > 5.0
        moving_too_fast = palm_speed > 16.0
        if not self.is_scaling_mode:
            if left_pinch and (now_t >= self.left_rearm_until) and not in_rest_zone and not dropping_down and not moving_too_fast:
                self.left_pinch_streak += 1
            else:
                self.left_pinch_streak = 0

        # 1. Ardışık 3 kare boyunca kararlı çimdik onaylandığında sürüklemeyi başlat
        if not self.is_scaling_mode and self.left_pinch_streak >= 3:
            chosen = hovered_left_item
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
        """Kilitli mobilyanın boyut ve dönüş açısını başlangıç çapasına göre günceller veya bırakışta sabitler."""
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
        """Sol el kameradan çıktığında kısa tolerans süresi tanır, sürerse dönüşümü kapatıp durumu temizler."""
        self.left_pinch_streak = 0
        self._prev_left_drive_pt = None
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
            self._left_pointing_vec = None
            self._left_prev_pinch_dist = None
            self._left_pinch_candidate = None
            self.left_active_axis = None
            self.target_scale_item = self.active_menu_item
