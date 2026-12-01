"""Oda görünümü ve canlı AR kalibrasyonu eylemleri."""

class StudioViewActions:
    def _action_view_toggle(self):
        old_td, old_ar = self.top_down_mode, self.ar_camera_mode
        self.ar_camera_mode = False
        self.top_down_mode = not self.top_down_mode
        self.room.convert_scene_positions(
            self.scene_items, from_top_down=old_td, to_top_down=self.top_down_mode, from_ar=old_ar, to_ar=False
        )
        mode_lbl = "2B Kuşbakışı Kat Planı" if self.top_down_mode else "3B İzometrik Stüdyo"
        self.set_status(f"GÖRÜNÜM DEĞİŞTİ: {mode_lbl} (Eşya konumları korundu)", "INFO")

    def _action_ar_toggle(self):
        if not self.has_camera:
            self.set_status("UYARI: Kamera bulunmadığı için Canlı AR modu kullanılamıyor.", "WARNING")
            return
        old_td, old_ar = self.top_down_mode, self.ar_camera_mode
        self.ar_camera_mode = not self.ar_camera_mode
        if self.ar_camera_mode:
            self.top_down_mode = False
            self.room.convert_scene_positions(
                self.scene_items, from_top_down=old_td, to_top_down=False, from_ar=old_ar, to_ar=True
            )
            self.set_status("CANLI AR KAMERA AKTİF: Gerçek odanıza 3B mobilya yerleştirin ([ / ] ile eğim ayarı)!", "SUCCESS")
        else:
            self.room.convert_scene_positions(
                self.scene_items, from_top_down=old_td, to_top_down=False, from_ar=old_ar, to_ar=False
            )
            self.set_status("3B SANAL STÜDYO AKTİF: Sanal mimari mekana dönüldü.", "SUCCESS")

    def _action_room_floor(self):
        self.push_undo()
        self.set_status(f"ZEMİN DEĞİŞTİ: {self.room.cycle_floor()['name']}", "SUCCESS")

    def _action_room_wall(self):
        self.push_undo()
        self.set_status(f"DUVAR DEĞİŞTİ: {self.room.cycle_wall()['name']}", "SUCCESS")

    def _action_room_size(self, w, h):
        self.push_undo()
        uv_list = self._capture_room_uvs(self.top_down_mode, self.ar_camera_mode, w=w, h=h)
        old_ppm = self.room.get_px_per_meter()
        sz = self.room.cycle_size()
        ratio = self.room.get_px_per_meter() / max(1.0, old_ppm)
        self._apply_room_uvs(uv_list, self.top_down_mode, self.ar_camera_mode, w=w, h=h, scale_ratio=ratio)
        self.set_status(f"ODA BOYUTU: {sz['name']} (Mobilyalar gerçek cm ölçüsünde ölçeklendi)", "SUCCESS")

    def _action_rotate_room(self, w, h):
        self.push_undo()
        old_td = self.top_down_mode
        self.top_down_mode = False
        uv_list = self._capture_room_uvs(old_td, self.ar_camera_mode, w=w, h=h)
        new_yaw = self.room.cycle_view_angle(1)
        self._apply_room_uvs(uv_list, False, self.ar_camera_mode, w=w, h=h)
        self.set_status(f"ODA DÖNDÜRÜLDÜ: Köşe {self.room.view_angle_idx + 1}/4 ({int(new_yaw)}°)", "INFO")

    def _action_ar_pitch_down(self, w, h):
        self.adjust_ar_calibration(d_pitch=-2.0, w=w, h=h)

    def _action_ar_pitch_up(self, w, h):
        self.adjust_ar_calibration(d_pitch=2.0, w=w, h=h)

    def _action_ar_height_up(self, w, h):
        self.adjust_ar_calibration(d_cy=-12.0, w=w, h=h)

    def _action_ar_height_dn(self, w, h):
        self.adjust_ar_calibration(d_cy=12.0, w=w, h=h)

    def _action_ar_edges(self):
        self.ar_edge_overlay = not self.ar_edge_overlay
        self.set_status(f"CANNY + HOUGH KENAR ALGILAMA: {'AÇIK' if self.ar_edge_overlay else 'KAPALI'}", "INFO")

    def _action_ar_homography(self):
        self.ar_picking_homography = not self.ar_picking_homography
        self.ar_pick_points = []
        if self.ar_picking_homography:
            self.set_status("4-NOKTA HOMOGRAFİ: Gerçek zeminde 4 köşe noktasına tıklayın/çimdikleyin (1/4).", "HOLDING")
        else:
            self.set_status("4-Nokta zemin seçimi iptal edildi.", "INFO")

    def _action_ar_reset(self, w, h):
        self.ar_picking_homography = False
        self.ar_pick_points = []
        self.adjust_ar_calibration(reset=True, w=w, h=h)

    def _capture_room_uvs(self, top_down, ar_mode, w=1280, h=720):
        pitch = self.room.ar_pitch if ar_mode else 16.0
        return [
            self.room.screen_to_room_uv(
                it.pos[0],
                it.pos[1] + it.get_ground_offset_y(top_down_mode=top_down, pitch_deg=pitch),
                top_down_mode=top_down,
                w=w,
                h=h,
                ar_camera_mode=ar_mode,
            )
            for it in self.scene_items
        ]

    def _apply_room_uvs(self, uv_list, top_down, ar_mode, w=1280, h=720, clamp_uv=False, scale_ratio=1.0):
        pitch = self.room.ar_pitch if ar_mode else 16.0
        for it, (u, v) in zip(self.scene_items, uv_list):
            if scale_ratio != 1.0:
                it.scale = max(45.0, min(350.0, it.scale * scale_ratio))
                if it.is_wall_item or it.is_ceiling_item:
                    it.elevation_px = float(it.elevation_px) * scale_ratio
            if clamp_uv:
                lim = 0.49 if getattr(it, "is_wall_item", False) else 0.46
                u = max(-lim, min(lim, u))
                v = max(-lim, min(lim, v))
            nx, ny = self.room.room_uv_to_screen(u, v, top_down_mode=top_down, w=w, h=h, ar_camera_mode=ar_mode)
            it.pos[0] = float(nx)
            it.pos[1] = float(ny - it.get_ground_offset_y(top_down_mode=top_down, pitch_deg=pitch))

    def adjust_ar_calibration(self, d_pitch=0.0, d_cy=0.0, reset=False, w=1280, h=720):
        uv_pts = self._capture_room_uvs(False, True, w=w, h=h)
        if reset:
            self.room.ar_pitch = 16.0
            self.room.ar_cy_offset = 0.0
            self.room.clear_ar_homography()
        else:
            self.room.adjust_ar_calibration(d_pitch=d_pitch, d_cy=d_cy)
        self._apply_room_uvs(uv_pts, False, True, w=w, h=h)
        self.set_status(
            f"AR KALİBRASYON: Eğim {int(self.room.ar_pitch)}° | Yükseklik {int(self.room.ar_cy_offset)}px",
            "INFO",
        )
