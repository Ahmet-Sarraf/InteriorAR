"""Kapı, pencere ve mobilya yerleşim sınırları."""

import math


class RoomArchitecture:
    """Kapı/pencere açıklık denetimi, duvar mesafeleri ve duvar eşyası montaj projeksiyonu sağlar."""

    def get_door_uv_zone(self):
        """-X duvarındaki kapının 90 cm açılma alanı için normalize (u, v) bölgesini döner."""
        sz = self.current_size
        door_cfg = getattr(self, "current_door", None) or {}
        w_m = max(1.0, float(sz["w_m"]))
        d = max(1.0, float(sz["d"]))
        z_far = float(door_cfg.get("z_far", 1.35))
        z_near = float(door_cfg.get("z_near", 0.38))
        # Kapının odaya doğru açılma derinliğini (yaklaşık 95 cm) ve duvar boyunca aralığını UV'ye çevir
        swing_u = min(0.30, 0.95 / w_m)
        v_min = max(-0.48, 0.5 - (z_far / d))
        v_max = min(0.48, 0.5 - (z_near / d))
        return {
            "u_min": 0.5 - swing_u,
            "u_max": 0.5,
            "v_min": v_min,
            "v_max": v_max,
            "height_m": 2.0,
        }

    def get_window_uv_zone(self):
        """+Z penceresinin gün ışığı açıklığı için normalize (u, v) bölgesini döner."""
        sz = self.current_size
        win_cfg = getattr(self, "current_window", None) or {}
        d_m = max(1.0, float(sz["d_m"]))
        h_val = max(1.0, float(sz["h"]))
        x1_ratio = float(win_cfg.get("x1_ratio", 0.24))
        x2_ratio = float(win_cfg.get("x2_ratio", -0.18))
        y1 = float(win_cfg.get("y1", 0.62))
        y2_margin = float(win_cfg.get("y2_margin", 0.28))
        # Pencere genişliğini UV u aralığına, pencere önündeki ~55 cm temizlik bandını v aralığına çevir
        u_a, u_b = -x1_ratio, -x2_ratio
        clear_v = min(0.24, 0.55 / d_m)
        return {
            "u_min": min(u_a, u_b),
            "u_max": max(u_a, u_b),
            "v_min": -0.5,
            "v_max": -0.5 + clear_v,
            "sill_ratio": y1 / h_val,
            "top_ratio": max((y1 + 0.05) / h_val, (h_val - y2_margin) / h_val),
        }

    def check_item_architectural_obstruction(self, item):
        """
        Bir mobilyanın kapı açılma yayını veya panoramik pencere açıklığını kapatıp
        kapatmadığını denetler; ihlal varsa Türkçe uyarı metni, yoksa None döner.
        """
        # Halı, tavan lambası ve duvara asılı olmayan masa üstü eşyalar mimari geçişi engellemez
        if item is None or item.is_floor_item or item.is_ceiling_item:
            return None
        if item.is_tabletop_item and not item.is_wall_item:
            return None

        # Eşyanın dönüş açısına (kamera yaw'ı 215° referans alınarak) göre UV ayak izini hesapla
        pitch_deg = self.CAMERA_PITCH
        off_y = item.get_ground_offset_y(pitch_deg=pitch_deg)
        u, v = self.screen_to_room_uv(item.pos[0], item.pos[1] + off_y)

        dx, dy, dz = getattr(item.model, "dimensions", (0.6, 0.6, 0.3))
        rel_rad = math.radians(float(item.rotation_y) - 215.0)
        cos_r, sin_r = abs(math.cos(rel_rad)), abs(math.sin(rel_rad))
        sz = self.current_size
        room_w_px = max(1.0, float(sz["w"]) * float(sz["scale"]))
        room_d_px = max(1.0, float(sz["d"]) * float(sz["scale"]))
        half_u = 0.44 * float(item.scale) * (float(dx) * cos_r + float(dz) * sin_r) / room_w_px
        half_v = 0.44 * float(item.scale) * (float(dx) * sin_r + float(dz) * cos_r) / room_d_px

        # Eşyanın duvar yüksekliğine oranla alt ve üst dikey aralığını hesapla
        cos_p = math.cos(math.radians(pitch_deg))
        wall_h_px = max(1.0, float(sz["h"]) * float(sz["scale"]) * cos_p)
        item_bot_ratio = float(item.elevation_px) / wall_h_px
        item_top_ratio = (float(item.elevation_px) + float(dy) * float(item.scale) * cos_p) / wall_h_px

        # Kapı alanı kontrolü: kapı üst kasasından aşağıda kalan tüm eşyalar engel sayılır
        door = self.get_door_uv_zone()
        overlaps_door_uv = (
            (u + half_u > door["u_min"]) and (u - half_u < door["u_max"])
            and (v + half_v > door["v_min"]) and (v - half_v < door["v_max"])
        )
        if overlaps_door_uv and item_bot_ratio < 0.82:
            return "KAPI ÖNÜ ENGELLİ!"

        # Pencere alanı kontrolü: alçak eşyalar (ör. pencere altı koltuk) denizlik altında kalıyorsa izin verilir
        win = self.get_window_uv_zone()
        overlaps_win_uv = (
            (u + half_u > win["u_min"]) and (u - half_u < win["u_max"])
            and (v + half_v > win["v_min"]) and (v - half_v < win["v_max"])
        )
        if overlaps_win_uv:
            if item.is_wall_item:
                if item_top_ratio > win["sill_ratio"] and item_bot_ratio < win["top_ratio"]:
                    return "PENCERE ÖNÜ ENGELLİ!"
            elif item_top_ratio > win["sill_ratio"] + 0.06:
                return "PENCERE ÖNÜ ENGELLİ!"

        return None

    def get_nearest_wall_distances_cm(self, u, v, margin_u=0.05, margin_v=0.05):
        """(u, v) konumundaki bir eşyanın 4 oda duvarına olan net mesafelerini cm cinsinden döner."""
        sz = self.current_size
        w_cm = float(sz["w_m"]) * 100.0
        d_cm = float(sz["d_m"]) * 100.0
        return {
            "u_neg_cm": max(0, int(round((u + 0.5 - margin_u) * w_cm))),
            "u_pos_cm": max(0, int(round((0.5 - u - margin_u) * w_cm))),
            "v_neg_cm": max(0, int(round((v + 0.5 - margin_v) * d_cm))),
            "v_pos_cm": max(0, int(round((0.5 - v - margin_v) * d_cm))),
        }

    def get_back_wall_signs(self):
        """3B stüdyo modunda görünür olan iki arka duvarın (bx, bz) işaretlerini döner."""
        ry = math.radians(self.camera_yaw)
        bx = -1.0 if math.sin(ry) < 0.0 else 1.0
        bz = 1.0 if math.cos(ry) < 0.0 else -1.0
        return bx, bz

    def screen_to_wall_mount(
        self,
        sx,
        sy,
        ground_offset_y=0.0,
        item_scale=100.0,
        item_dims=(0.6, 0.6, 0.3),
        w=1280,
        h=720,
    ):
        """
        2B ekran noktasını (sx, sy) görünür iki arka 3B duvardan (X veya Z duvarı) yakın olanına
        izdüşürerek duvar eşyalarının duvar boyunca ve dikey yükseklikte kaymasını sağlar.
        Dönüş:
            (pos_x, pos_y, elevation_px, target_rot_y, wall_label, guide_p1, guide_p2, height_cm)
        """
        size_info = self.current_size
        W = float(size_info["w"])
        D = float(size_info["d"])
        H = float(size_info["h"])
        scale = float(size_info["scale"])
        cx = float(size_info["cx"])

        yaw_rad = math.radians(self.camera_yaw)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        cos_x = max(1e-4, math.cos(math.radians(self.CAMERA_PITCH)))

        bx, bz = self.get_back_wall_signs()
        dx, dy, dz = [float(v) for v in item_dims]
        rx_norm = (float(sx) - cx) / max(1.0, scale)

        # Eşyanın tavanı aşmayacak biçimde çıkabileceği azami/asgari ekran yüksekliği (piksel)
        max_elev = max(24.0, (H * scale - 0.85 * dy * float(item_scale)) * cos_x)
        min_elev = 4.0

        # Aday 1: Arka X-duvarı (eşyanın kalınlığı kadar duvardan öne çekip duvar boyunca kenar payı uygula)
        inset_u = min(0.08, max(0.012, (0.44 * dz * float(item_scale)) / max(1.0, W * scale)))
        u_xwall = -bx * (0.495 - inset_u)
        x3d_xw = -u_xwall * W
        z3d_xw = (rx_norm - cos_y * x3d_xw) / (sin_y if abs(sin_y) > 1e-4 else 1e-4)
        along_margin_v = min(0.18, max(0.03, (0.48 * dx * float(item_scale)) / max(1.0, D * scale)))
        v_xwall = max(-0.48 + along_margin_v, min(0.48 - along_margin_v, -z3d_xw / D))

        x_wall = self._score_wall_mount(
            u_xwall, v_xwall, sx, sy, ground_offset_y, min_elev, max_elev, w, h
        )

        # Aday 2: Arka Z-duvarı (benzer biçimde duvardan iç pay ve yatay köşe payı hesapla)
        inset_v = min(0.08, max(0.012, (0.44 * dz * float(item_scale)) / max(1.0, D * scale)))
        v_zwall = -bz * (0.495 - inset_v)
        z3d_zw = -v_zwall * D
        x3d_zw = (rx_norm - sin_y * z3d_zw) / (cos_y if abs(cos_y) > 1e-4 else 1e-4)
        along_margin_u = min(0.18, max(0.03, (0.48 * dx * float(item_scale)) / max(1.0, W * scale)))
        u_zwall = max(-0.48 + along_margin_u, min(0.48 - along_margin_u, -x3d_zw / W))

        z_wall = self._score_wall_mount(
            u_zwall, v_zwall, sx, sy, ground_offset_y, min_elev, max_elev, w, h
        )

        # İmlece ekran mesafesi daha küçük olan duvarı seç ve eşyayı o duvara paralel döndür
        if x_wall[3] <= z_wall[3]:
            rot_y = 125.0 if bx < 0.0 else 305.0
            wall_lbl = "KAPI DUVARI" if bx < 0.0 else "YAN DUVAR"
            guide_uvs = ((u_xwall, -0.45), (u_xwall, 0.45))
            mount = x_wall
        else:
            rot_y = 215.0 if bz > 0.0 else 35.0
            wall_lbl = "PENCERE DUVARI" if bz > 0.0 else "ÖN DUVAR"
            guide_uvs = ((-0.45, v_zwall), (0.45, v_zwall))
            mount = z_wall

        gx, pos_y, elevation, _ = mount
        g1, g2 = self._wall_mount_guides(guide_uvs, ground_offset_y, elevation, w, h)
        # Standart 270 cm tavan yüksekliği referansıyla yerden yüksekliği cm cinsine çevir
        height_cm = int(round((elevation / max(1.0, H * scale * cos_x)) * 270.0))
        return float(gx), float(pos_y), float(elevation), rot_y, wall_lbl, g1, g2, height_cm

    def _score_wall_mount(self, u, v, sx, sy, ground_offset_y, min_elev, max_elev, w, h):
        """Aday duvar (u, v) noktası için dikey yüksekliği sınırlar ve imlece kare uzaklığı hesaplar."""
        gx, gy = self.room_uv_to_screen(u, v, w=w, h=h)
        pos_y = gy - float(ground_offset_y)
        elevation = max(min_elev, min(max_elev, pos_y - float(sy)))
        visible_y = pos_y - elevation
        distance_squared = (gx - float(sx)) ** 2 + (visible_y - float(sy)) ** 2
        return gx, pos_y, elevation, distance_squared

    def _wall_mount_guides(self, guide_uvs, ground_offset_y, elevation, w, h):
        """Duvar montajı sırasında çizilen yatay hizalama kılavuz çizgisinin iki uç ekran noktasını döner."""
        guide_points = (self.room_uv_to_screen(u, v, w=w, h=h) for u, v in guide_uvs)
        return tuple((x, y - float(ground_offset_y) - elevation) for x, y in guide_points)
