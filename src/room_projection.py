"""3B stüdyo odası ve ekran koordinatları arasındaki dönüşümler."""

import math


class RoomProjection:
    """Ekran pikselleri (sx, sy) ile normalize zemin koordinatları (u, v in [-0.5, 0.5]) arasında çift yönlü projeksiyon sağlar."""

    def screen_to_room_uv(self, sx, sy, w=1280, h=720):
        """Ekran pikselini (sx, sy) normalize 3B zemin koordinatlarına (u, v) dönüştürür."""
        size_info = self.current_size
        W = float(size_info["w"])
        D = float(size_info["d"])
        scale = float(size_info["scale"])
        cx = float(size_info["cx"])
        cy = float(size_info["cy"])

        yaw_rad = math.radians(self.camera_yaw)
        pitch_rad = math.radians(self.CAMERA_PITCH)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        sin_x = max(1e-4, math.sin(pitch_rad))

        # Ekran ofsetini kamera düzlemine normalize et ve y=0 zemin düzlemi için ters pitch uygula
        rx_norm = (float(sx) - cx) / scale
        ry_norm = -(float(sy) - cy) / scale
        rz_norm = -ry_norm / sin_x

        # Ters yaw dönüşü ile 3B dünya (x, z) konumunu bulup oda boyutlarına normalize et
        x_3d = cos_y * rx_norm - sin_y * rz_norm
        z_3d = sin_y * rx_norm + cos_y * rz_norm

        u = -x_3d / W
        v = -z_3d / D
        return float(u), float(v)

    def room_uv_to_screen(self, u, v, w=1280, h=720):
        """Normalize oda koordinatlarını (u, v) ekran pikseline (sx, sy) izdüşürür."""
        size_info = self.current_size
        W = float(size_info["w"])
        D = float(size_info["d"])
        scale = float(size_info["scale"])
        cx = float(size_info["cx"])
        cy = float(size_info["cy"])

        x_3d = -float(u) * W
        z_3d = -float(v) * D

        yaw_rad = math.radians(self.camera_yaw)
        pitch_rad = math.radians(self.CAMERA_PITCH)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        sin_x = math.sin(pitch_rad)

        # İleri izometrik projeksiyon: önce yaw, ardından zemin (y=0) için pitch dönüşü
        rx_norm = cos_y * x_3d + sin_y * z_3d
        rz_norm = -sin_y * x_3d + cos_y * z_3d
        ry_norm = -sin_x * rz_norm

        sx = cx + rx_norm * scale
        sy = cy - ry_norm * scale
        return float(sx), float(sy)

    def clamp_position(
        self,
        x,
        y,
        w=1280,
        h=720,
        ground_offset_y=0.0,
        margin_u=0.05,
        margin_v=0.05,
    ):
        """
        Mobilya konumunu eşyanın yönüne bağlı duvar paylarını gözeterek 3B oda sınırları içinde tutar.
        İmleç zemin eşkenar dörtgeninin dışına (duvarların üzerine veya ön kenar altına) çıktığında,
        3B eksenlerde çapraz sıçrama yapmak yerine 2B ekran dörtgeni üzerinde elin yatay hizasına en yakın
        geçerli zemin noktasına izdüşürür.
        """
        # Eşyanın görsel merkezinden zemin temas noktasına inip oda sınırlarını kontrol et
        gx_target = float(x)
        gy_target = float(y) + float(ground_offset_y)
        u, v = self.screen_to_room_uv(gx_target, gy_target, w=w, h=h)
        max_u = max(0.32, 0.49 - float(margin_u))
        max_v = max(0.32, 0.49 - float(margin_v))

        if (-max_u <= u <= max_u) and (-max_v <= v <= max_v):
            sx, sy_ground = gx_target, gy_target
        else:
            sx, sy_ground = self._project_to_floor_quad(gx_target, gy_target, max_u, max_v, w=w, h=h)

        # Zemin noktasından tekrar mobilyanın merkez y konumuna çık ve ekran güvenlik sınırlarına kırp
        sy = sy_ground - float(ground_offset_y)
        return (
            float(max(85.0, min(w - 85.0, sx))),
            float(max(160.0, min(h - 55.0, sy))),
        )

    def _project_to_floor_quad(self, gx, gy, max_u, max_v, w=1280, h=720):
        """Ekran noktasını (gx, gy) geçerli 3B zemin dörtgeninin en yakın kenar noktasına izdüşürür."""
        corners = (
            self.room_uv_to_screen(-max_u, -max_v, w=w, h=h),
            self.room_uv_to_screen(max_u, -max_v, w=w, h=h),
            self.room_uv_to_screen(max_u, max_v, w=w, h=h),
            self.room_uv_to_screen(-max_u, max_v, w=w, h=h),
        )
        # Yatay (X) hizaya dikeyden daha fazla ağırlık vererek duvar boyunca kaydırmayı doğal tut
        wx = 1.65
        best_px, best_py = corners[0]
        best_cost = float("inf")

        for i in range(4):
            ax, ay = corners[i]
            bx, by = corners[(i + 1) % 4]
            dx = bx - ax
            dy = by - ay
            denom = wx * dx * dx + dy * dy
            if denom > 1e-6:
                # Ağırlıklı iç çarpımla doğru parçası üzerindeki en yakın parametre t in [0, 1]
                t = (wx * dx * (gx - ax) + dy * (gy - ay)) / denom
                t = max(0.0, min(1.0, t))
            else:
                t = 0.0
            px = ax + t * dx
            py = ay + t * dy
            cost = wx * (px - gx) ** 2 + (py - gy) ** 2
            if cost < best_cost:
                best_cost = cost
                best_px, best_py = px, py

        return best_px, best_py
