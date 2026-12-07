"""3B stüdyo odası ve ekran koordinatları arasındaki dönüşümler."""

import math


class RoomProjection:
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

        rx_norm = (float(sx) - cx) / scale
        ry_norm = -(float(sy) - cy) / scale
        rz_norm = -ry_norm / sin_x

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
        """Mobilya konumunu eşyanın yönüne bağlı duvar paylarını gözeterek 3B oda sınırları içinde tutar."""
        gy = float(y) + float(ground_offset_y)
        u, v = self.screen_to_room_uv(x, gy, w=w, h=h)
        max_u = max(0.32, 0.49 - float(margin_u))
        max_v = max(0.32, 0.49 - float(margin_v))
        u_clamped = max(-max_u, min(max_u, u))
        v_clamped = max(-max_v, min(max_v, v))
        sx, sy_ground = self.room_uv_to_screen(u_clamped, v_clamped, w=w, h=h)
        sy = sy_ground - float(ground_offset_y)

        return (
            float(max(115.0, min(w - 115.0, sx))),
            float(max(160.0, min(h - 55.0, sy))),
        )
