"""Oda ve ekran koordinatları arasındaki dönüşümler."""

import math
import cv2
import numpy as np

class RoomProjection:
    def get_effective_view_params(self, ar_camera_mode=False):
        """3B Stüdyo veya Canlı AR modu için aktif (pitch_deg, cy_offset) çiftini döner."""
        if ar_camera_mode:
            return float(self.ar_pitch), float(self.ar_cy_offset)
        return 16.0, 0.0

    def screen_to_room_uv(self, sx, sy, top_down_mode=False, w=1280, h=720, ar_camera_mode=False):
        """Ekran pikselini (sx, sy) normalize oda koordinatlarına (u, v) dönüştürür."""
        if ar_camera_mode and not top_down_mode and self._ar_H_inv is not None:
            pt = np.array([[[float(sx), float(sy)]]], dtype=np.float32)
            uv = cv2.perspectiveTransform(pt, self._ar_H_inv)[0, 0]
            return float(uv[0]), float(uv[1])

        if top_down_mode:
            rx1, ry1, rx2, ry2 = self.get_2d_room_bounds(w, h)
            bw = max(1.0, float(rx2 - rx1))
            bh = max(1.0, float(ry2 - ry1))
            cx_2d = 0.5 * (rx1 + rx2)
            cy_2d = 0.5 * (ry1 + ry2)
            u = (float(sx) - cx_2d) / bw
            v = (float(sy) - cy_2d) / bh
            return float(u), float(v)

        size_info = self.current_size
        W = float(size_info["w"])
        D = float(size_info["d"])
        scale = float(size_info["scale"])
        pitch_deg, cy_off = self.get_effective_view_params(ar_camera_mode)
        cx = float(size_info["cx"])
        cy = float(size_info["cy"]) + cy_off

        yaw_rad = math.radians(self.camera_yaw)
        pitch_rad = math.radians(pitch_deg)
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

    def room_uv_to_screen(self, u, v, top_down_mode=False, w=1280, h=720, ar_camera_mode=False):
        """Normalize oda koordinatlarını (u, v) ekran pikseline (sx, sy) izdüşürür."""
        if ar_camera_mode and not top_down_mode and self._ar_H is not None:
            pt = np.array([[[float(u), float(v)]]], dtype=np.float32)
            sc = cv2.perspectiveTransform(pt, self._ar_H)[0, 0]
            return float(sc[0]), float(sc[1])

        if top_down_mode:
            rx1, ry1, rx2, ry2 = self.get_2d_room_bounds(w, h)
            bw = float(rx2 - rx1)
            bh = float(ry2 - ry1)
            cx_2d = 0.5 * (rx1 + rx2)
            cy_2d = 0.5 * (ry1 + ry2)
            sx = cx_2d + float(u) * bw
            sy = cy_2d + float(v) * bh
            return float(sx), float(sy)

        size_info = self.current_size
        W = float(size_info["w"])
        D = float(size_info["d"])
        scale = float(size_info["scale"])
        pitch_deg, cy_off = self.get_effective_view_params(ar_camera_mode)
        cx = float(size_info["cx"])
        cy = float(size_info["cy"]) + cy_off

        x_3d = -float(u) * W
        z_3d = -float(v) * D

        yaw_rad = math.radians(self.camera_yaw)
        pitch_rad = math.radians(pitch_deg)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        sin_x = math.sin(pitch_rad)

        rx_norm = cos_y * x_3d + sin_y * z_3d
        rz_norm = -sin_y * x_3d + cos_y * z_3d
        ry_norm = -sin_x * rz_norm

        sx = cx + rx_norm * scale
        sy = cy - ry_norm * scale
        return float(sx), float(sy)

    def convert_scene_positions(
        self,
        scene_items,
        from_top_down,
        to_top_down,
        w=1280,
        h=720,
        from_ar=False,
        to_ar=False,
    ):
        """
        3B İzometrik Stüdyo, Canlı AR Kamera ve 2B Kat Planı arasında geçiş yapılırken
        tüm mobilyaların konumlarını zemin temas noktaları üzerinden kayıpsız dönüştürür.
        """
        if from_top_down == to_top_down and from_ar == to_ar:
            return
        pitch_from, _ = self.get_effective_view_params(from_ar)
        pitch_to, _ = self.get_effective_view_params(to_ar)
        for it in scene_items:
            off_from = it.get_ground_offset_y(top_down_mode=from_top_down, pitch_deg=pitch_from)
            off_to = it.get_ground_offset_y(top_down_mode=to_top_down, pitch_deg=pitch_to)
            gx_in = float(it.pos[0])
            gy_in = float(it.pos[1]) + off_from

            u, v = self.screen_to_room_uv(
                gx_in, gy_in, top_down_mode=from_top_down, w=w, h=h, ar_camera_mode=from_ar
            )
            lim = 0.49 if getattr(it, "is_wall_item", False) else 0.46
            u = max(-lim, min(lim, u))
            v = max(-lim, min(lim, v))
            gx_out, gy_out = self.room_uv_to_screen(
                u, v, top_down_mode=to_top_down, w=w, h=h, ar_camera_mode=to_ar
            )
            it.pos[0] = float(gx_out)
            it.pos[1] = float(gy_out - off_to)

    def get_2d_room_bounds(self, w=1280, h=720):
        """2B CAD oda çevresinin (rx1, ry1, rx2, ry2) ekran sınırlarını döner."""
        size_info = self.current_size
        scale_ratio = size_info["w"] / 5.6
        box_w = int(740 * scale_ratio)
        box_h = int(490 * (size_info["d"] / 5.4))
        rx1 = (w - box_w) // 2
        rx2 = rx1 + box_w
        ry1 = 148
        ry2 = min(h - 46, ry1 + box_h)
        return rx1, ry1, rx2, ry2

    def clamp_position(
        self,
        x,
        y,
        top_down_mode=False,
        w=1280,
        h=720,
        ground_offset_y=0.0,
        margin_u=0.05,
        margin_v=0.05,
        ar_camera_mode=False,
    ):
        """
        Mobilya konumunu eşyanın yönüne bağlı duvar paylarını gözeterek hem 2B CAD Kat Planı
        (dikdörtgen) hem de 3B Stüdyo / Canlı AR (perspektif zemin) sınırları içinde tutar.
        """
        if top_down_mode:
            rx1, ry1, rx2, ry2 = self.get_2d_room_bounds(w, h)
            pad_x = max(22, int(margin_u * (rx2 - rx1)))
            pad_y = max(22, int(margin_v * (ry2 - ry1)))
            return (
                float(max(rx1 + pad_x, min(rx2 - pad_x, x))),
                float(max(ry1 + pad_y, min(ry2 - pad_y, y)))
            )

        # Convert ground contact point to 3D normalized floor coordinates (u, v) and clamp within room walls
        gy = float(y) + float(ground_offset_y)
        u, v = self.screen_to_room_uv(
            x, gy, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode
        )
        max_u = max(0.32, 0.49 - float(margin_u))
        max_v = max(0.32, 0.49 - float(margin_v))
        u_clamped = max(-max_u, min(max_u, u))
        v_clamped = max(-max_v, min(max_v, v))
        sx, sy_ground = self.room_uv_to_screen(
            u_clamped, v_clamped, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode
        )
        sy = sy_ground - float(ground_offset_y)

        return (
            float(max(115.0, min(w - 115.0, sx))),
            float(max(160.0, min(h - 55.0, sy)))
        )
