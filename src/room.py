"""
Sanal Oda ve Mimari Mekan Modülü
Mobilya kamera matrisiyle birebir örtüşen 3B perspektif projeksiyonlu mimari kesit odayı (diorama),
duvar kalınlıklarını, 3B zemin kaidesini, gün ışığı yansımalı gömme pencereyi, süpürgelikleri,
2B CAD kat planını, çift yönlü 3B <-> 2B koordinat dönüşümünü ve Canlı AR kalibrasyonunu yönetir.
"""

import math
import cv2
import numpy as np
from src.text_renderer import put_text


class VirtualRoom:
    """Sanal mimari oda boyutlarını, 3B izometrik stüdyoyu, 2B CAD kat planını ve AR zeminini yönetir."""

    FLOOR_MATERIALS = [
        {
            "id": "oak",
            "name": "Açık Meşe Parke",
            "base_bgr": (155, 190, 215),
            "joint_bgr": (125, 160, 185),
            "type": "parquet"
        },
        {
            "id": "walnut",
            "name": "Koyu Ceviz Parke",
            "base_bgr": (42, 56, 80),
            "joint_bgr": (28, 40, 60),
            "type": "parquet"
        },
        {
            "id": "marble",
            "name": "İtalyan Mermeri",
            "base_bgr": (225, 230, 235),
            "joint_bgr": (185, 195, 205),
            "type": "tiles"
        },
        {
            "id": "concrete",
            "name": "Modern Mimari Beton",
            "base_bgr": (58, 62, 70),
            "joint_bgr": (42, 46, 52),
            "type": "slabs"
        },
        {
            "id": "cad_grid",
            "name": "Minimal CAD Izgara",
            "base_bgr": (25, 28, 35),
            "joint_bgr": (50, 56, 68),
            "type": "grid"
        },
    ]

    WALL_COLORS = [
        {
            "id": "ivory",
            "name": "Sıcak Fildişi",
            "left_bgr": (195, 205, 215),
            "right_bgr": (170, 180, 190),
            "top_bgr": (210, 220, 230)
        },
        {
            "id": "sage",
            "name": "Adaçayı Yeşili",
            "left_bgr": (145, 168, 148),
            "right_bgr": (122, 142, 125),
            "top_bgr": (160, 182, 162)
        },
        {
            "id": "warm_grey",
            "name": "İskandinav Gri",
            "left_bgr": (160, 165, 175),
            "right_bgr": (138, 142, 150),
            "top_bgr": (175, 180, 190)
        },
        {
            "id": "navy",
            "name": "Derin Gece Mavisi",
            "left_bgr": (72, 52, 42),
            "right_bgr": (54, 38, 30),
            "top_bgr": (85, 62, 52)
        },
    ]

    ROOM_SIZES = [
        {
            "id": "standart",
            "name": "Standart Salon (6.5m x 5.5m)",
            "w": 5.6, "d": 5.4, "h": 2.15,
            "scale": 140.0, "cx": 640, "cy": 510,
            "w_m": 6.5, "d_m": 5.5
        },
        {
            "id": "genis",
            "name": "Geniş Açık Plan (8.0m x 6.5m)",
            "w": 6.3, "d": 6.0, "h": 2.25,
            "scale": 130.0, "cx": 640, "cy": 515,
            "w_m": 8.0, "d_m": 6.5
        },
        {
            "id": "kompakt",
            "name": "Kompakt Oda (5.0m x 4.2m)",
            "w": 4.8, "d": 4.6, "h": 2.05,
            "scale": 150.0, "cx": 640, "cy": 505,
            "w_m": 5.0, "d_m": 4.2
        },
    ]

    CAMERA_ANGLES = (215.0, 305.0, 35.0, 125.0)

    def __init__(self, floor_idx=0, wall_idx=0, size_idx=0, view_angle_idx=0):
        self.floor_idx = floor_idx % len(self.FLOOR_MATERIALS)
        self.wall_idx = wall_idx % len(self.WALL_COLORS)
        self.size_idx = size_idx % len(self.ROOM_SIZES)
        self.view_angle_idx = view_angle_idx % len(self.CAMERA_ANGLES)
        self._cached_studio = None
        self._cached_blueprint = None

        # Canlı AR kamera zemin kalibrasyonu ve isteğe bağlı 4-noktalı homografi parametreleri
        self.ar_pitch = 16.0
        self.ar_cy_offset = 0.0
        self.ar_homography_pts = None
        self._ar_H = None
        self._ar_H_inv = None

    @property
    def camera_yaw(self):
        return self.CAMERA_ANGLES[self.view_angle_idx]

    def cycle_view_angle(self, step=1):
        self.view_angle_idx = (self.view_angle_idx + step) % len(self.CAMERA_ANGLES)
        self.invalidate_cache()
        return self.camera_yaw

    @property
    def current_floor(self):
        return self.FLOOR_MATERIALS[self.floor_idx]

    @property
    def current_wall(self):
        return self.WALL_COLORS[self.wall_idx]

    @property
    def current_size(self):
        return self.ROOM_SIZES[self.size_idx]

    def cycle_floor(self):
        self.floor_idx = (self.floor_idx + 1) % len(self.FLOOR_MATERIALS)
        self.invalidate_cache()
        return self.current_floor

    def cycle_wall(self):
        self.wall_idx = (self.wall_idx + 1) % len(self.WALL_COLORS)
        self.invalidate_cache()
        return self.current_wall

    def cycle_size(self):
        self.size_idx = (self.size_idx + 1) % len(self.ROOM_SIZES)
        self.invalidate_cache()
        return self.current_size

    def adjust_ar_calibration(self, d_pitch=0.0, d_cy=0.0):
        """Canlı AR zemin ızgarasının eğim (pitch) ve dikey ekran yüksekliği ofsetini ayarlar."""
        self.ar_pitch = max(8.0, min(38.0, self.ar_pitch + d_pitch))
        self.ar_cy_offset = max(-140.0, min(140.0, self.ar_cy_offset + d_cy))

    def set_ar_homography_quad(self, pts_4):
        """
        Canlı AR kamera görüntüsünde seçilen 4 zemin köşesinden cv2.getPerspectiveTransform
        ile çift yönlü (uv <-> ekran) 2B perspektif homografi matrisini hesaplar.
        """
        pts = np.asarray(pts_4, dtype=np.float32).reshape(4, 2)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).reshape(4)
        ordered = np.array([
            pts[int(np.argmin(s))],
            pts[int(np.argmin(diff))],
            pts[int(np.argmax(s))],
            pts[int(np.argmax(diff))],
        ], dtype=np.float32)
        src_uv = np.array([
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5],
        ], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src_uv, ordered)
        H_inv = cv2.getPerspectiveTransform(ordered, src_uv)
        self.ar_homography_pts = ordered
        self._ar_H = H
        self._ar_H_inv = H_inv

    def clear_ar_homography(self):
        """4-noktalı AR homografisini sıfırlayarak standart eğim/yükseklik projeksiyonuna döner."""
        self.ar_homography_pts = None
        self._ar_H = None
        self._ar_H_inv = None

    def invalidate_cache(self):
        self._cached_studio = None
        self._cached_blueprint = None

    def to_dict(self):
        return {
            "floor_id": self.current_floor["id"],
            "wall_id": self.current_wall["id"],
            "size_id": self.current_size["id"],
            "view_angle_idx": int(self.view_angle_idx),
            "ar_pitch": float(self.ar_pitch),
            "ar_cy_offset": float(self.ar_cy_offset),
            "ar_homography_pts": self.ar_homography_pts.tolist() if self.ar_homography_pts is not None else None,
        }

    def from_dict(self, data):
        if not data:
            return
        floor_id = data.get("floor_id")
        wall_id = data.get("wall_id")
        size_id = data.get("size_id")

        for i, f in enumerate(self.FLOOR_MATERIALS):
            if f["id"] == floor_id:
                self.floor_idx = i
                break
        for i, w in enumerate(self.WALL_COLORS):
            if w["id"] == wall_id:
                self.wall_idx = i
                break
        for i, s in enumerate(self.ROOM_SIZES):
            if s["id"] == size_id:
                self.size_idx = i
                break
        self.view_angle_idx = int(data.get("view_angle_idx", 0)) % len(self.CAMERA_ANGLES)
        if "ar_pitch" in data:
            self.ar_pitch = float(data["ar_pitch"])
        if "ar_cy_offset" in data:
            self.ar_cy_offset = float(data["ar_cy_offset"])
        if "ar_homography_pts" in data:
            pts = data["ar_homography_pts"]
            if pts is not None:
                self.set_ar_homography_quad(pts)
            else:
                self.clear_ar_homography()
        self.invalidate_cache()

    def get_studio_canvas(self, w=1280, h=720):
        if self._cached_studio is None:
            self._cached_studio = self.create_isometric_studio(w, h)
        return self._cached_studio

    def get_blueprint_canvas(self, w=1280, h=720):
        if self._cached_blueprint is None:
            self._cached_blueprint = self.create_cad_blueprint(w, h)
        return self._cached_blueprint

    def get_effective_view_params(self, ar_camera_mode=False):
        """3B Stüdyo veya Canlı AR modu için aktif (pitch_deg, cy_offset) çiftini döner."""
        if ar_camera_mode:
            return float(self.ar_pitch), float(self.ar_cy_offset)
        return 16.0, 0.0

    # -------------------------------------------------------------------------
    # ÇİFT YÖNLÜ 3B <-> 2B ODA KOORDİNAT SİSTEMİ (u, v in [-0.5, +0.5])
    # u = -0.5 (Sol açık kenar)       --> u = +0.5 (Sağ Kapı Duvarı, X = -W/2)
    # v = -0.5 (Arka Pencere Duvarı)  --> v = +0.5 (Ön açık kenar)
    # -------------------------------------------------------------------------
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

    def create_isometric_studio(self, w=1280, h=720):
        """
        4 ortogonal kamera açısını da (215°, 305°, 35°, 125°) destekleyen
        3B mimari kesit oda maketini (izometrik diorama) çizer.
        """
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # 1. Dark architectural studio ambient background gradient + soft radial vignette
        y_norm = (np.arange(h, dtype=np.float32) / float(h))[:, np.newaxis]
        x_norm = ((np.arange(w, dtype=np.float32) - w * 0.5) / (w * 0.5))[np.newaxis, :]
        vig = np.clip(1.0 - 0.24 * (x_norm ** 2 + (y_norm - 0.55) ** 2), 0.72, 1.05)
        canvas[:, :, 0] = np.clip((21.0 + y_norm * 9.0) * vig, 0, 255).astype(np.uint8)
        canvas[:, :, 1] = np.clip((23.0 + y_norm * 10.0) * vig, 0, 255).astype(np.uint8)
        canvas[:, :, 2] = np.clip((28.0 + y_norm * 11.0) * vig, 0, 255).astype(np.uint8)

        # 2. Camera projection setup
        yaw = float(self.camera_yaw)
        pitch = 16.0
        ry, rx = math.radians(yaw), math.radians(pitch)
        cos_y, sin_y = math.cos(ry), math.sin(ry)
        cos_x, sin_x = math.cos(rx), math.sin(rx)
        Ry = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]], dtype=np.float32)
        R = Rx @ Ry

        size_info = self.current_size
        W = size_info["w"]
        D = size_info["d"]
        H = size_info["h"]
        scale = size_info["scale"]
        cx = size_info["cx"]
        cy = size_info["cy"]

        T = 0.22  # Wall thickness
        B = 0.36  # 3D Floor pedestal slab thickness

        def prj(pts_3d):
            pts = np.asarray(pts_3d, dtype=np.float32)
            rot = pts @ R.T
            sx = rot[:, 0] * scale + cx
            sy = -rot[:, 1] * scale + cy
            return np.column_stack([sx, sy]).astype(np.int32)

        # Determine which X-wall and which Z-wall are in the background vs foreground cutaway
        bx = -1.0 if sin_y < 0.0 else 1.0   # Back X-wall sign (-W/2 or +W/2)
        bz = 1.0 if cos_y < 0.0 else -1.0   # Back Z-wall sign (+D/2 or -D/2)
        fx = -bx
        fz = -bz

        # 3. Compute 3D Room Box Geometry
        pts_floor = prj([
            [bx * W/2, 0, bz * D/2],
            [fx * W/2, 0, bz * D/2],
            [fx * W/2, 0, fz * D/2],
            [bx * W/2, 0, fz * D/2],
        ])

        pts_z_wall = prj([
            [fx * W/2, 0, bz * D/2],
            [bx * W/2, 0, bz * D/2],
            [bx * W/2, H, bz * D/2],
            [fx * W/2, H, bz * D/2],
        ])

        pts_x_wall = prj([
            [bx * W/2, 0, bz * D/2],
            [bx * W/2, 0, fz * D/2],
            [bx * W/2, H, fz * D/2],
            [bx * W/2, H, bz * D/2],
        ])

        pts_top_z = prj([
            [fx * W/2,             H, bz * D/2],
            [bx * W/2,             H, bz * D/2],
            [bx * (W/2 + T),       H, bz * (D/2 + T)],
            [fx * W/2,             H, bz * (D/2 + T)],
        ])

        pts_top_x = prj([
            [bx * W/2,             H, bz * D/2],
            [bx * W/2,             H, fz * D/2],
            [bx * (W/2 + T),       H, fz * D/2],
            [bx * (W/2 + T),       H, bz * (D/2 + T)],
        ])

        pts_slab_x = prj([
            [fx * W/2,  0, bz * D/2],
            [fx * W/2,  0, fz * D/2],
            [fx * W/2, -B, fz * D/2],
            [fx * W/2, -B, bz * D/2],
        ])

        pts_slab_z = prj([
            [fx * W/2,  0, fz * D/2],
            [bx * W/2,  0, fz * D/2],
            [bx * W/2, -B, fz * D/2],
            [fx * W/2, -B, fz * D/2],
        ])

        wall_info = self.current_wall
        floor_info = self.current_floor

        # Assign brighter/darker wall tint based on which back wall is screen-left vs screen-right
        z_wall_mid_sx = int(np.mean(pts_z_wall[:, 0]))
        x_wall_mid_sx = int(np.mean(pts_x_wall[:, 0]))
        if z_wall_mid_sx <= x_wall_mid_sx:
            z_wall_col, x_wall_col = wall_info["left_bgr"], wall_info["right_bgr"]
        else:
            z_wall_col, x_wall_col = wall_info["right_bgr"], wall_info["left_bgr"]

        # 4. Render 3D Floor Pedestal Slab
        cv2.fillPoly(canvas, [pts_slab_x], (36, 40, 50), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_slab_z], (28, 31, 40), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts_slab_x], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts_slab_z], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)

        # 5. Render Back Walls Inner Faces
        cv2.fillPoly(canvas, [pts_z_wall], z_wall_col, lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_x_wall], x_wall_col, lineType=cv2.LINE_AA)

        # 6. Render Wall Top Thickness Faces
        cv2.fillPoly(canvas, [pts_top_z], wall_info["top_bgr"], lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_top_x], wall_info["right_bgr"], lineType=cv2.LINE_AA)

        # 7. Render 3D Floor Surface
        cv2.fillPoly(canvas, [pts_floor], floor_info["base_bgr"], lineType=cv2.LINE_AA)

        # 8. Render True 3D Perspective Floor Texture Lines
        joint_col = floor_info["joint_bgr"]
        f_type = floor_info.get("type", "parquet")

        if f_type == "parquet":
            z_steps = 18
            for zi in np.linspace(-D/2, D/2, z_steps):
                p1 = prj([[-W/2, 0, zi]])[0]
                p2 = prj([[ W/2, 0, zi]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

            x_steps = 8
            for xi in np.linspace(-W/2, W/2, x_steps):
                p1 = prj([[xi, 0, -D/2]])[0]
                p2 = prj([[xi, 0,  D/2]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

        elif f_type == "tiles":
            tile_steps = 9
            for zi in np.linspace(-D/2, D/2, tile_steps):
                p1 = prj([[-W/2, 0, zi]])[0]
                p2 = prj([[ W/2, 0, zi]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)
            for xi in np.linspace(-W/2, W/2, tile_steps):
                p1 = prj([[xi, 0, -D/2]])[0]
                p2 = prj([[xi, 0,  D/2]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

        elif f_type in ("slabs", "grid"):
            grid_steps = 11
            for zi in np.linspace(-D/2, D/2, grid_steps):
                p1 = prj([[-W/2, 0, zi]])[0]
                p2 = prj([[ W/2, 0, zi]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)
            for xi in np.linspace(-W/2, W/2, grid_steps):
                p1 = prj([[xi, 0, -D/2]])[0]
                p2 = prj([[xi, 0,  D/2]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

        # 9. 3D Baseboards (Süpürgelik) along Back Wall Bottoms
        sb_h = 0.10
        sb_z = prj([
            [fx * W/2, 0,    bz * D/2],
            [bx * W/2, 0,    bz * D/2],
            [bx * W/2, sb_h, bz * D/2],
            [fx * W/2, sb_h, bz * D/2],
        ])
        sb_x = prj([
            [bx * W/2, 0,    bz * D/2],
            [bx * W/2, 0,    fz * D/2],
            [bx * W/2, sb_h, fz * D/2],
            [bx * W/2, sb_h, bz * D/2],
        ])
        cv2.fillPoly(canvas, [sb_z], (45, 48, 58), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [sb_x], (38, 41, 50), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [sb_z], True, (65, 70, 82), 1, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [sb_x], True, (65, 70, 82), 1, lineType=cv2.LINE_AA)

        # 10. Recessed 3D Panoramic Window on +Z Wall (rendered whenever +Z is a back wall)
        if bz > 0:
            wx1, wx2 = W * 0.24, -W * 0.18
            wy1, wy2 = 0.62, H - 0.28
            w_depth = 0.10
            pts_win_outer = prj([
                [wx1, wy1, D/2],
                [wx2, wy1, D/2],
                [wx2, wy2, D/2],
                [wx1, wy2, D/2],
            ])
            pts_win_glass = prj([
                [wx1, wy1, D/2 + w_depth],
                [wx2, wy1, D/2 + w_depth],
                [wx2, wy2, D/2 + w_depth],
                [wx1, wy2, D/2 + w_depth],
            ])
            pts_win_sill = prj([
                [wx1, wy1, D/2],
                [wx2, wy1, D/2],
                [wx2, wy1, D/2 + w_depth],
                [wx1, wy1, D/2 + w_depth],
            ])
            jamb_x = wx2 if bx < 0 else wx1
            pts_win_jamb = prj([
                [jamb_x, wy1, D/2],
                [jamb_x, wy2, D/2],
                [jamb_x, wy2, D/2 + w_depth],
                [jamb_x, wy1, D/2 + w_depth],
            ])
            cv2.fillPoly(canvas, [pts_win_outer], (52, 58, 68), lineType=cv2.LINE_AA)
            cv2.fillPoly(canvas, [pts_win_sill], (125, 132, 145), lineType=cv2.LINE_AA)
            cv2.fillPoly(canvas, [pts_win_jamb], (95, 102, 115), lineType=cv2.LINE_AA)
            cv2.fillPoly(canvas, [pts_win_glass], (218, 202, 168), lineType=cv2.LINE_AA)

            pts_glare = prj([
                [wx1 - 0.12, wy1 + 0.08, D/2 + w_depth],
                [wx1 - 0.48, wy1 + 0.08, D/2 + w_depth],
                [wx1 - 0.22, wy2 - 0.08, D/2 + w_depth],
                [wx1 - 0.02, wy2 - 0.08, D/2 + w_depth],
            ])
            glare_overlay = canvas.copy()
            cv2.fillPoly(glare_overlay, [pts_glare], (248, 242, 225), lineType=cv2.LINE_AA)
            cv2.addWeighted(glare_overlay, 0.35, canvas, 0.65, 0, canvas)

            w_mid_x = (wx1 + wx2) * 0.5
            m_bot = prj([[w_mid_x, wy1, D/2 + w_depth]])[0]
            m_top = prj([[w_mid_x, wy2, D/2 + w_depth]])[0]
            cv2.line(canvas, tuple(m_bot), tuple(m_top), (52, 58, 68), 2, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [pts_win_outer], True, (42, 48, 58), 2, lineType=cv2.LINE_AA)

        # 11. Warm Daylight Spill on Floor + Soft Wall-Floor Corner Ambient Occlusion
        ao_band_z = prj([
            [fx * W/2, 0, bz * D/2],
            [bx * W/2, 0, bz * D/2],
            [bx * W/2, 0, bz * (D/2 - 0.34)],
            [fx * W/2, 0, bz * (D/2 - 0.34)],
        ])
        ao_band_x = prj([
            [bx * W/2, 0, bz * D/2],
            [bx * W/2, 0, fz * D/2],
            [bx * (W/2 - 0.34), 0, fz * D/2],
            [bx * (W/2 - 0.34), 0, bz * D/2],
        ])
        ao_overlay = canvas.copy()
        cv2.fillPoly(ao_overlay, [ao_band_z], (16, 18, 24), lineType=cv2.LINE_AA)
        cv2.fillPoly(ao_overlay, [ao_band_x], (16, 18, 24), lineType=cv2.LINE_AA)
        cv2.addWeighted(ao_overlay, 0.16, canvas, 0.84, 0, canvas)

        wx1_s, wx2_s = W * 0.24, -W * 0.18
        sun_pts = prj([
            [wx1_s - 0.05, 0, D/2 - 0.18],
            [wx2_s + 0.05, 0, D/2 - 0.18],
            [wx2_s - 0.35, 0, D/2 - 1.75],
            [wx1_s - 0.45, 0, D/2 - 1.75],
        ])
        sun_overlay = canvas.copy()
        cv2.fillPoly(sun_overlay, [sun_pts], (215, 235, 250), lineType=cv2.LINE_AA)
        cv2.addWeighted(sun_overlay, 0.16, canvas, 0.84, 0, canvas)

        # 12. Modern Architectural Doorway on -X Wall (rendered whenever -X is a back wall)
        if bx < 0:
            dz1, dz2 = -D/2 + 1.35, -D/2 + 0.38
            dh = min(1.78, H - 0.24)
            pts_door_frame = prj([
                [-W/2, 0,  dz1],
                [-W/2, 0,  dz2],
                [-W/2, dh, dz2],
                [-W/2, dh, dz1],
            ])
            pts_door_leaf = prj([
                [-W/2, 0,         dz1 - 0.05],
                [-W/2, 0,         dz2 + 0.05],
                [-W/2, dh - 0.05, dz2 + 0.05],
                [-W/2, dh - 0.05, dz1 - 0.05],
            ])
            cv2.fillPoly(canvas, [pts_door_frame], (48, 52, 62), lineType=cv2.LINE_AA)
            cv2.fillPoly(canvas, [pts_door_leaf], (78, 92, 114), lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [pts_door_frame], True, (35, 38, 46), 2, lineType=cv2.LINE_AA)
            p_handle = prj([[-W/2, dh * 0.48, dz2 + 0.16]])[0]
            cv2.circle(canvas, tuple(p_handle), 3, (190, 215, 235), -1, lineType=cv2.LINE_AA)

        # 13. Corner Seam & Ambient Occlusion Shading
        p_corner_bot = pts_floor[0]
        p_corner_top = pts_z_wall[2]
        cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (30, 34, 44), 3, lineType=cv2.LINE_AA)
        cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (15, 18, 25), 1, lineType=cv2.LINE_AA)

        for p in [pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x]:
            cv2.polylines(canvas, [p], True, (42, 46, 56), 1, lineType=cv2.LINE_AA)

        # Floor center anchor crosshair
        p_anchor = prj([[0, 0, 0]])[0]
        cv2.drawMarker(canvas, tuple(p_anchor), (0, 220, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

        # Architectural stamp watermark
        corner_idx = self.view_angle_idx + 1
        stamp = f"3B SANAL ODA (Açı {corner_idx}/4): {size_info['name']}  |  {floor_info['name']}  |  {wall_info['name']}"
        put_text(canvas, stamp, (24, h - 18), 0.40, (140, 150, 168), 1)

        return canvas

    def create_cad_blueprint(self, w=1280, h=720):
        """
        3B oda boyutlarıyla örtüşen dış duvarlar, 90 cm kapı açılma yayı ve pencere
        işaretlerini içeren 2B kuşbakışı mimari CAD kat planını çizer.
        """
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (36, 26, 18)  # Architectural blueprint slate

        # Minor (25px) & Major (100px) grid
        minor_col = (46, 35, 25)
        for x in range(0, w, 25):
            cv2.line(canvas, (x, 0), (x, h), minor_col, 1)
        for y in range(0, h, 25):
            cv2.line(canvas, (0, y), (w, y), minor_col, 1)

        major_col = (68, 52, 36)
        for x in range(0, w, 100):
            cv2.line(canvas, (x, 0), (x, h), major_col, 1)
        for y in range(0, h, 100):
            cv2.line(canvas, (0, y), (w, y), major_col, 1)

        rx1, ry1, rx2, ry2 = self.get_2d_room_bounds(w, h)
        size_info = self.current_size

        # Outer walls
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (160, 135, 95), 3, cv2.LINE_AA)
        cv2.rectangle(canvas, (rx1 - 6, ry1 - 6), (rx2 + 6, ry2 + 6), (95, 78, 54), 1, cv2.LINE_AA)

        # Door opening on right wall with calibrated 90cm swing arc
        door_zone = self.get_door_uv_zone()
        box_h = ry2 - ry1
        door_y1 = int((ry1 + ry2) * 0.5 + door_zone["v_min"] * box_h)
        door_y2 = int((ry1 + ry2) * 0.5 + door_zone["v_max"] * box_h)
        door_h = max(36, door_y2 - door_y1)
        cv2.line(canvas, (rx2, door_y1), (rx2, door_y1 + door_h), (36, 26, 18), 6)
        cv2.line(canvas, (rx2, door_y1), (rx2 - door_h, door_y1), (190, 160, 110), 2, cv2.LINE_AA)
        cv2.ellipse(canvas, (rx2, door_y1), (door_h, door_h), 0, 180, 270, (140, 115, 80), 1, cv2.LINE_AA)
        put_text(canvas, "KAPI (90cm)", (rx2 + 15, door_y1 + door_h // 2), 0.36, (170, 150, 110), 1)

        # Architectural window marker on top wall matching 3D window span
        win_zone = self.get_window_uv_zone()
        box_w = rx2 - rx1
        wx1 = int((rx1 + rx2) * 0.5 + win_zone["u_min"] * box_w)
        wx2 = int((rx1 + rx2) * 0.5 + win_zone["u_max"] * box_w)
        cv2.line(canvas, (wx1, ry1), (wx2, ry1), (36, 26, 18), 6)
        cv2.rectangle(canvas, (wx1, ry1 - 4), (wx2, ry1 + 4), (210, 225, 240), 1, cv2.LINE_AA)
        cv2.line(canvas, (wx1, ry1), (wx2, ry1), (120, 210, 245), 2, cv2.LINE_AA)
        win_cm = int(round((win_zone["u_max"] - win_zone["u_min"]) * float(size_info["w_m"]) * 100.0))
        put_text(canvas, f"PENCERE ({win_cm}cm)", (wx1 + 12, ry1 + 18), 0.34, (140, 200, 230), 1)

        # Dimension labels
        dim_w_lbl = f"{size_info['w_m']}m"
        dim_d_lbl = f"{size_info['d_m']}m"
        put_text(canvas, f"ODA GENİŞLİĞİ: {dim_w_lbl}", ((rx1 + rx2) // 2 - 65, ry1 - 14), 0.42, (190, 170, 125), 1)
        put_text(canvas, dim_d_lbl, (rx2 + 16, (ry1 + ry2) // 2), 0.42, (190, 170, 125), 1)

        # Center axes
        cx_bp, cy_bp = (rx1 + rx2) // 2, (ry1 + ry2) // 2
        cv2.line(canvas, (cx_bp, ry1), (cx_bp, ry2), (62, 50, 35), 1, cv2.LINE_AA)
        cv2.line(canvas, (rx1, cy_bp), (rx2, cy_bp), (62, 50, 35), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (cx_bp, cy_bp), (0, 210, 240), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

        # Room info badge
        area = round(size_info['w_m'] * size_info['d_m'], 1)
        stamp = f"2B KAT PLANI: {size_info['name']}  |  Alan: {area} m²"
        put_text(canvas, stamp, (24, h - 18), 0.42, (175, 155, 115), 1)

        return canvas

    def decorate_ar_camera_frame(self, raw_frame, show_stamp=True):
        """
        Canlı web kamerası görüntüsü üzerine perspektif uyumlu 3B AR zemin ızgarasını ve
        oda sınırlarını bindirir; `[` ve `]` tuşlarıyla eğim/yükseklik kalibrasyonunu destekler.
        """
        canvas = raw_frame.copy()
        h, w = canvas.shape[:2]
        overlay = canvas.copy()

        yaw = float(self.camera_yaw)
        pitch = self.ar_pitch
        ry, rx = math.radians(yaw), math.radians(pitch)
        cos_y, sin_y = math.cos(ry), math.sin(ry)
        cos_x, sin_x = math.cos(rx), math.sin(rx)
        Ry = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]], dtype=np.float32)
        R = Rx @ Ry

        size_info = self.current_size
        W, D = size_info["w"], size_info["d"]
        scale = size_info["scale"]
        cx = size_info["cx"]
        cy = size_info["cy"] + self.ar_cy_offset

        def prj(pts_3d):
            pts = np.asarray(pts_3d, dtype=np.float32)
            rot = pts @ R.T
            sx = rot[:, 0] * scale + cx
            sy = -rot[:, 1] * scale + cy
            return np.column_stack([sx, sy]).astype(np.int32)

        if self._ar_H is not None:
            def prj_uv(u_val, v_val):
                sx, sy = self.room_uv_to_screen(u_val, v_val, top_down_mode=False, w=w, h=h, ar_camera_mode=True)
                return np.array([int(round(sx)), int(round(sy))], dtype=np.int32)

            pts_floor = np.array([
                prj_uv(-0.5, -0.5),
                prj_uv(0.5, -0.5),
                prj_uv(0.5, 0.5),
                prj_uv(-0.5, 0.5),
            ], dtype=np.int32)
            cv2.fillPoly(overlay, [pts_floor], (30, 50, 60), lineType=cv2.LINE_AA)
            cv2.polylines(overlay, [pts_floor], True, (0, 255, 190), 2, lineType=cv2.LINE_AA)
            grid_steps = 9
            for t_val in np.linspace(-0.5, 0.5, grid_steps):
                cv2.line(overlay, tuple(prj_uv(-0.5, t_val)), tuple(prj_uv(0.5, t_val)), (0, 220, 200), 1, lineType=cv2.LINE_AA)
                cv2.line(overlay, tuple(prj_uv(t_val, -0.5)), tuple(prj_uv(t_val, 0.5)), (0, 220, 200), 1, lineType=cv2.LINE_AA)
            p_anchor = prj_uv(0.0, 0.0)
        else:
            pts_floor = prj([
                [-W/2, 0,  D/2],
                [ W/2, 0,  D/2],
                [ W/2, 0, -D/2],
                [-W/2, 0, -D/2],
            ])
            cv2.fillPoly(overlay, [pts_floor], (30, 50, 60), lineType=cv2.LINE_AA)
            cv2.polylines(overlay, [pts_floor], True, (0, 235, 255), 2, lineType=cv2.LINE_AA)

            grid_steps = 9
            for zi in np.linspace(-D/2, D/2, grid_steps):
                p1 = prj([[-W/2, 0, zi]])[0]
                p2 = prj([[ W/2, 0, zi]])[0]
                cv2.line(overlay, tuple(p1), tuple(p2), (0, 210, 240), 1, lineType=cv2.LINE_AA)
            for xi in np.linspace(-W/2, W/2, grid_steps):
                p1 = prj([[xi, 0, -D/2]])[0]
                p2 = prj([[xi, 0,  D/2]])[0]
                cv2.line(overlay, tuple(p1), tuple(p2), (0, 210, 240), 1, lineType=cv2.LINE_AA)

            p_anchor = prj([[0, 0, 0]])[0]

        cv2.drawMarker(overlay, tuple(p_anchor), (0, 255, 180), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)

        if show_stamp:
            if self._ar_H is not None:
                stamp = f"CANLI AR KAMERA (4-NOKTA HOMOGRAFİ AKTİF): {size_info['name']}"
            else:
                stamp = f"CANLI AR KAMERA MODU: {size_info['name']}  |  Eğim: {int(self.ar_pitch)}° | Yükseklik: {int(self.ar_cy_offset)}px"
            put_text(canvas, stamp, (24, h - 18), 0.40, (0, 240, 255), 1)
        return canvas

    def get_px_per_meter(self):
        """Aktif oda boyutu için fiziksel metre başına kalibre edilmiş 3B piksel sayısını döner."""
        sz = self.current_size
        px_per_m_u = (float(sz["w"]) * float(sz["scale"])) / max(0.5, float(sz["w_m"]))
        px_per_m_v = (float(sz["d"]) * float(sz["scale"])) / max(0.5, float(sz["d_m"]))
        return 0.5 * (px_per_m_u + px_per_m_v)

    def get_cm_per_3d_px(self):
        """Aktif oda boyutu için 3B stüdyo pikseli başına fiziksel santimetre değerini döner."""
        return 100.0 / max(1.0, self.get_px_per_meter())

    def get_door_uv_zone(self):
        """-X duvarındaki kapının 90 cm açılma alanı için normalize (u, v) bölgesini döner."""
        sz = self.current_size
        w_m = max(1.0, float(sz["w_m"]))
        d = max(1.0, float(sz["d"]))
        swing_u = min(0.28, 0.95 / w_m)
        v_min = max(-0.48, 0.5 - (1.35 / d))
        v_max = min(0.48, 0.5 - (0.38 / d))
        return {
            "u_min": 0.5 - swing_u,
            "u_max": 0.5,
            "v_min": v_min,
            "v_max": v_max,
            "height_m": 2.0,
        }

    def get_window_uv_zone(self):
        """+Z panoramik penceresinin gün ışığı açıklığı için normalize (u, v) bölgesini döner."""
        sz = self.current_size
        d_m = max(1.0, float(sz["d_m"]))
        h_val = max(1.0, float(sz["h"]))
        clear_v = min(0.22, 0.55 / d_m)
        return {
            "u_min": -0.24,
            "u_max": 0.18,
            "v_min": -0.5,
            "v_max": -0.5 + clear_v,
            "sill_ratio": 0.62 / h_val,
            "top_ratio": max(0.65 / h_val, (h_val - 0.28) / h_val),
        }

    def check_item_architectural_obstruction(self, item, top_down_mode=False, ar_camera_mode=False):
        """
        Bir mobilyanın kapı açılma yayını veya panoramik pencere açıklığını kapatıp
        kapatmadığını denetler; ihlal varsa Türkçe uyarı metni, yoksa None döner.
        """
        if item is None or item.is_floor_item or item.is_ceiling_item or ar_camera_mode:
            return None
        if item.is_tabletop_item and not item.is_wall_item:
            return None

        pitch_deg = 16.0
        off_y = item.get_ground_offset_y(top_down_mode=top_down_mode, pitch_deg=pitch_deg)
        u, v = self.screen_to_room_uv(
            item.pos[0], item.pos[1] + off_y,
            top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode
        )

        dx, dy, dz = getattr(item.model, "dimensions", (0.6, 0.6, 0.3))
        rel_rad = math.radians(float(item.rotation_y) - 215.0)
        cos_r, sin_r = abs(math.cos(rel_rad)), abs(math.sin(rel_rad))
        sz = self.current_size
        room_w_px = max(1.0, float(sz["w"]) * float(sz["scale"]))
        room_d_px = max(1.0, float(sz["d"]) * float(sz["scale"]))
        half_u = 0.44 * float(item.scale) * (float(dx) * cos_r + float(dz) * sin_r) / room_w_px
        half_v = 0.44 * float(item.scale) * (float(dx) * sin_r + float(dz) * cos_r) / room_d_px

        cos_p = math.cos(math.radians(pitch_deg))
        wall_h_px = max(1.0, float(sz["h"]) * float(sz["scale"]) * cos_p)
        item_bot_ratio = float(item.elevation_px) / wall_h_px
        item_top_ratio = (float(item.elevation_px) + float(dy) * float(item.scale) * cos_p) / wall_h_px

        # 1. Door swing clearance check
        door = self.get_door_uv_zone()
        overlaps_door_uv = (
            (u + half_u > door["u_min"]) and (u - half_u < door["u_max"])
            and (v + half_v > door["v_min"]) and (v - half_v < door["v_max"])
        )
        if overlaps_door_uv and item_bot_ratio < 0.82:
            return "KAPI ÖNÜ ENGELLİ!"

        # 2. Window daylight/opening check (only tall floor items or wall items overlapping window height)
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
            "u_neg_cm": max(0, int(round((u + 0.5 - margin_u) * w_cm))),   # +X wall
            "u_pos_cm": max(0, int(round((0.5 - u - margin_u) * w_cm))),   # -X door wall
            "v_neg_cm": max(0, int(round((v + 0.5 - margin_v) * d_cm))),   # +Z window wall
            "v_pos_cm": max(0, int(round((0.5 - v - margin_v) * d_cm))),   # -Z wall
        }

    def get_back_wall_signs(self):
        """3B stüdyo modunda görünür olan iki arka duvarın (bx, bz) işaretlerini döner."""
        ry = math.radians(self.camera_yaw)
        bx = -1.0 if math.sin(ry) < 0.0 else 1.0
        bz = 1.0 if math.cos(ry) < 0.0 else -1.0
        return bx, bz

    def is_wall_item_on_cutaway(self, item, top_down_mode=False, ar_camera_mode=False, w=1280, h=720):
        """
        Duvara asılı bir eşyanın, aktif kamera açısında kesilmiş (görünmez) ön duvarlardan
        birinin üzerinde kalıp kalmadığını döner.
        """
        if item is None or not getattr(item, "is_wall_item", False) or top_down_mode or ar_camera_mode:
            return False
        off_y = item.get_ground_offset_y(top_down_mode=False, pitch_deg=16.0)
        u, v = self.screen_to_room_uv(item.pos[0], item.pos[1] + off_y, top_down_mode=False, w=w, h=h)
        bx, bz = self.get_back_wall_signs()
        return (bx * u > 0.36) or (bz * v > 0.36)

    def screen_to_wall_mount(
        self,
        sx,
        sy,
        ground_offset_y=0.0,
        item_scale=100.0,
        item_dims=(0.6, 0.6, 0.3),
        w=1280,
        h=720,
        ar_camera_mode=False,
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
        pitch_deg, cy_off = self.get_effective_view_params(ar_camera_mode)
        cx = float(size_info["cx"])

        yaw_rad = math.radians(self.camera_yaw)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        cos_x = max(1e-4, math.cos(math.radians(pitch_deg)))

        bx, bz = self.get_back_wall_signs()
        dx, dy, dz = [float(v) for v in item_dims]
        rx_norm = (float(sx) - cx) / max(1.0, scale)

        # Max allowed vertical elevation so top of item stays within wall height H
        max_elev = max(24.0, (H * scale - 0.85 * dy * float(item_scale)) * cos_x)
        min_elev = 4.0

        # Candidate 1: Back X-wall (x_3d = bx * W/2)
        inset_u = min(0.08, max(0.012, (0.44 * dz * float(item_scale)) / max(1.0, W * scale)))
        u_xwall = -bx * (0.495 - inset_u)
        x3d_xw = -u_xwall * W
        z3d_xw = (rx_norm - cos_y * x3d_xw) / (sin_y if abs(sin_y) > 1e-4 else 1e-4)
        along_margin_v = min(0.18, max(0.03, (0.48 * dx * float(item_scale)) / max(1.0, D * scale)))
        v_xwall = max(-0.48 + along_margin_v, min(0.48 - along_margin_v, -z3d_xw / D))
        gx_xw, gy_xw = self.room_uv_to_screen(
            u_xwall, v_xwall, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode
        )
        pos_y_xw = gy_xw - float(ground_offset_y)
        elev_xw = max(min_elev, min(max_elev, pos_y_xw - float(sy)))
        vis_y_xw = pos_y_xw - elev_xw
        dist2_xw = (gx_xw - float(sx)) ** 2 + (vis_y_xw - float(sy)) ** 2

        # Candidate 2: Back Z-wall (z_3d = bz * D/2)
        inset_v = min(0.08, max(0.012, (0.44 * dz * float(item_scale)) / max(1.0, D * scale)))
        v_zwall = -bz * (0.495 - inset_v)
        z3d_zw = -v_zwall * D
        x3d_zw = (rx_norm - sin_y * z3d_zw) / (cos_y if abs(cos_y) > 1e-4 else 1e-4)
        along_margin_u = min(0.18, max(0.03, (0.48 * dx * float(item_scale)) / max(1.0, W * scale)))
        u_zwall = max(-0.48 + along_margin_u, min(0.48 - along_margin_u, -x3d_zw / W))
        gx_zw, gy_zw = self.room_uv_to_screen(
            u_zwall, v_zwall, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode
        )
        pos_y_zw = gy_zw - float(ground_offset_y)
        elev_zw = max(min_elev, min(max_elev, pos_y_zw - float(sy)))
        vis_y_zw = pos_y_zw - elev_zw
        dist2_zw = (gx_zw - float(sx)) ** 2 + (vis_y_zw - float(sy)) ** 2

        if dist2_xw <= dist2_zw:
            rot_y = 125.0 if bx < 0.0 else 305.0
            wall_lbl = "KAPI DUVARI" if bx < 0.0 else "YAN DUVAR"
            p1_g = self.room_uv_to_screen(u_xwall, -0.45, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode)
            p2_g = self.room_uv_to_screen(u_xwall, 0.45, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode)
            g1 = (p1_g[0], p1_g[1] - float(ground_offset_y) - elev_xw)
            g2 = (p2_g[0], p2_g[1] - float(ground_offset_y) - elev_xw)
            height_cm = int(round((elev_xw / max(1.0, H * scale * cos_x)) * 270.0))
            return float(gx_xw), float(pos_y_xw), float(elev_xw), rot_y, wall_lbl, g1, g2, height_cm

        rot_y = 215.0 if bz > 0.0 else 35.0
        wall_lbl = "PENCERE DUVARI" if bz > 0.0 else "ÖN DUVAR"
        p1_g = self.room_uv_to_screen(-0.45, v_zwall, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode)
        p2_g = self.room_uv_to_screen(0.45, v_zwall, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode)
        g1 = (p1_g[0], p1_g[1] - float(ground_offset_y) - elev_zw)
        g2 = (p2_g[0], p2_g[1] - float(ground_offset_y) - elev_zw)
        height_cm = int(round((elev_zw / max(1.0, H * scale * cos_x)) * 270.0))
        return float(gx_zw), float(pos_y_zw), float(elev_zw), rot_y, wall_lbl, g1, g2, height_cm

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
