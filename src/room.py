"""
Virtual Room Module
Renders an authentic, photorealistic 3D Architectural Cutaway Room Box (Diorama)
with true 3D perspective projection matching the furniture camera matrix.
Includes 3D walls with visible wall thickness, 3D floor pedestal/slab, recessed 3D window
with sunlight spill, 3D baseboards (süpürgelik), corner ambient occlusion, and 2D CAD blueprints.
"""

import math
import cv2
import numpy as np


class VirtualRoom:
    """Manages virtual architectural room dimensions, 3D room diorama rendering, and CAD floor plans."""

    FLOOR_MATERIALS = [
        {
            "id": "oak",
            "name": "Acik Mese Parke",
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
            "name": "Italyan Mermeri",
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
            "name": "Sicak Fildisi",
            "left_bgr": (195, 205, 215),
            "right_bgr": (170, 180, 190),
            "top_bgr": (210, 220, 230)
        },
        {
            "id": "sage",
            "name": "Adacayi Yesili",
            "left_bgr": (145, 168, 148),
            "right_bgr": (122, 142, 125),
            "top_bgr": (160, 182, 162)
        },
        {
            "id": "warm_grey",
            "name": "Iskandinav Gri",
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
            "name": "Genis Acik Plan (8.0m x 6.5m)",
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

    def __init__(self, floor_idx=0, wall_idx=0, size_idx=0):
        self.floor_idx = floor_idx % len(self.FLOOR_MATERIALS)
        self.wall_idx = wall_idx % len(self.WALL_COLORS)
        self.size_idx = size_idx % len(self.ROOM_SIZES)
        self._cached_studio = None
        self._cached_blueprint = None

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

    def invalidate_cache(self):
        self._cached_studio = None
        self._cached_blueprint = None

    def to_dict(self):
        return {
            "floor_id": self.current_floor["id"],
            "wall_id": self.current_wall["id"],
            "size_id": self.current_size["id"]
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
        self.invalidate_cache()

    def get_studio_canvas(self, w=1280, h=720):
        if self._cached_studio is None:
            self._cached_studio = self.create_isometric_studio(w, h)
        return self._cached_studio

    def get_blueprint_canvas(self, w=1280, h=720):
        if self._cached_blueprint is None:
            self._cached_blueprint = self.create_cad_blueprint(w, h)
        return self._cached_blueprint

    def create_isometric_studio(self, w=1280, h=720):
        """
        Renders an authentic, architectural 3D cutaway room box (isometric diorama).
        Camera projection matrix matches furniture orientation (yaw=215 deg, pitch=16 deg).
        """
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # 1. Dark architectural studio ambient background gradient
        for y in range(h):
            t = y / float(h)
            b = int(22 + t * 9)
            g = int(24 + t * 10)
            r = int(29 + t * 11)
            canvas[y, :] = (b, g, r)

        # 2. Camera projection setup
        yaw = 215.0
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

        # 3. Compute 3D Room Box Geometry
        # Floor surface corners (Y=0)
        pts_floor = prj([
            [-W/2, 0,  D/2],   # back corner
            [ W/2, 0,  D/2],   # left corner
            [ W/2, 0, -D/2],   # front corner
            [-W/2, 0, -D/2],   # right corner
        ])

        # Left Wall inner face (X = W/2)
        pts_left_wall = prj([
            [ W/2, 0,  D/2],
            [-W/2, 0,  D/2],
            [-W/2, H,  D/2],
            [ W/2, H,  D/2],
        ])

        # Right Wall inner face (Z = -D/2)
        pts_right_wall = prj([
            [-W/2, 0,  D/2],
            [-W/2, 0, -D/2],
            [-W/2, H, -D/2],
            [-W/2, H,  D/2],
        ])

        # Wall Tops (physical 3D thickness)
        pts_top_left = prj([
            [ W/2,     H, D/2],
            [-W/2,     H, D/2],
            [-W/2 - T, H, D/2 + T],
            [ W/2,     H, D/2 + T],
        ])

        pts_top_right = prj([
            [-W/2,     H,  D/2],
            [-W/2,     H, -D/2],
            [-W/2 - T, H, -D/2],
            [-W/2 - T, H,  D/2 + T],
        ])

        # 3D Floor Slab / Pedestal drop faces (from Y=0 down to Y=-B)
        pts_slab_left = prj([
            [ W/2,  0,  D/2],
            [ W/2,  0, -D/2],
            [ W/2, -B, -D/2],
            [ W/2, -B,  D/2],
        ])

        pts_slab_right = prj([
            [ W/2,  0, -D/2],
            [-W/2,  0, -D/2],
            [-W/2, -B, -D/2],
            [ W/2, -B, -D/2],
        ])

        wall_info = self.current_wall
        floor_info = self.current_floor

        # 4. Render 3D Floor Pedestal Slab (Dark architectural base)
        cv2.fillPoly(canvas, [pts_slab_left], (36, 40, 50), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_slab_right], (28, 31, 40), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts_slab_left], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts_slab_right], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)

        # 5. Render Left Wall & Right Wall Inner Faces
        cv2.fillPoly(canvas, [pts_left_wall], wall_info["left_bgr"], lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_right_wall], wall_info["right_bgr"], lineType=cv2.LINE_AA)

        # 6. Render Wall Top Thickness Faces
        cv2.fillPoly(canvas, [pts_top_left], wall_info["top_bgr"], lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_top_right], wall_info["right_bgr"], lineType=cv2.LINE_AA)

        # 7. Render 3D Floor Surface
        cv2.fillPoly(canvas, [pts_floor], floor_info["base_bgr"], lineType=cv2.LINE_AA)

        # 8. Render True 3D Perspective Floor Texture Lines
        joint_col = floor_info["joint_bgr"]
        f_type = floor_info.get("type", "parquet")

        if f_type == "parquet":
            # Longitudinal planks along Z with cross joints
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
            # Elegant square marble tiles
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
            # Clean architectural slabs / grid
            grid_steps = 11
            for zi in np.linspace(-D/2, D/2, grid_steps):
                p1 = prj([[-W/2, 0, zi]])[0]
                p2 = prj([[ W/2, 0, zi]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)
            for xi in np.linspace(-W/2, W/2, grid_steps):
                p1 = prj([[xi, 0, -D/2]])[0]
                p2 = prj([[xi, 0,  D/2]])[0]
                cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

        # 9. 3D Baseboards (Süpürgelik) along Wall Bottoms
        sb_h = 0.10
        sb_left = prj([
            [ W/2, 0,    D/2],
            [-W/2, 0,    D/2],
            [-W/2, sb_h, D/2],
            [ W/2, sb_h, D/2],
        ])
        sb_right = prj([
            [-W/2, 0,     D/2],
            [-W/2, 0,    -D/2],
            [-W/2, sb_h, -D/2],
            [-W/2, sb_h,  D/2],
        ])
        cv2.fillPoly(canvas, [sb_left], (45, 48, 58), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [sb_right], (38, 41, 50), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [sb_left], True, (65, 70, 82), 1, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [sb_right], True, (65, 70, 82), 1, lineType=cv2.LINE_AA)

        # 10. Recessed 3D Panoramic Window on Left Wall (Z = D/2)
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
        pts_win_jam_r = prj([
            [wx2, wy1, D/2],
            [wx2, wy2, D/2],
            [wx2, wy2, D/2 + w_depth],
            [wx2, wy1, D/2 + w_depth],
        ])
        cv2.fillPoly(canvas, [pts_win_outer], (52, 58, 68), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_win_sill], (125, 132, 145), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_win_jam_r], (95, 102, 115), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_win_glass], (218, 202, 168), lineType=cv2.LINE_AA)

        # Glass reflection highlight & vertical window mullion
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

        # 11. Warm Daylight Spill on Floor from 3D Window
        sun_pts = prj([
            [wx1 - 0.05, 0, D/2 - 0.18],
            [wx2 + 0.05, 0, D/2 - 0.18],
            [wx2 - 0.35, 0, D/2 - 1.75],
            [wx1 - 0.45, 0, D/2 - 1.75],
        ])
        sun_overlay = canvas.copy()
        cv2.fillPoly(sun_overlay, [sun_pts], (215, 235, 250), lineType=cv2.LINE_AA)
        cv2.addWeighted(sun_overlay, 0.14, canvas, 0.86, 0, canvas)

        # 12. Modern Architectural Doorway on Right Wall (X = -W/2)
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
        p_corner_top = pts_left_wall[2]
        # Soft shadow gradient near corner
        cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (30, 34, 44), 3, lineType=cv2.LINE_AA)
        cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (15, 18, 25), 1, lineType=cv2.LINE_AA)

        # Architectural contour outlines
        for p in [pts_floor, pts_left_wall, pts_right_wall, pts_top_left, pts_top_right]:
            cv2.polylines(canvas, [p], True, (42, 46, 56), 1, lineType=cv2.LINE_AA)

        # Floor center anchor crosshair (subtle cyan/gold)
        p_anchor = prj([[0, 0, 0]])[0]
        cv2.drawMarker(canvas, tuple(p_anchor), (0, 220, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

        # Architectural stamp watermark
        stamp = f"3B SANAL ODA: {size_info['name']} | {floor_info['name']} | {wall_info['name']}"
        cv2.putText(canvas, stamp, (24, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 150, 168), 1, cv2.LINE_AA)

        return canvas

    def create_cad_blueprint(self, w=1280, h=720):
        """
        Renders an authentic 2D top-down architectural CAD blueprint layout
        with perimeter walls matching the 3D room dimensions, door swing arc, and window markers.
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

        size_info = self.current_size
        # Scaled 2D room box matching enlarged room
        scale_ratio = size_info["w"] / 5.6
        box_w = int(740 * scale_ratio)
        box_h = int(510 * (size_info["d"] / 5.4))

        rx1 = (w - box_w) // 2
        rx2 = rx1 + box_w
        ry1 = 152
        ry2 = ry1 + box_h

        # Outer walls
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (160, 135, 95), 3, cv2.LINE_AA)
        cv2.rectangle(canvas, (rx1 - 6, ry1 - 6), (rx2 + 6, ry2 + 6), (95, 78, 54), 1, cv2.LINE_AA)

        # Door opening on right wall with swing arc
        door_h = 65
        door_y = ry2 - 100
        # Cut wall
        cv2.line(canvas, (rx2, door_y), (rx2, door_y + door_h), (36, 26, 18), 6)
        # Door leaf
        cv2.line(canvas, (rx2, door_y), (rx2 - door_h, door_y), (190, 160, 110), 2, cv2.LINE_AA)
        # Door swing arc
        cv2.ellipse(canvas, (rx2, door_y), (door_h, door_h), 0, 180, 270, (140, 115, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, "KAPI (90cm)", (rx2 + 15, door_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 150, 110), 1, cv2.LINE_AA)

        # Architectural window marker on top wall (140cm)
        win_w = 135
        wx1 = (rx1 + rx2) // 2 - win_w // 2
        wx2 = wx1 + win_w
        cv2.line(canvas, (wx1, ry1), (wx2, ry1), (36, 26, 18), 6)
        cv2.rectangle(canvas, (wx1, ry1 - 4), (wx2, ry1 + 4), (210, 225, 240), 1, cv2.LINE_AA)
        cv2.line(canvas, (wx1, ry1), (wx2, ry1), (120, 210, 245), 2, cv2.LINE_AA)
        cv2.putText(canvas, "PENCERE (140cm)", (wx1 + 12, ry1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 200, 230), 1, cv2.LINE_AA)

        # Dimension labels
        dim_w_lbl = f"{size_info['w_m']}m"
        dim_d_lbl = f"{size_info['d_m']}m"
        cv2.putText(canvas, f"ODA GENISLIGI: {dim_w_lbl}", ((rx1 + rx2) // 2 - 65, ry1 - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 170, 125), 1, cv2.LINE_AA)
        cv2.putText(canvas, dim_d_lbl, (rx2 + 16, (ry1 + ry2) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 170, 125), 1, cv2.LINE_AA)

        # Center axes
        cx_bp, cy_bp = (rx1 + rx2) // 2, (ry1 + ry2) // 2
        cv2.line(canvas, (cx_bp, ry1), (cx_bp, ry2), (62, 50, 35), 1, cv2.LINE_AA)
        cv2.line(canvas, (rx1, cy_bp), (rx2, cy_bp), (62, 50, 35), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (cx_bp, cy_bp), (0, 210, 240), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

        # Room info badge
        area = round(size_info['w_m'] * size_info['d_m'], 1)
        stamp = f"KAT PLANI: {size_info['name']} | Alan: {area} m2"
        cv2.putText(canvas, stamp, (24, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 155, 115), 1, cv2.LINE_AA)

        return canvas

    def decorate_ar_camera_frame(self, raw_frame):
        """
        Overlays a subtle, perspective-correct 3D spatial AR floor grid and room boundary
        onto the live webcam feed for Real-Room Augmented Reality placement.
        """
        canvas = raw_frame.copy()
        h, w = canvas.shape[:2]
        overlay = canvas.copy()

        yaw = 215.0
        pitch = 16.0
        ry, rx = math.radians(yaw), math.radians(pitch)
        cos_y, sin_y = math.cos(ry), math.sin(ry)
        cos_x, sin_x = math.cos(rx), math.sin(rx)
        Ry = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]], dtype=np.float32)
        R = Rx @ Ry

        size_info = self.current_size
        W, D = size_info["w"], size_info["d"]
        scale = size_info["scale"]
        cx, cy = size_info["cx"], size_info["cy"]

        def prj(pts_3d):
            pts = np.asarray(pts_3d, dtype=np.float32)
            rot = pts @ R.T
            sx = rot[:, 0] * scale + cx
            sy = -rot[:, 1] * scale + cy
            return np.column_stack([sx, sy]).astype(np.int32)

        pts_floor = prj([
            [-W/2, 0,  D/2],
            [ W/2, 0,  D/2],
            [ W/2, 0, -D/2],
            [-W/2, 0, -D/2],
        ])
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
        cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0, canvas)

        stamp = f"CANLI AR KAMERA MODU: {size_info['name']}"
        cv2.putText(canvas, stamp, (24, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 1, cv2.LINE_AA)
        return canvas

    def get_2d_room_bounds(self, w=1280, h=720):
        """Returns (rx1, ry1, rx2, ry2) of the 2D CAD room perimeter."""
        size_info = self.current_size
        scale_ratio = size_info["w"] / 5.6
        box_w = int(740 * scale_ratio)
        box_h = int(510 * (size_info["d"] / 5.4))
        rx1 = (w - box_w) // 2
        rx2 = rx1 + box_w
        ry1 = 152
        ry2 = ry1 + box_h
        return rx1, ry1, rx2, ry2

    def clamp_position(self, x, y, top_down_mode=False, w=1280, h=720):
        """Clamps furniture position to valid room/studio bounds so items never get lost under HUD."""
        if top_down_mode:
            rx1, ry1, rx2, ry2 = self.get_2d_room_bounds(w, h)
            pad = 28
            return (
                float(max(rx1 + pad, min(rx2 - pad, x))),
                float(max(ry1 + pad, min(ry2 - pad, y)))
            )
        return (
            float(max(130.0, min(w - 130.0, x))),
            float(max(185.0, min(h - 65.0, y)))
        )
