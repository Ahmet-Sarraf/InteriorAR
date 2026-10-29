"""
Furniture Module
Handles 3D OBJ loading, perspective projection, spatial transformation (translate, scale, rotate),
color tinting, grounding contact shadows, top-down 2D floor plan rendering, and vectorized 3D math.
"""

import os
import math
import cv2
import numpy as np


# In-memory cache to avoid re-parsing OBJ files when duplicating or re-spawning models
_MODEL_CACHE = {}


class OBJModel:
    """Lightweight pure-Python/NumPy Wavefront OBJ parser and vectorized 3D mesh container."""
    def __init__(self, obj_path):
        self.vertices = []
        self.faces = []      # list of vertex index arrays (0-indexed)
        self.face_materials = []
        self.materials = {}  # mat_name: (B, G, R) in 0..255
        self.current_mat = None

        self._load_obj(obj_path)
        self._center_and_normalize()
        self._precompute_face_attributes()

    def _load_obj(self, obj_path):
        if not os.path.exists(obj_path):
            raise FileNotFoundError(f"Model file not found: {obj_path}")

        base_dir = os.path.dirname(obj_path)

        with open(obj_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if parts[0] == 'mtllib' and len(parts) > 1:
                    mtl_file = os.path.join(base_dir, parts[1])
                    self._load_mtl(mtl_file)
                elif parts[0] == 'usemtl' and len(parts) > 1:
                    self.current_mat = parts[1]
                elif parts[0] == 'v' and len(parts) >= 4:
                    vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                    self.vertices.append([vx, vy, vz])
                elif parts[0] == 'f' and len(parts) >= 4:
                    face_v = []
                    for p in parts[1:]:
                        idx = int(p.split('/')[0])
                        face_v.append(idx - 1 if idx > 0 else len(self.vertices) + idx)
                    if len(face_v) >= 3:
                        self.faces.append(np.array(face_v, dtype=np.int32))
                        self.face_materials.append(self.current_mat)

        self.vertices = np.array(self.vertices, dtype=np.float32)

    def _load_mtl(self, mtl_path):
        if not os.path.exists(mtl_path):
            return
        curr_mat = None
        with open(mtl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts or line.startswith('#'):
                    continue
                if parts[0] == 'newmtl' and len(parts) > 1:
                    curr_mat = parts[1]
                elif parts[0] == 'Kd' and len(parts) >= 4 and curr_mat:
                    r, g, b = float(parts[1]), float(parts[2]), float(parts[3])
                    self.materials[curr_mat] = (int(b * 255), int(g * 255), int(r * 255))

    def _center_and_normalize(self):
        """Centers vertices around origin and normalizes maximum dimension to 1.0."""
        if len(self.vertices) == 0:
            return
        min_vals = np.min(self.vertices, axis=0)
        max_vals = np.max(self.vertices, axis=0)
        center = (min_vals + max_vals) / 2.0
        self.vertices -= center

        scale = np.max(max_vals - min_vals)
        if scale > 0:
            self.vertices /= scale

        # Store normalized 3D bounding dimensions (width X, height Y, depth Z)
        self.dimensions = (max_vals - min_vals) / (scale if scale > 0 else 1.0)

    def _precompute_face_attributes(self):
        """Precomputes face centroids, unit normals, and base colors for vectorized rendering."""
        num_faces = len(self.faces)
        if num_faces == 0 or len(self.vertices) == 0:
            self.face_centroids = np.zeros((0, 3), dtype=np.float32)
            self.face_normals = np.zeros((0, 3), dtype=np.float32)
            self.face_base_colors = np.zeros((0, 3), dtype=np.float32)
            self.face_paintable = np.zeros((0,), dtype=bool)
            return

        centroids = np.empty((num_faces, 3), dtype=np.float32)
        normals = np.empty((num_faces, 3), dtype=np.float32)
        base_colors = np.empty((num_faces, 3), dtype=np.float32)
        paintable = np.empty((num_faces,), dtype=bool)

        for i, face in enumerate(self.faces):
            pts = self.vertices[face]
            centroids[i] = np.mean(pts, axis=0)

            v0, v1, v2 = pts[0], pts[1], pts[2]
            n = np.cross(v1 - v0, v2 - v0)
            norm_len = float(np.linalg.norm(n))
            if norm_len > 1e-6:
                normals[i] = n / norm_len
            else:
                normals[i] = (0.0, 1.0, 0.0)

            mat_name = self.face_materials[i]
            base_colors[i] = self.materials.get(mat_name, (180, 180, 180))
            paintable[i] = (not mat_name) or ('metal' not in mat_name.lower() and 'glass' not in mat_name.lower())

        self.face_centroids = centroids
        self.face_normals = normals
        self.face_base_colors = base_colors
        self.face_paintable = paintable


def get_cached_model(obj_path):
    """Returns a cached OBJModel instance for fast cloning and spawning."""
    abs_path = os.path.abspath(obj_path)
    if abs_path not in _MODEL_CACHE:
        _MODEL_CACHE[abs_path] = OBJModel(abs_path)
    return _MODEL_CACHE[abs_path]


class FurnitureItem:
    """
    Represents an interactive AR furniture item placed in the room.
    Supports both 3D Isometric Studio projection and Top-Down 2D Floor Plan projection.
    """
    def __init__(self, name, obj_path, initial_pos=(320, 320), initial_scale=250.0):
        self.name = name
        self.obj_path = obj_path
        self.model = get_cached_model(obj_path)
        self.pos = np.array(initial_pos, dtype=np.float32)  # (x, y) screen pixels
        self.scale = float(initial_scale)                   # scale in pixels
        # 215 deg yaw and 16 deg pitch places the model in a natural front-facing isometric orientation
        self.rotation_y = 215.0
        self.rotation_x = 16.0
        self.custom_color = None                           # (B, G, R) override for primary material
        self.is_grabbed = False
        self.bounding_box = (0, 0, 0, 0)                   # (x1, y1, x2, y2)
        base_fname = os.path.basename(obj_path).lower()
        self.is_floor_item = ('rug' in base_fname or (base_fname.startswith('floor') and 'lamp' not in base_fname))

    def to_dict(self):
        """Serializes furniture item state to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "obj_file": os.path.basename(self.obj_path),
            "pos": [float(self.pos[0]), float(self.pos[1])],
            "scale": float(self.scale),
            "rotation_y": float(self.rotation_y),
            "custom_color": list(self.custom_color) if self.custom_color is not None else None
        }

    @classmethod
    def from_dict(cls, data, models_dir, top_down_mode=False):
        """Restores a FurnitureItem instance from a dictionary."""
        obj_path = os.path.join(models_dir, data["obj_file"])
        item = cls(
            data["name"],
            obj_path,
            initial_pos=tuple(data["pos"]),
            initial_scale=float(data["scale"])
        )
        item.rotation_y = float(data.get("rotation_y", 215.0))
        item.rotation_x = 89.0 if top_down_mode else 16.0
        if data.get("custom_color") is not None:
            item.custom_color = tuple(int(c) for c in data["custom_color"])
        return item

    def clone(self, offset=(45, 25)):
        """Creates an independent copy of this furniture item preserving scale, angle, and color."""
        new_pos = (float(self.pos[0] + offset[0]), float(self.pos[1] + offset[1]))
        copied = FurnitureItem(self.name, self.obj_path, initial_pos=new_pos, initial_scale=self.scale)
        copied.rotation_y = self.rotation_y
        copied.rotation_x = self.rotation_x
        copied.custom_color = self.custom_color
        return copied

    def contains_point(self, pt):
        """Checks if a 2D screen coordinate (x, y) falls inside the item's interaction area."""
        if pt is None:
            return False
        x, y = pt
        x1, y1, x2, y2 = self.bounding_box
        pad = 25
        return (x1 - pad <= x <= x2 + pad) and (y1 - pad <= y <= y2 + pad)

    def update_transform(self, delta_x=0, delta_y=0, delta_scale=0, delta_rot=0):
        self.pos[0] += delta_x
        self.pos[1] += delta_y
        self.scale = max(45.0, min(350.0, self.scale + delta_scale))
        self.rotation_y = (self.rotation_y + delta_rot) % 360.0

    def render(self, frame, draw_wireframe=False, top_down_mode=False):
        """
        Renders the 3D model onto the frame using vectorized NumPy transformations,
        back-face culling, contact floor shadow, and smooth 3D <-> 2D Floor Plan transition.
        """
        if len(self.model.vertices) == 0 or len(self.model.faces) == 0:
            return

        h, w = frame.shape[:2]

        # Smoothly animate camera pitch between 3D Studio (16 deg) and Top-Down 2D Floor Plan (89 deg)
        target_rx = 89.0 if top_down_mode else 16.0
        self.rotation_x = 0.78 * self.rotation_x + 0.22 * target_rx

        # Rotation matrices
        rad_y = np.radians(self.rotation_y)
        rad_x = np.radians(self.rotation_x)

        # Ry (yaw)
        cos_y, sin_y = float(np.cos(rad_y)), float(np.sin(rad_y))
        Ry = np.array([
            [cos_y, 0.0, sin_y],
            [0.0, 1.0, 0.0],
            [-sin_y, 0.0, cos_y]
        ], dtype=np.float32)

        # Rx (pitch)
        cos_x, sin_x = float(np.cos(rad_x)), float(np.sin(rad_x))
        Rx = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cos_x, -sin_x],
            [0.0, sin_x, cos_x]
        ], dtype=np.float32)

        R = Rx @ Ry

        # Rotate vertices in right-handed 3D space (+X right, +Y up, +Z towards viewer)
        rot_v = self.model.vertices @ R.T

        # Project to 2D screen space (invert Y because screen Y goes down)
        screen_x = rot_v[:, 0] * self.scale + self.pos[0]
        screen_y = -rot_v[:, 1] * self.scale + self.pos[1]
        screen_pts = np.column_stack((screen_x, screen_y)).astype(np.int32)

        # Update bounding box
        x1 = max(0, int(np.min(screen_x)))
        y1 = max(0, int(np.min(screen_y)))
        x2 = min(w, int(np.max(screen_x)))
        y2 = min(h, int(np.max(screen_y)))
        self.bounding_box = (x1, y1, x2, y2)

        is_plan_view = (self.rotation_x > 55.0)

        # 1. Vectorized Back-Face Culling & Painter's Algorithm Depth Sorting
        rot_normals_room = self.model.face_normals @ Ry.T
        rot_normals_cam = rot_normals_room @ Rx.T

        # Cull back-facing polygons pointing away from camera
        visible_mask = rot_normals_cam[:, 2] >= -0.08
        visible_indices = np.nonzero(visible_mask)[0]
        if len(visible_indices) == 0:
            visible_indices = np.arange(len(self.model.faces))

        # Exact linear centroid depth + subtle surface-normal tie-breaker
        face_depths = (self.model.face_centroids @ R[2, :]) + 0.015 * self.model.face_normals[:, 1]
        vis_depths = face_depths[visible_indices]
        sorted_vis = visible_indices[np.argsort(vis_depths)]

        # 2. Perspective-Correct 3D Grounding Contact Shadow (ROI-blended for 60 FPS)
        if not self.is_floor_item and not is_plan_view and hasattr(self.model, "dimensions"):
            dx, dy, dz = self.model.dimensions
            y_floor = -float(dy) * 0.5
            hx = float(dx) * 0.48
            hz = float(dz) * 0.48
            # 8-point beveled footprint in 3D model space (shifted slightly opposite to ceiling light)
            ox, oz = -0.03 * float(dx), -0.03 * float(dz)
            c = 0.78
            base_ring = np.array([
                [ox - hx,     y_floor, oz - hz * c],
                [ox - hx * c, y_floor, oz - hz],
                [ox + hx * c, y_floor, oz - hz],
                [ox + hx,     y_floor, oz - hz * c],
                [ox + hx,     y_floor, oz + hz * c],
                [ox + hx * c, y_floor, oz + hz],
                [ox - hx * c, y_floor, oz + hz],
                [ox - hx,     y_floor, oz + hz * c],
            ], dtype=np.float32)

            rot_sh = base_ring @ R.T
            sh_x = rot_sh[:, 0] * self.scale + self.pos[0]
            sh_y = -rot_sh[:, 1] * self.scale + self.pos[1] + (5.0 if self.is_grabbed else 2.0)
            sh_pts = np.column_stack((sh_x, sh_y)).astype(np.int32)

            sx1 = max(0, int(np.min(sh_x)) - 6)
            sy1 = max(0, int(np.min(sh_y)) - 6)
            sx2 = min(w, int(np.max(sh_x)) + 6)
            sy2 = min(h, int(np.max(sh_y)) + 6)
            if sx2 > sx1 and sy2 > sy1:
                roi = frame[sy1:sy2, sx1:sx2]
                sh_overlay = roi.copy()
                local_pts = sh_pts - np.array([[sx1, sy1]], dtype=np.int32)
                cv2.fillPoly(sh_overlay, [local_pts], (12, 14, 18), lineType=cv2.LINE_AA)
                alpha_sh = 0.22 if self.is_grabbed else 0.30
                cv2.addWeighted(sh_overlay, alpha_sh, roi, 1.0 - alpha_sh, 0, roi)
                if self.is_grabbed:
                    cv2.polylines(roi, [local_pts], True, (0, 220, 255), 1, lineType=cv2.LINE_AA)

        # 3. Vectorized Lambertian Lighting in Room Space (ceiling light stays above in both 3D & 2D modes)
        light_dir = np.array([0.35, 0.82, 0.45], dtype=np.float32)
        intensities = np.clip(rot_normals_room[sorted_vis] @ light_dir, 0.34, 1.0)

        # Compute shaded face colors in bulk
        colors = self.model.face_base_colors[sorted_vis].copy()
        if self.custom_color is not None:
            paint_mask = self.model.face_paintable[sorted_vis]
            colors[paint_mask] = self.custom_color

        shaded_colors = np.clip(colors * intensities[:, np.newaxis], 0, 255).astype(np.uint8)

        # 4. Rasterize sorted visible faces
        draw_edges = draw_wireframe or self.is_grabbed
        wire_color = (0, 255, 255) if self.is_grabbed else (40, 40, 40)

        for i, face_idx in enumerate(sorted_vis):
            face = self.model.faces[face_idx]
            pts = screen_pts[face]
            col = (int(shaded_colors[i, 0]), int(shaded_colors[i, 1]), int(shaded_colors[i, 2]))
            cv2.fillPoly(frame, [pts], col, lineType=cv2.LINE_AA)
            if draw_edges:
                cv2.polylines(frame, [pts], isClosed=True, color=wire_color, thickness=1, lineType=cv2.LINE_AA)

        # 5. Architectural CAD Overlay in Top-Down 2D Floor Plan Mode
        if is_plan_view and x2 > x1 and y2 > y1:
            box_col = (0, 255, 255) if self.is_grabbed else (180, 210, 230)
            # Subtle CAD bounding frame
            cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), box_col, 1, lineType=cv2.LINE_AA)

            # Orientation direction arrow showing front of furniture
            cx, cy = int(self.pos[0]), int(self.pos[1])
            # In model space, front is -Z (which at rotation_y=215 faces bottom-right)
            front_dx = -math.sin(rad_y)
            front_dy = -math.cos(rad_y)
            arrow_len = max(18, int(min(x2 - x1, y2 - y1) * 0.42))
            tip_x = int(cx + front_dx * arrow_len)
            tip_y = int(cy + front_dy * arrow_len)
            cv2.arrowedLine(frame, (cx, cy), (tip_x, tip_y), (0, 230, 255), 2, cv2.LINE_AA, tipLength=0.32)

            # Compact dimension & angle tag below item
            w_cm = int((x2 - x1) * 0.6)
            d_cm = int((y2 - y1) * 0.6)
            tag = f"{w_cm}x{d_cm}cm | {int(self.rotation_y) % 360} deg"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
            tx = max(6, min(w - tw - 6, cx - tw // 2))
            ty = min(h - 8, y2 + 15)
            cv2.rectangle(frame, (tx - 4, ty - th - 3), (tx + tw + 4, ty + 3), (18, 24, 34), -1)
            cv2.putText(frame, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 230, 255), 1, cv2.LINE_AA)

