"""
Furniture Module
Handles 3D OBJ loading, perspective projection, spatial transformation (translate, scale, rotate),
color tinting, and rendering onto the camera feed.
"""

import os
import cv2
import numpy as np


class OBJModel:
    """Lightweight pure-Python/NumPy Wavefront OBJ parser and 3D renderer."""
    def __init__(self, obj_path):
        self.vertices = []
        self.faces = []      # list of vertex indices (0-indexed)
        self.face_materials = []
        self.materials = {}  # mat_name: (B, G, R) in 0..255
        self.current_mat = None

        self._load_obj(obj_path)
        self._center_and_normalize()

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
                    # OBJ coordinates: x, y, z
                    vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                    self.vertices.append([vx, vy, vz])
                elif parts[0] == 'f' and len(parts) >= 4:
                    face_v = []
                    for p in parts[1:]:
                        idx = int(p.split('/')[0])
                        # OBJ indices are 1-based; convert to 0-based
                        face_v.append(idx - 1 if idx > 0 else len(self.vertices) + idx)
                    # Triangulate or keep polygons
                    self.faces.append(face_v)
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
                    # RGB in 0..1 to BGR in 0..255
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


class FurnitureItem:
    """
    Represents an interactive AR furniture item placed in the room.
    """
    def __init__(self, name, obj_path, initial_pos=(320, 320), initial_scale=220.0):
        self.name = name
        self.model = OBJModel(obj_path)
        self.pos = np.array(initial_pos, dtype=np.float32)  # (x, y) screen pixels
        self.scale = float(initial_scale)                   # scale in pixels
        self.rotation_y = 45.0                             # degrees
        self.rotation_x = -15.0                            # pitch tilt
        self.custom_color = None                           # (B, G, R) override for primary material
        self.is_grabbed = False
        self.bounding_box = (0, 0, 0, 0)                   # (x1, y1, x2, y2)

    def contains_point(self, pt):
        """Checks if a 2D screen coordinate (x, y) falls inside the item's interaction area."""
        x, y = pt
        x1, y1, x2, y2 = self.bounding_box
        # Expand hit-box slightly for smooth touchless interaction
        pad = 25
        return (x1 - pad <= x <= x2 + pad) and (y1 - pad <= y <= y2 + pad)

    def update_transform(self, delta_x=0, delta_y=0, delta_scale=0, delta_rot=0):
        self.pos[0] += delta_x
        self.pos[1] += delta_y
        self.scale = max(80.0, min(500.0, self.scale + delta_scale))
        self.rotation_y = (self.rotation_y + delta_rot) % 360

    def render(self, frame, draw_wireframe=False):
        """
        Renders the 3D model onto the frame using perspective projection and depth sorting.
        """
        if len(self.model.vertices) == 0:
            return

        h, w = frame.shape[:2]

        # Rotation matrices
        rad_y = np.radians(self.rotation_y)
        rad_x = np.radians(self.rotation_x)

        # Ry (yaw)
        cos_y, sin_y = np.cos(rad_y), np.sin(rad_y)
        Ry = np.array([
            [cos_y, 0, sin_y],
            [0, 1, 0],
            [-sin_y, 0, cos_y]
        ], dtype=np.float32)

        # Rx (pitch)
        cos_x, sin_x = np.cos(rad_x), np.sin(rad_x)
        Rx = np.array([
            [1, 0, 0],
            [0, cos_x, -sin_x],
            [0, sin_x, cos_x]
        ], dtype=np.float32)

        R = Rx @ Ry

        # Rotate vertices
        rot_v = self.model.vertices @ R.T

        # Invert Y for screen space (screen Y goes down)
        rot_v[:, 1] = -rot_v[:, 1]

        # Scale and translate
        screen_x = rot_v[:, 0] * self.scale + self.pos[0]
        screen_y = rot_v[:, 1] * self.scale + self.pos[1]
        depth_z = rot_v[:, 2]

        # Update bounding box
        x1 = max(0, int(np.min(screen_x)))
        y1 = max(0, int(np.min(screen_y)))
        x2 = min(w, int(np.max(screen_x)))
        y2 = min(h, int(np.max(screen_y)))
        self.bounding_box = (x1, y1, x2, y2)

        # Painter's Algorithm: Sort faces by average depth (furthest to closest)
        face_depths = []
        for f in self.model.faces:
            fz = np.mean(depth_z[f])
            face_depths.append(fz)

        sorted_indices = np.argsort(face_depths)

        # Directional light source from top-right-front
        light_dir = np.array([0.4, -0.8, 0.5], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        # Render faces
        for idx in sorted_indices:
            face = self.model.faces[idx]
            if len(face) < 3:
                continue

            pts = np.column_stack((screen_x[face], screen_y[face])).astype(np.int32)

            # Calculate normal for shading
            v0 = rot_v[face[0]]
            v1 = rot_v[face[1]]
            v2 = rot_v[face[2]]
            normal = np.cross(v1 - v0, v2 - v0)
            norm_len = np.linalg.norm(normal)

            if norm_len > 1e-6:
                normal /= norm_len
                # Lambertian diffuse shading
                intensity = max(0.25, float(np.dot(normal, light_dir)))
            else:
                intensity = 0.7

            # Determine color
            mat_name = self.model.face_materials[idx]
            base_color = self.model.materials.get(mat_name, (180, 180, 180))

            # Apply custom color if specified (to non-metal surfaces like cushions, lampshades, tabletops)
            if self.custom_color and (not mat_name or 'metal' not in mat_name.lower()):
                base_color = self.custom_color

            # Shaded BGR color
            shaded_color = (
                min(255, int(base_color[0] * intensity)),
                min(255, int(base_color[1] * intensity)),
                min(255, int(base_color[2] * intensity))
            )

            cv2.fillPoly(frame, [pts], shaded_color, lineType=cv2.LINE_AA)

            if draw_wireframe or self.is_grabbed:
                wire_color = (0, 255, 255) if self.is_grabbed else (40, 40, 40)
                cv2.polylines(frame, [pts], isClosed=True, color=wire_color, thickness=1, lineType=cv2.LINE_AA)
