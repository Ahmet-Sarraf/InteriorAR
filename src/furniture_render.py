"""Mobilya projeksiyonu, yüzey renklendirme ve tekil çizim."""

import math
import cv2
import numpy as np
from src.text_renderer import put_text, get_text_size

class FurnitureRender:
    def _compute_frame_transform(self, frame_shape, top_down_mode=False, target_pitch=16.0, room_yaw=215.0):
        """Eğim geçişini yumuşatır ve 3B model köşelerini 2B ekran uzayına izdüşürür."""
        h, w = frame_shape[:2]
        base_pitch = float(target_pitch)
        target_rx = 89.0 if top_down_mode else base_pitch
        self.rotation_x = 0.78 * self.rotation_x + 0.22 * target_rx

        pitch_span = max(1.0, 89.0 - base_pitch)
        plan_blend = max(0.0, min(1.0, (89.0 - self.rotation_x) / pitch_span))
        eff_elev_y = float(self.elevation_px) * plan_blend
        eff_yaw_deg = (self.rotation_y + plan_blend * (float(room_yaw) - 215.0)) - (1.0 - plan_blend) * 35.0

        rad_y = np.radians(eff_yaw_deg)
        rad_x = np.radians(self.rotation_x)

        cos_y, sin_y = float(np.cos(rad_y)), float(np.sin(rad_y))
        Ry = np.array([
            [cos_y, 0.0, sin_y],
            [0.0, 1.0, 0.0],
            [-sin_y, 0.0, cos_y]
        ], dtype=np.float32)

        cos_x, sin_x = float(np.cos(rad_x)), float(np.sin(rad_x))
        Rx = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cos_x, -sin_x],
            [0.0, sin_x, cos_x]
        ], dtype=np.float32)

        R = Rx @ Ry
        rot_v = self.model.vertices @ R.T
        screen_x = rot_v[:, 0] * self.scale + self.pos[0]
        screen_y = -rot_v[:, 1] * self.scale + self.pos[1] - eff_elev_y
        screen_pts = np.column_stack((screen_x, screen_y)).astype(np.int32)

        x1 = max(0, int(np.min(screen_x)))
        y1 = max(0, int(np.min(screen_y)))
        x2 = min(w, int(np.max(screen_x)))
        y2 = min(h, int(np.max(screen_y)))
        self.bounding_box = (x1, y1, x2, y2)

        is_plan_view = (self.rotation_x > 55.0)
        return R, Ry, Rx, cos_x, sin_x, rad_y, eff_elev_y, is_plan_view, screen_pts

    def _compute_footprint(self, R, cos_x):
        """Eşyanın 3B taban halkasından zemin taban izi (footprint) dikdörtgenini günceller."""
        x1, y1, x2, y2 = self.bounding_box
        if self.is_floor_item or not hasattr(self.model, "dimensions"):
            self.footprint_box = (float(x1), float(y1), float(x2), float(y2))
            return

        if self.model.base_hull_3d is not None:
            base_ring = self.model.base_hull_3d
        else:
            dx, dy, dz = self.model.dimensions
            y_floor = -float(dy) * 0.5
            hx, hz = float(dx) * 0.48, float(dz) * 0.48
            base_ring = np.array([
                [-hx, y_floor, -hz], [hx, y_floor, -hz],
                [hx, y_floor, hz], [-hx, y_floor, hz]
            ], dtype=np.float32)

        rot_sh = base_ring @ R.T
        sh_x = rot_sh[:, 0] * self.scale + self.pos[0]

        y_floor_val = -float(self.model.dimensions[1]) * 0.5
        center_y_shift = -cos_x * y_floor_val * self.scale
        fx1 = float(np.min(sh_x))
        fy1 = float(np.min(-rot_sh[:, 1] * self.scale + self.pos[1] - center_y_shift))
        fx2 = float(np.max(sh_x))
        fy2 = float(np.max(-rot_sh[:, 1] * self.scale + self.pos[1] - center_y_shift))
        self.footprint_box = (fx1, fy1, fx2, fy2)

    def _shade_visible_faces(self, rot_normals_room, rot_normals_cam, visible_indices, ambient_gain=1.0, ambient_tint=(1.0, 1.0, 1.0)):
        """Görünür yüzeylere 3 noktalı stüdyo aydınlatması ve AR ortam ışığı kazancı/tonu uygular."""
        n_room = rot_normals_room[visible_indices]
        n_cam = rot_normals_cam[visible_indices]

        key_dir = np.array([0.35, 0.82, 0.45], dtype=np.float32)
        key_dir /= float(np.linalg.norm(key_dir))
        fill_dir = np.array([-0.25, 0.30, 0.92], dtype=np.float32)
        fill_dir /= float(np.linalg.norm(fill_dir))
        half_vec = np.array([0.22, 0.55, 0.80], dtype=np.float32)
        half_vec /= float(np.linalg.norm(half_vec))

        key_diff = np.clip(n_room @ key_dir, 0.0, 1.0)
        fill_diff = np.clip(n_room @ fill_dir, 0.0, 1.0)
        hemi_ao = 0.38 + 0.14 * np.clip(n_room[:, 1], -0.5, 1.0)

        colors = self.model.face_base_colors[visible_indices].copy()
        if self.custom_color is not None:
            paint_mask = self.model.face_paintable[visible_indices]
            colors[paint_mask] = self.custom_color

        # Yönlü ana ışık, sıcak pencere yansıması ve yarıküre ortam ışığını AR ışık çarpanıyla birleştir
        tint_arr = np.array([[ambient_tint[0], ambient_tint[1], ambient_tint[2]]], dtype=np.float32)
        light_rgb = (
            hemi_ao[:, np.newaxis]
            + 0.54 * key_diff[:, np.newaxis]
            + 0.14 * fill_diff[:, np.newaxis] * np.array([[0.90, 0.96, 1.04]], dtype=np.float32)
        ) * float(ambient_gain) * tint_arr
        shaded = colors * np.clip(light_rgb, 0.28, 1.18)

        # Metal ve cam yüzeylerde hafif Blinn-Phong parlama (specular) vurgusu
        if hasattr(self.model, "face_specular"):
            spec_mask = self.model.face_specular[visible_indices]
            if np.any(spec_mask):
                spec_pow = (np.clip(n_cam[spec_mask] @ half_vec, 0.0, 1.0) ** 14) * 52.0 * float(ambient_gain)
                shaded[spec_mask] += spec_pow[:, np.newaxis]

        return np.clip(shaded, 0, 255).astype(np.uint8)

    def _draw_overlays_and_badges(self, frame, is_plan_view, rad_y, show_lock_badge=False, room=None):
        if is_plan_view:
            self._draw_plan_annotation(frame, rad_y, room)
        else:
            self._draw_item_badge(frame, show_lock_badge, room)

    def _draw_item_badge(self, frame, show_lock_badge, room):
        w = frame.shape[1]
        y1 = self.bounding_box[1]
        if self.is_locked and (show_lock_badge or self.is_grabbed):
            lock_tag = "KİLİTLİ"
            (tw, th), _ = get_text_size(lock_tag, 0.34, 1)
            tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
            ty = max(65, y1 - 8)
            cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (30, 52, 82), -1)
            cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (80, 185, 255), 1, cv2.LINE_AA)
            put_text(frame, lock_tag, (tx, ty), 0.34, (130, 220, 255), 1)
        elif self.obstruction_warning:
            warn_tag = self.obstruction_warning
            (tw, th), _ = get_text_size(warn_tag, 0.36, 2)
            tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
            ty = max(65, y1 - 8)
            cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (15, 65, 165), -1)
            cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (40, 160, 255), 1, cv2.LINE_AA)
            put_text(frame, warn_tag, (tx, ty), 0.36, (255, 255, 255), 2)
        elif self.is_grabbed:
            if self.is_colliding:
                warn_tag = "ÇARPIŞMA UYARISI!"
                (tw, th), _ = get_text_size(warn_tag, 0.38, 2)
                tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
                ty = max(65, y1 - 8)
                cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (20, 25, 160), -1)
                cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (60, 80, 255), 1, cv2.LINE_AA)
                put_text(frame, warn_tag, (tx, ty), 0.38, (255, 255, 255), 2)
            elif self.elevation_px > 5.0 and self.is_tabletop_item and not self.is_wall_item:
                elev_tag = "ÜST YÜZEYDE"
                (tw, th), _ = get_text_size(elev_tag, 0.34, 1)
                tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
                ty = max(65, y1 - 8)
                cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (20, 55, 35), -1)
                put_text(frame, elev_tag, (tx, ty), 0.34, (120, 255, 180), 1)
            else:
                w_cm, d_cm, h_cm = self.get_metric_dimensions_cm(room)
                dim_tag = f"{w_cm}x{d_cm}x{h_cm} cm"
                (tw, th), _ = get_text_size(dim_tag, 0.33, 1)
                tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
                ty = max(65, y1 - 8)
                cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (20, 28, 38), -1)
                cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (0, 210, 240), 1, cv2.LINE_AA)
                put_text(frame, dim_tag, (tx, ty), 0.33, (170, 240, 255), 1)

    def _draw_plan_annotation(self, frame, rad_y, room):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.bounding_box
        if x2 <= x1 or y2 <= y1:
            return
        if self.is_grabbed and self.is_colliding:
            box_col = (40, 60, 255)
        elif self.obstruction_warning:
            box_col = (40, 160, 255)
        elif self.is_grabbed:
            box_col = (0, 255, 255)
        else:
            box_col = (180, 210, 230)
        cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), box_col, 1, lineType=cv2.LINE_AA)

        cx, cy = int(self.pos[0]), int(self.pos[1])
        front_dx = -math.sin(rad_y)
        front_dy = -math.cos(rad_y)
        arrow_len = max(18, int(min(x2 - x1, y2 - y1) * 0.42))
        tip_x = int(cx + front_dx * arrow_len)
        tip_y = int(cy + front_dy * arrow_len)
        cv2.arrowedLine(frame, (cx, cy), (tip_x, tip_y), (0, 230, 255), 2, cv2.LINE_AA, tipLength=0.32)

        w_cm, d_cm, _ = self.get_metric_dimensions_cm(room)
        tag = f"{w_cm}x{d_cm}cm | {int(self.rotation_y) % 360}°"
        if self.obstruction_warning:
            tag = f"{self.obstruction_warning} ({w_cm}x{d_cm}cm)"
        (tw, th), _ = get_text_size(tag, 0.34, 1)
        tx = max(6, min(w - tw - 6, cx - tw // 2))
        ty = min(h - 8, y2 + 15)
        cv2.rectangle(frame, (tx - 4, ty - th - 3), (tx + tw + 4, ty + 3), (18, 24, 34), -1)
        put_text(frame, tag, (tx, ty), 0.34, (60, 175, 255) if self.obstruction_warning else (0, 230, 255), 1)

    def render(self, frame, draw_wireframe=False, top_down_mode=False, target_pitch=16.0, room_yaw=215.0, show_lock_badge=False, room=None, ambient_gain=1.0, ambient_tint=(1.0, 1.0, 1.0), draw_badges=True):
        """Tek bir 3B mobilya modelini arka yüz eleme ve stüdyo aydınlatması ile kare üzerine çizer."""
        if len(self.model.vertices) == 0 or len(self.model.faces) == 0:
            return

        R, Ry, Rx, cos_x, _, rad_y, _, is_plan_view, screen_pts = self._compute_frame_transform(
            frame.shape, top_down_mode=top_down_mode, target_pitch=target_pitch, room_yaw=room_yaw
        )

        rot_normals_room = self.model.face_normals @ Ry.T
        rot_normals_cam = rot_normals_room @ Rx.T

        visible_mask = rot_normals_cam[:, 2] >= -0.08
        visible_indices = np.nonzero(visible_mask)[0]
        if len(visible_indices) == 0:
            visible_indices = np.arange(len(self.model.faces))

        face_depths = (self.model.face_centroids @ R[2, :]) + 0.015 * self.model.face_normals[:, 1]
        vis_depths = face_depths[visible_indices]
        sorted_vis = visible_indices[np.argsort(vis_depths)]

        self._compute_footprint(R, cos_x)
        shaded_colors = self._shade_visible_faces(
            rot_normals_room, rot_normals_cam, sorted_vis,
            ambient_gain=ambient_gain, ambient_tint=ambient_tint,
        )

        draw_edges = draw_wireframe or self.is_grabbed
        if self.is_grabbed and self.is_colliding:
            wire_color = (40, 60, 255)
        elif self.is_grabbed:
            wire_color = (0, 255, 255)
        else:
            wire_color = (40, 40, 40)

        for i, face_idx in enumerate(sorted_vis):
            face = self.model.faces[face_idx]
            pts = screen_pts[face]
            col = (int(shaded_colors[i, 0]), int(shaded_colors[i, 1]), int(shaded_colors[i, 2]))
            cv2.fillPoly(frame, [pts], col, lineType=cv2.LINE_AA)
            if draw_edges:
                cv2.polylines(frame, [pts], isClosed=True, color=wire_color, thickness=1, lineType=cv2.LINE_AA)

        if draw_badges:
            self._draw_overlays_and_badges(frame, is_plan_view, rad_y, show_lock_badge=show_lock_badge, room=room)
