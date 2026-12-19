"""3B mobilya projeksiyonu, yüzey renklendirme ve tekil çizim."""

import cv2
import numpy as np
from src.text_renderer import put_text, get_text_size

# 3 noktalı stüdyo aydınlatması için normalize edilmiş yön vektörleri (ana ışık, dolgu, yarım vektör)
_KEY_DIR = np.array([0.35, 0.82, 0.45], dtype=np.float32)
_KEY_DIR /= float(np.linalg.norm(_KEY_DIR))
_FILL_DIR = np.array([-0.25, 0.30, 0.92], dtype=np.float32)
_FILL_DIR /= float(np.linalg.norm(_FILL_DIR))
_HALF_VEC = np.array([0.22, 0.55, 0.80], dtype=np.float32)
_HALF_VEC /= float(np.linalg.norm(_HALF_VEC))
# Dolgu ışığına hafif sıcak/soğuk ton ayrımı kazandıran BGR çarpanı
_FILL_TINT = np.array([[0.90, 0.96, 1.04]], dtype=np.float32)


class FurnitureRender:
    """FurnitureItem için 3B projeksiyon, aydınlatma, taban izi ve durum rozeti çizim mixin sınıfı."""

    def _compute_frame_transform(self, frame_shape):
        """3B model köşelerini 2B ekran uzayına izdüşürür ve etkileşim sınır kutusunu günceller."""
        h, w = frame_shape[:2]
        self.rotation_x = 16.0
        eff_elev_y = float(self.elevation_px)

        rad_y = np.radians(self.rotation_y)
        rad_x = np.radians(self.rotation_x)

        cos_y, sin_y = float(np.cos(rad_y)), float(np.sin(rad_y))
        Ry = np.array([
            [cos_y, 0.0, sin_y],
            [0.0, 1.0, 0.0],
            [-sin_y, 0.0, cos_y],
        ], dtype=np.float32)

        cos_x, sin_x = float(np.cos(rad_x)), float(np.sin(rad_x))
        Rx = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cos_x, -sin_x],
            [0.0, sin_x, cos_x],
        ], dtype=np.float32)

        # Önce Y (yatay yön), ardından sabit 16° X (izometrik eğim) dönüşünü uygula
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

        return R, Ry, Rx, cos_x, sin_x, eff_elev_y, screen_pts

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
                [hx, y_floor, hz], [-hx, y_floor, hz],
            ], dtype=np.float32)

        rot_sh = base_ring @ R.T
        sh_x = rot_sh[:, 0] * self.scale + self.pos[0]

        # Taban halkasını y=0 merkezine kaydırarak eşyanın pos[1] etrafında çarpışma kutusu üret
        y_floor_val = -float(self.model.dimensions[1]) * 0.5
        center_y_shift = -cos_x * y_floor_val * self.scale
        fx1 = float(np.min(sh_x))
        fy1 = float(np.min(-rot_sh[:, 1] * self.scale + self.pos[1] - center_y_shift))
        fx2 = float(np.max(sh_x))
        fy2 = float(np.max(-rot_sh[:, 1] * self.scale + self.pos[1] - center_y_shift))
        self.footprint_box = (fx1, fy1, fx2, fy2)

    def _shade_visible_faces(self, rot_normals_room, rot_normals_cam, visible_indices):
        """Görünür yüzeylere 3 noktalı stüdyo aydınlatması uygular."""
        n_room = rot_normals_room[visible_indices]
        n_cam = rot_normals_cam[visible_indices]

        # Ana ışık, dolgu ışığı ve yarımküre ortam gölgelemesi (hemisphere AO) bileşenleri
        key_diff = np.clip(n_room @ _KEY_DIR, 0.0, 1.0)
        fill_diff = np.clip(n_room @ _FILL_DIR, 0.0, 1.0)
        hemi_ao = 0.38 + 0.14 * np.clip(n_room[:, 1], -0.5, 1.0)

        colors = self.model.face_base_colors[visible_indices].copy()
        if self.custom_color is not None:
            paint_mask = self.model.face_paintable[visible_indices]
            colors[paint_mask] = self.custom_color

        light_rgb = (
            hemi_ao[:, np.newaxis]
            + 0.54 * key_diff[:, np.newaxis]
            + 0.14 * fill_diff[:, np.newaxis] * _FILL_TINT
        )
        shaded = colors * np.clip(light_rgb, 0.28, 1.18)

        # Metal/cam gibi yansıtıcı yüzeylere Blinn-Phong parlaklık vurgusu ekle
        if hasattr(self.model, "face_specular"):
            spec_mask = self.model.face_specular[visible_indices]
            if np.any(spec_mask):
                spec_pow = (np.clip(n_cam[spec_mask] @ _HALF_VEC, 0.0, 1.0) ** 14) * 52.0
                shaded[spec_mask] += spec_pow[:, np.newaxis]

        return np.clip(shaded, 0, 255).astype(np.uint8)

    def _draw_item_badge(self, frame, show_lock_badge=False, room=None, is_hovered=False):
        """Eşyanın üst kenarına öncelik sırasına göre kilit, engel, çarpışma, ölçü veya isim rozeti çizer."""
        y1 = self.bounding_box[1]
        if self.is_locked and (show_lock_badge or self.is_grabbed):
            self._draw_badge_box(
                frame, self.pos[0], y1, "KİLİTLİ", 0.34, 1,
                bg_col=(30, 52, 82), text_col=(130, 220, 255), border_col=(80, 185, 255),
            )
        elif self.obstruction_warning:
            self._draw_badge_box(
                frame, self.pos[0], y1, self.obstruction_warning, 0.36, 2,
                bg_col=(15, 65, 165), text_col=(255, 255, 255), border_col=(40, 160, 255), pad_x=6, pad_y=4,
            )
        elif self.is_grabbed:
            if self.is_colliding:
                self._draw_badge_box(
                    frame, self.pos[0], y1, "ÇARPIŞMA UYARISI!", 0.38, 2,
                    bg_col=(20, 25, 160), text_col=(255, 255, 255), border_col=(60, 80, 255), pad_x=6, pad_y=4,
                )
            elif self.elevation_px > 5.0 and self.is_tabletop_item and not self.is_wall_item:
                self._draw_badge_box(
                    frame, self.pos[0], y1, "ÜST YÜZEYDE", 0.34, 1,
                    bg_col=(20, 55, 35), text_col=(120, 255, 180),
                )
            else:
                w_cm, d_cm, h_cm = self.get_metric_dimensions_cm(room)
                self._draw_badge_box(
                    frame, self.pos[0], y1, f"{w_cm}x{d_cm}x{h_cm} cm", 0.33, 1,
                    bg_col=(20, 28, 38), text_col=(170, 240, 255), border_col=(0, 210, 240),
                )
        elif is_hovered:
            self._draw_badge_box(
                frame, self.pos[0], y1, self.name, 0.33, 1,
                bg_col=(22, 36, 40), text_col=(170, 255, 225), border_col=(140, 230, 60),
            )

    @staticmethod
    def _draw_badge_box(frame, center_x, top_y, text, font_scale, thickness, bg_col, text_col, border_col=None, pad_x=5, pad_y=3):
        """Ekran sınırlarına taşmadan ortalanmış tek satırlık durum etiketi kutusu çizer."""
        w = frame.shape[1]
        (tw, th), _ = get_text_size(text, font_scale, thickness)
        tx = max(6, min(w - tw - 10, int(center_x) - tw // 2))
        ty = max(65, top_y - 8)
        cv2.rectangle(frame, (tx - pad_x, ty - th - pad_y), (tx + tw + pad_x, ty + pad_y), bg_col, -1)
        if border_col is not None:
            cv2.rectangle(frame, (tx - pad_x, ty - th - pad_y), (tx + tw + pad_x, ty + pad_y), border_col, 1, cv2.LINE_AA)
        put_text(frame, text, (tx, ty), font_scale, text_col, thickness)

    def render(self, frame, draw_wireframe=False, show_lock_badge=False, room=None, draw_badges=True, transform=None, is_hovered=False):
        """Tek bir 3B mobilya modelini arka yüz eleme ve stüdyo aydınlatması ile kare üzerine çizer."""
        if len(self.model.vertices) == 0 or len(self.model.faces) == 0:
            return

        if transform is None:
            transform = self._compute_frame_transform(frame.shape)
        R, Ry, Rx, cos_x, _, _, screen_pts = transform

        rot_normals_room = self.model.face_normals @ Ry.T
        rot_normals_cam = rot_normals_room @ Rx.T

        # Arka yüz eleme (backface culling): kameraya bakan yüzeyleri (-0.08 toleransla) seç
        visible_mask = rot_normals_cam[:, 2] >= -0.08
        visible_indices = np.nonzero(visible_mask)[0]
        if len(visible_indices) == 0:
            visible_indices = np.arange(len(self.model.faces))

        # Ressam algoritması (painter's algorithm): yüzeyleri kamera derinliğine göre arkadan öne sırala
        face_depths = (self.model.face_centroids @ R[2, :]) + 0.015 * self.model.face_normals[:, 1]
        vis_depths = face_depths[visible_indices]
        sorted_vis = visible_indices[np.argsort(vis_depths)]

        self._compute_footprint(R, cos_x)
        shaded_colors = self._shade_visible_faces(rot_normals_room, rot_normals_cam, sorted_vis)

        draw_edges = draw_wireframe or self.is_grabbed or is_hovered
        if self.is_grabbed and self.is_colliding:
            wire_color = (40, 60, 255)
        elif self.is_grabbed:
            wire_color = (0, 255, 255)
        elif is_hovered:
            wire_color = (180, 235, 60)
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
            self._draw_item_badge(frame, show_lock_badge=show_lock_badge, room=room, is_hovered=is_hovered)
