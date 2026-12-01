"""Canlı kamera zemini kalibrasyonu ve çizimi."""

import math
import cv2
import numpy as np
from src.text_renderer import put_text

class RoomCamera:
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

    def decorate_ar_camera_frame(self, raw_frame, show_stamp=True):
        """
        Canlı web kamerası görüntüsü üzerine perspektif uyumlu 3B AR zemin ızgarasını ve
        oda sınırlarını bindirir; `[` ve `]` tuşlarıyla eğim/yükseklik kalibrasyonunu destekler.
        """
        canvas = raw_frame.copy()
        h, w = canvas.shape[:2]
        overlay = canvas.copy()

        if self._ar_H is not None:
            p_anchor = self._draw_calibrated_grid(overlay, w, h)
        else:
            p_anchor = self._draw_projected_grid(overlay)

        cv2.drawMarker(overlay, tuple(p_anchor), (0, 255, 180), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)

        if show_stamp:
            self._draw_ar_stamp(canvas, h)
        return canvas

    def _draw_calibrated_grid(self, overlay, w, h):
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
        return prj_uv(0.0, 0.0)

    def _draw_projected_grid(self, overlay):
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

        return prj([[0, 0, 0]])[0]

    def _draw_ar_stamp(self, canvas, h):
        size_info = self.current_size
        if self._ar_H is not None:
            stamp = f"CANLI AR KAMERA (4-NOKTA HOMOGRAFİ AKTİF): {size_info['name']}"
        else:
            stamp = f"CANLI AR KAMERA MODU: {size_info['name']}  |  Eğim: {int(self.ar_pitch)}° | Yükseklik: {int(self.ar_cy_offset)}px"
        put_text(canvas, stamp, (24, h - 18), 0.40, (0, 240, 255), 1)
