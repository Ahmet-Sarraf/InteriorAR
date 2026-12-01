"""Stüdyo çizim sırası ve ekran üstü katmanları."""

import time
import cv2
import numpy as np
from src.furniture import render_scene_items
from src.image_processing import detect_architectural_lines, draw_hough_edge_overlay, estimate_ambient_lighting
from src.physics import update_scene_physics
from src.ui import UIOverlay

class StudioRender:
    def render(self, display_frame, raw_frame, proc_frame, tracker, hands, fps):
        self._render_ar_lighting(display_frame, raw_frame)
        self._expire_status()
        self._render_scene(display_frame)
        self._render_calibration_points(display_frame)
        self._render_editor_controls(display_frame)
        self._render_hud(display_frame, fps)
        self._render_camera_feedback(display_frame, proc_frame, tracker, hands)
        self._render_cursor(display_frame)

    def _render_ar_lighting(self, display_frame, raw_frame):
        if self.ar_camera_mode and self.has_camera:
            g_now, t_now, _ = estimate_ambient_lighting(raw_frame)
            self.ar_ambient_gain = 0.85 * self.ar_ambient_gain + 0.15 * g_now
            self.ar_ambient_tint = tuple(
                0.85 * self.ar_ambient_tint[i] + 0.15 * t_now[i] for i in range(3)
            )
            if self.ar_edge_overlay:
                h_lines, _ = detect_architectural_lines(raw_frame)
                draw_hough_edge_overlay(display_frame, h_lines)

    def _expire_status(self):
        if self.status_type in ("SUCCESS", "WARNING") and time.time() - self.status_timer > 3.5:
            msg = (
                "SAĞ EL: İmleç/Tut/Taşı | SOL EL (Çimdik Basılı Tut): Yukarı/Aşağı Boyut, Sağa/Sola 360° Yön"
                if self.has_camera
                else "FARE MODU: Sol Tık (Tut/Taşı), Sağ Tık (Menü), Tekerlek (Boyut), R (Döndür), D (Çekmece)"
            )
            self.set_status(msg, "INFO")

    def _render_scene(self, display_frame):
        update_scene_physics(
            self.scene_items, room=self.room, top_down_mode=self.top_down_mode, ar_camera_mode=self.ar_camera_mode
        )

        UIOverlay.draw_architectural_zones(
            display_frame, self.room, self.scene_items, top_down_mode=self.top_down_mode, ar_camera_mode=self.ar_camera_mode
        )
        if self.active_guides:
            UIOverlay.draw_alignment_guides(display_frame, self.active_guides)

        for it in self.scene_items:
            it.is_grabbed = (self.held_item == it) or (self.is_scaling_mode and self.target_scale_item == it)
        render_scene_items(
            display_frame,
            self.scene_items,
            top_down_mode=self.top_down_mode,
            target_pitch=self._active_pitch(),
            room_yaw=self.room.camera_yaw,
            hovered_item=self.hovered_scene_item,
            active_item=self.active_menu_item,
            room=self.room,
            ambient_gain=(self.ar_ambient_gain if self.ar_camera_mode else 1.0),
            ambient_tint=(self.ar_ambient_tint if self.ar_camera_mode else (1.0, 1.0, 1.0)),
            ar_camera_mode=self.ar_camera_mode,
        )

    def _render_calibration_points(self, display_frame):
        if self.ar_camera_mode and self.ar_picking_homography and self.ar_pick_points:
            for px_i, py_i in self.ar_pick_points:
                cv2.circle(display_frame, (px_i, py_i), 7, (0, 255, 180), -1, lineType=cv2.LINE_AA)
                cv2.circle(display_frame, (px_i, py_i), 11, (255, 255, 255), 1, lineType=cv2.LINE_AA)
            if len(self.ar_pick_points) >= 2:
                cv2.polylines(display_frame, [np.array(self.ar_pick_points, dtype=np.int32)], False, (0, 255, 180), 2, cv2.LINE_AA)

    def _render_editor_controls(self, display_frame):
        if self.menu_open and self.active_menu_item and self.active_menu_item in self.scene_items:
            menu_anchor = (
                self.active_menu_item.pos[0],
                self.active_menu_item.pos[1] - (self.active_menu_item.elevation_px if (self.active_menu_item.is_wall_item and not self.top_down_mode) else 0.0),
            )
            self.active_menu_buttons = UIOverlay.draw_palette_menu(
                display_frame, menu_anchor, is_locked=self.active_menu_item.is_locked, is_wall_item=self.active_menu_item.is_wall_item
            )

        is_trash_hovered = self.trash_can.contains_point(self.cursor_pos) if self.held_item is not None else False
        self.trash_can.draw(display_frame, is_holding=(self.held_item is not None), is_hovered=is_trash_hovered)
        self.drawer.draw(display_frame, cursor_pos=self.cursor_pos)

        if self.left_ctrl_pt is not None and self.target_scale_item is not None and not self.drawer.is_open:
            UIOverlay.draw_left_hand_controller(
                display_frame,
                self.left_ctrl_pt,
                is_active=self.is_scaling_mode,
                item_pos=self.target_scale_item.pos,
                scale_val=self.target_scale_item.scale,
                rot_y=self.target_scale_item.rotation_y,
                item_name=self.target_scale_item.name,
                active_axis=self.left_active_axis,
                anchor_pt=self.left_anchor_visual_pt,
            )

    def _render_hud(self, display_frame, fps):
        UIOverlay.draw_hud(display_frame, fps, self.current_mode)
        UIOverlay.draw_status_banner(display_frame, self.status_message, status_type=self.status_type)
        self.toolbar_buttons, self.hovered_toolbar_btn = UIOverlay.draw_top_toolbar(
            display_frame,
            self.top_down_mode,
            cursor_pos=self.cursor_pos,
            active_preset=self.active_preset,
            can_undo=bool(self.history.undo_stack),
            can_redo=bool(self.history.redo_stack),
            room=self.room,
            ar_camera_mode=self.ar_camera_mode,
            active_slot=self.history.active_slot,
            show_pip_camera=(self.show_pip_camera and self.has_camera),
        )

        if self.ar_camera_mode and not self.drawer.is_open:
            self.ar_cal_buttons, _ = UIOverlay.draw_ar_calibration_bar(
                display_frame,
                self.room,
                cursor_pos=self.cursor_pos,
                edge_overlay=self.ar_edge_overlay,
                picking_homography=self.ar_picking_homography,
            )
        else:
            self.ar_cal_buttons = []

        UIOverlay.draw_room_summary_badge(display_frame, self.scene_items, self.room, drawer_open=self.drawer.is_open)

    def _render_camera_feedback(self, display_frame, proc_frame, tracker, hands):
        w = display_frame.shape[1]
        if self.has_camera and tracker is not None:
            if self.show_pip_camera and not self.ar_camera_mode:
                pip_view = proc_frame.copy()
                tracker.draw_landmarks(pip_view, hands=hands)
                UIOverlay.draw_pip_camera(display_frame, pip_view, pos=(w - 195, 52), size=(180, 115), clahe_active=self.clahe_applied)
            elif self.ar_camera_mode and self.show_pip_camera:
                tracker.draw_landmarks(display_frame, hands=hands)

    def _render_cursor(self, display_frame):
        if self.cursor_pos is not None:
            holding_name = self.held_item.name if self.held_item is not None else None
            self.cursor.draw(display_frame, state=self.cursor_state, progress=self.dwell_progress, holding_item_name=holding_name)
