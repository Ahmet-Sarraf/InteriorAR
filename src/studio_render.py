"""
3B Stüdyo Çizim (Render) Modülü
Oda fiziği, 3B mobilyalar, düzenleme araçları, HUD, canlı kamera önizlemesi (PiP)
ve hava faresi imlecini alttan üste doğru katman sırasıyla tuvale çizer.
"""

import time
import cv2
from src.furniture import render_scene_items
from src.physics import update_scene_physics
from src.ui import UIOverlay


class StudioRender:
    """StudioController için katmanlı sahne ve arayüz çizim karışım sınıfı."""

    def render(self, display_frame, proc_frame, tracker, hands, fps):
        """Kareyi alttan üste (sahne -> kontroller -> HUD -> PiP kamera -> imleç) katman sırasıyla çizer."""
        self._expire_status()
        self._render_scene(display_frame)
        self._render_editor_controls(display_frame)
        self._render_hud(display_frame, fps)
        self._render_camera_feedback(display_frame, proc_frame, tracker, hands)
        self._render_cursor(display_frame)

    def _expire_status(self):
        """Geçici başarı/uyarı bildirimlerini 3.5 sn sonra varsayılan kullanım ipucuna döndürür."""
        if self.is_input_locked:
            return
        if self.status_type in ("SUCCESS", "WARNING") and time.time() - self.status_timer > 3.5:
            prefix = f"{self.package_name} • {self.room.preset['title']} | " if self.package_name else ""
            self.set_status(
                f"{prefix}SAĞ EL: İmleç/Tut/Taşı | SOL EL: Boyut & 360° Yön | YUMRUK (2 sn): Kilit | Çıkış: Sol altta 2 sn",
                "INFO",
            )

    def _render_scene(self, display_frame):
        """Sahne fiziğini günceller, mimari bölgeleri/hizalama çizgilerini ve tüm 3B mobilyaları çizer."""
        update_scene_physics(self.scene_items, room=self.room)
        UIOverlay.draw_architectural_zones(display_frame, self.room, self.scene_items)
        if self.active_guides:
            UIOverlay.draw_alignment_guides(display_frame, self.active_guides)

        for it in self.scene_items:
            it.is_grabbed = (self.held_item == it) or (self.is_scaling_mode and self.target_scale_item == it)
        render_scene_items(
            display_frame,
            self.scene_items,
            hovered_item=self.hovered_scene_item,
            active_item=self.active_menu_item,
            room=self.room,
        )

    def _render_editor_controls(self, display_frame):
        """Ayar paleti, çöp kutusu, oda çıkış düğmesi, mobilya çekmecesi ve sol el kontrol göstergesini çizer."""
        if self.menu_open and self.active_menu_item and self.active_menu_item in self.scene_items:
            menu_anchor = (
                self.active_menu_item.pos[0],
                self.active_menu_item.pos[1] - (self.active_menu_item.elevation_px if self.active_menu_item.is_wall_item else 0.0),
            )
            self.active_menu_buttons = UIOverlay.draw_palette_menu(
                display_frame,
                menu_anchor,
                is_locked=self.active_menu_item.is_locked,
                is_wall_item=self.active_menu_item.is_wall_item,
            )

        is_trash_hovered = self.trash_can.contains_point(self.cursor_pos) if self.held_item is not None else False
        self.trash_can.draw(display_frame, is_holding=(self.held_item is not None), is_hovered=is_trash_hovered)
        if not self.drawer.is_open and self.held_item is None:
            UIOverlay.draw_exit_room_button(
                display_frame,
                self.exit_button_bbox,
                is_hovered=self.exit_hovered,
                progress=self.exit_dwell_progress,
                dwell_seconds=self.exit_dwell_timer.target_time,
            )
        self.drawer.draw(display_frame, cursor_pos=self.cursor_pos)

        if self.left_ctrl_pt is not None and self.target_scale_item is not None and not self.drawer.is_open:
            target_vis_pos = (
                float(self.target_scale_item.pos[0]),
                float(self.target_scale_item.pos[1]) - float(self.target_scale_item.elevation_px),
            )
            UIOverlay.draw_left_hand_controller(
                display_frame,
                self.left_ctrl_pt,
                is_active=self.is_scaling_mode,
                item_pos=target_vis_pos,
                scale_val=self.target_scale_item.scale,
                rot_y=self.target_scale_item.rotation_y,
                item_name=self.target_scale_item.name,
                active_axis=self.left_active_axis,
                anchor_pt=self.left_anchor_visual_pt,
            )

    def _render_hud(self, display_frame, fps):
        """FPS/mod göstergesini, alt durum bandını, üst araç çubuğunu ve oda özet rozetini çizer."""
        UIOverlay.draw_hud(display_frame, fps, self.current_mode)
        UIOverlay.draw_status_banner(display_frame, self.status_message, status_type=self.status_type)
        self.toolbar_buttons, self.hovered_toolbar_btn = UIOverlay.draw_top_toolbar(
            display_frame,
            cursor_pos=self.cursor_pos,
            can_undo=bool(self.history.undo_stack),
            can_redo=bool(self.history.redo_stack),
            show_pip_camera=True,
        )
        UIOverlay.draw_room_summary_badge(display_frame, self.scene_items, self.room, drawer_open=self.drawer.is_open)
        UIOverlay.draw_fist_lock_overlay(
            display_frame,
            is_locked=self.is_input_locked,
            progress=self.fist_lock_progress,
            hold_seconds=self.fist_lock_timer.hold_time,
        )
        if not self.is_input_locked and self.clone_gesture_progress > 0.0 and self.clone_gesture_target is not None:
            UIOverlay.draw_clone_gesture_overlay(
                display_frame,
                item_name=self.clone_gesture_target.name,
                progress=self.clone_gesture_progress,
            )

    def _render_camera_feedback(self, display_frame, proc_frame, tracker, hands):
        """Sağ üst köşeye iskelet çizimli canlı kamera önizleme penceresini (PiP) yerleştirir."""
        w = display_frame.shape[1]
        if tracker is not None and proc_frame is not None:
            pip_view = cv2.resize(proc_frame, (360, 230), interpolation=cv2.INTER_LINEAR)
            tracker.draw_landmarks(pip_view, hands=hands, source_shape=display_frame.shape[:2])
            UIOverlay.draw_pip_camera(
                display_frame,
                pip_view,
                pos=(w - 194, 48),
                size=(176, 108),
                clahe_active=self.clahe_applied,
                locked=self.is_input_locked,
            )

    def _render_cursor(self, display_frame):
        """En üst katman olarak sağ el hava faresi imlecini ve bekleme ilerleme halkasını çizer."""
        if self.cursor_pos is not None:
            holding_name = self.held_item.name if self.held_item is not None else None
            self.cursor.draw(display_frame, state=self.cursor_state, progress=self.dwell_progress, holding_item_name=holding_name)
