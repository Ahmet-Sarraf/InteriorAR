"""
Stüdyo Kontrolcüsü Modülü
Uygulama durumunu, sahne eylemlerini (araç çubuğu, palet, şablonlar, Undo/Redo, Canlı AR),
iki elli hava faresi / fiziksel fare girdi yönlendirmesini, çizim hattını ve klavye kısayollarını yönetir.
"""

import os
import time
import cv2
import numpy as np

from src.cursor import AirCursor
from src.drawer import FurnitureDrawer
from src.furniture import FurnitureItem, render_scene_items
from src.gesture import DwellTimer
from src.image_processing import detect_architectural_lines, draw_hough_edge_overlay, estimate_ambient_lighting
from src.physics import (
    compute_left_hand_anchor_transform,
    compute_smart_alignment,
    sort_scene_for_depth,
    update_scene_physics,
)
from src.room import VirtualRoom
from src.templates import RoomTemplates, SceneHistory
from src.trash import TrashCan
from src.ui import UIOverlay

_TURKISH_SEARCH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")


class StudioController:
    """InteriorAR Studio sahne durumunu, etkileşimlerini ve çizim akışını yöneten ana sınıf."""

    def __init__(self, base_dir, has_camera=False):
        self.base_dir = base_dir
        self.assets_dir = os.path.join(base_dir, "assets")
        self.models_dir = os.path.join(self.assets_dir, "models")
        self.has_camera = bool(has_camera)

        self.history = SceneHistory(base_dir=base_dir, max_steps=30)
        self.room = VirtualRoom()
        self.cursor = AirCursor()
        self.drawer = FurnitureDrawer(assets_dir=self.assets_dir, screen_w=1280, screen_h=720)
        self.trash_can = TrashCan(center=(170, 642))

        self.scene_items = [
            FurnitureItem(
                "Modern Berjer",
                os.path.join(self.models_dir, "chairModernCushion.obj"),
                initial_pos=(640, 440),
                initial_scale=135.0,
            )
        ]
        self.active_menu_item = self.scene_items[0]
        self.active_preset = None

        # Bekleme süresi (dwell) zamanlayıcıları (Hava Faresi)
        self.item_dwell_timer = DwellTimer(target_time=1.8, max_drift_px=45)
        self.card_dwell_timer = DwellTimer(target_time=2.0, max_drift_px=36)
        self.drawer_nav_dwell_timer = DwellTimer(target_time=0.80, max_drift_px=28)
        self.menu_dwell_timer = DwellTimer(target_time=0.80, max_drift_px=32)
        self.toolbar_dwell_timer = DwellTimer(target_time=0.85, max_drift_px=30)
        self.ar_cal_dwell_timer = DwellTimer(target_time=0.70, max_drift_px=28)
        self.trash_dwell_timer = DwellTimer(target_time=0.85, max_drift_px=45)

        # İmleç ve tutma durumu
        self.held_item = None
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.grabbed_via_pinch = False
        self.was_pinching_prev = False
        self.dropped_cooldowns = {}
        self.grabbed_at_time = 0.0
        self._held_spawned_fresh = False
        self._last_valid_hold_pos = None
        self._last_wheel_undo_time = 0.0
        self._last_wheel_undo_item = None

        # Menüler ve arayüz önbellekleri
        self.menu_open = False
        self.active_menu_buttons = []
        self.active_guides = []
        self.toolbar_buttons = []
        self.hovered_toolbar_btn = None
        self.ar_cal_buttons = []
        self.hovered_ar_btn = None
        self.hovered_scene_item = None

        # Görünüm ve Canlı AR durumu
        self.top_down_mode = False
        self.ar_camera_mode = False
        self.show_pip_camera = self.has_camera
        self.clahe_mode = "AUTO"
        self.clahe_applied = False
        self.ar_edge_overlay = False
        self.ar_picking_homography = False
        self.ar_pick_points = []
        self.ar_ambient_gain = 1.0
        self.ar_ambient_tint = (1.0, 1.0, 1.0)

        # Durum mesaj bandı
        if self.has_camera:
            self.status_message = "Hoş Geldiniz! ZEMİN (O), DUVAR (U), BOYUT (B) veya CANLI AR (A) ile mekanı özelleştirin."
        else:
            self.status_message = "FARE MODU AKTİF: Sol Tık (Tut/Taşı), Sağ Tık (Menü), Tekerlek (Boyut), D (Çekmece)."
        self.status_type = "INFO"
        self.status_timer = time.time()

        # Sol el kontrolcü durumu (Çimdik Basılı Tut-Sürükle + Çapa Kilidi)
        self.left_ctrl_pt = None
        self.left_drive_pt = None
        self.left_anchor_drive_pt = None
        self.left_anchor_visual_pt = None
        self.left_start_scale = 135.0
        self.left_start_rot = 215.0
        self.left_release_grace_since = 0.0
        self.left_pinch_streak = 0
        self.left_rearm_until = 0.0
        self._prev_left_drive_y = None
        self.was_left_pinching_prev = False
        self.left_locked_item = None
        self.left_active_axis = None
        self.is_scaling_mode = False
        self.scaling_cooldown_until = 0.0
        self.target_scale_item = None

        # Kare bazlı geçici imleç durumu
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.cursor_pos = None
        self.current_mode = "3B STÜDYO"

    # ------------------------------------------------------------------
    # Ortak yardımcılar
    # ------------------------------------------------------------------
    def set_status(self, message, status_type="INFO"):
        self.status_message = message
        self.status_type = status_type
        self.status_timer = time.time()

    def push_undo(self):
        self.history.push_undo(
            self.scene_items,
            room=self.room,
            top_down_mode=self.top_down_mode,
            ar_camera_mode=self.ar_camera_mode,
        )

    def _active_pitch(self):
        return self.room.ar_pitch if self.ar_camera_mode else 16.0

    def _find_hit_item(self, pt):
        if pt is None:
            return None
        for it in reversed(sort_scene_for_depth(self.scene_items)):
            if it.contains_point(pt):
                return it
        return None

    def _find_hovered_menu_btn(self, pt):
        if pt is None or not (self.menu_open and self.active_menu_item and self.active_menu_item in self.scene_items):
            return None
        for btn in self.active_menu_buttons:
            bx1, by1, bx2, by2 = btn["bbox"]
            if bx1 <= pt[0] <= bx2 and by1 <= pt[1] <= by2:
                return btn
        return None

    def _reset_all_dwell_timers(self):
        self.item_dwell_timer.reset()
        self.card_dwell_timer.reset()
        self.drawer_nav_dwell_timer.reset()
        self.menu_dwell_timer.reset()
        self.toolbar_dwell_timer.reset()
        self.ar_cal_dwell_timer.reset()
        self.trash_dwell_timer.reset()

    def _capture_room_uvs(self, top_down, ar_mode, w=1280, h=720):
        pitch = self.room.ar_pitch if ar_mode else 16.0
        return [
            self.room.screen_to_room_uv(
                it.pos[0],
                it.pos[1] + it.get_ground_offset_y(top_down_mode=top_down, pitch_deg=pitch),
                top_down_mode=top_down,
                w=w,
                h=h,
                ar_camera_mode=ar_mode,
            )
            for it in self.scene_items
        ]

    def _apply_room_uvs(self, uv_list, top_down, ar_mode, w=1280, h=720, clamp_uv=False, scale_ratio=1.0):
        pitch = self.room.ar_pitch if ar_mode else 16.0
        for it, (u, v) in zip(self.scene_items, uv_list):
            if scale_ratio != 1.0:
                it.scale = max(45.0, min(350.0, it.scale * scale_ratio))
                if it.is_wall_item or it.is_ceiling_item:
                    it.elevation_px = float(it.elevation_px) * scale_ratio
            if clamp_uv:
                lim = 0.49 if getattr(it, "is_wall_item", False) else 0.46
                u = max(-lim, min(lim, u))
                v = max(-lim, min(lim, v))
            nx, ny = self.room.room_uv_to_screen(u, v, top_down_mode=top_down, w=w, h=h, ar_camera_mode=ar_mode)
            it.pos[0] = float(nx)
            it.pos[1] = float(ny - it.get_ground_offset_y(top_down_mode=top_down, pitch_deg=pitch))

    def _clear_hold_and_cooldowns(self):
        self.held_item = None
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = False
        self._last_valid_hold_pos = None
        self.dropped_cooldowns.clear()

    def clone_and_hold(self, source_item, offset=(45, 25), cursor_pt=None, msg_suffix="Bırakmak için çimdik yapın (veya SPACE)."):
        if source_item is None or source_item not in self.scene_items:
            return
        self.push_undo()
        cloned = source_item.clone(offset=offset)
        if cursor_pt is not None:
            cloned.pos[0] = float(cursor_pt[0])
            cloned.pos[1] = float(cursor_pt[1])
        self.scene_items.append(cloned)
        self.held_item = cloned
        self.active_menu_item = cloned
        self.grabbed_at_time = time.time()
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = True
        self._last_valid_hold_pos = (float(cloned.pos[0]), float(cloned.pos[1]))
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.menu_open = False
        self.set_status(f"KOPYALANDI: {cloned.name} çoğaltıldı - {msg_suffix}", "HOLDING")

    # ------------------------------------------------------------------
    # Sahne eylemleri (Araç Çubuğu, Palet, AR Kalibrasyonu, Katalog Ekleme)
    # ------------------------------------------------------------------
    def adjust_ar_calibration(self, d_pitch=0.0, d_cy=0.0, reset=False, w=1280, h=720):
        uv_pts = self._capture_room_uvs(False, True, w=w, h=h)
        if reset:
            self.room.ar_pitch = 16.0
            self.room.ar_cy_offset = 0.0
            self.room.clear_ar_homography()
        else:
            self.room.adjust_ar_calibration(d_pitch=d_pitch, d_cy=d_cy)
        self._apply_room_uvs(uv_pts, False, True, w=w, h=h)
        self.set_status(
            f"AR KALİBRASYON: Eğim {int(self.room.ar_pitch)}° | Yükseklik {int(self.room.ar_cy_offset)}px",
            "INFO",
        )

    def release_held_item(self, allow_trash=True, cursor_pt=None):
        if self.held_item is None:
            return
        if allow_trash and self.trash_can.contains_point(cursor_pt):
            if self._held_spawned_fresh:
                if self._last_valid_hold_pos is not None:
                    self.held_item.pos[0], self.held_item.pos[1] = self._last_valid_hold_pos
                self.push_undo()
            deleted_name = self.held_item.name
            self.dropped_cooldowns.pop(self.held_item, None)
            if self.held_item in self.scene_items:
                self.scene_items.remove(self.held_item)
            if self.active_menu_item == self.held_item:
                self.active_menu_item = self.scene_items[-1] if self.scene_items else None
                self.menu_open = False
            self.set_status(f"SİLİNDİ: {deleted_name} çöp kutusuna atıldı (Z ile geri alabilirsiniz).", "SUCCESS")
        else:
            self.dropped_cooldowns[self.held_item] = time.time()
            self.set_status(f"YERLEŞTİRİLDİ: {self.held_item.name} odaya sabitlendi.", "SUCCESS")
        self.held_item = None
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = False
        self._last_valid_hold_pos = None
        self.trash_dwell_timer.reset()

    def apply_palette_button(self, btn_info, cursor_pt=None):
        if self.active_menu_item is None or self.active_menu_item not in self.scene_items:
            return
        item = self.active_menu_item
        action = btn_info.get("action")

        if action == "close":
            self.menu_open = False
            self.set_status("Ayar menüsü kapatıldı.", "INFO")
            self.menu_dwell_timer.reset()
            return
        if action == "toggle_lock":
            self.push_undo()
            item.is_locked = not item.is_locked
            state_lbl = "KİLİTLENDİ" if item.is_locked else "KİLİDİ AÇILDI"
            self.set_status(f"{item.name} {state_lbl}.", "SUCCESS")
            self.menu_dwell_timer.reset()
            return
        if action == "duplicate":
            self.clone_and_hold(item, offset=(30, 20), cursor_pt=cursor_pt, msg_suffix="İstediğiniz yere bırakın.")
            self.menu_dwell_timer.reset()
            return

        if item.is_locked:
            self.set_status(f"KİLİTLİ: {item.name} değiştirilmeden önce kilidini açın.", "WARNING")
            self.menu_dwell_timer.reset()
            return

        if action == "reset_color":
            self.push_undo()
            item.custom_color = None
            self.set_status(f"ORİJİNAL RENK: {item.name} varsayılan dokusuna döndü.", "INFO")
        elif action == "rotate":
            self.push_undo()
            item.update_transform(delta_rot=45)
            self.set_status(f"{item.name} 45° döndürüldü.", "INFO")
        elif action == "toggle_wall":
            self.push_undo()
            item.is_wall_item = not item.is_wall_item
            item._auto_wall_mounted = False
            if item.is_wall_item:
                if not self.top_down_mode:
                    g_off = item.get_ground_offset_y(top_down_mode=False, pitch_deg=self._active_pitch())
                    dims = getattr(item.model, "dimensions", (0.6, 0.6, 0.3))
                    wx, wy, elev, w_rot, _, _, _, _ = self.room.screen_to_wall_mount(
                        item.pos[0],
                        item.pos[1] - max(58.0, item.elevation_px),
                        ground_offset_y=g_off,
                        item_scale=item.scale,
                        item_dims=dims,
                        ar_camera_mode=self.ar_camera_mode,
                    )
                    item.pos[0], item.pos[1] = wx, wy
                    item.elevation_px = elev
                    item.rotation_y = w_rot
                else:
                    item.elevation_px = max(58.0, item.elevation_px)
                self.set_status(f"DUVAR MODU: {item.name} artık duvara asılabilir.", "SUCCESS")
            else:
                if not item.is_ceiling_item:
                    item.elevation_px = 0.0
                self.set_status(f"ZEMİN MODU: {item.name} zemine indirildi.", "SUCCESS")
        elif action == "delete":
            self.push_undo()
            deleted_name = item.name
            self.dropped_cooldowns.pop(item, None)
            self.scene_items.remove(item)
            self.active_menu_item = self.scene_items[-1] if self.scene_items else None
            self.menu_open = False
            self.set_status(f"SİLİNDİ: {deleted_name} menüden silindi (Z ile geri alabilirsiniz).", "SUCCESS")
        else:
            self.push_undo()
            item.custom_color = btn_info["bgr"]
            self.set_status(f"Renk güncellendi: {btn_info['name']}", "INFO")

        self.menu_dwell_timer.reset()

    def trigger_toolbar_action(self, action_id, current_bg_canvas, raw_frame=None):
        h, w = current_bg_canvas.shape[:2]

        if action_id == "view_toggle":
            old_td, old_ar = self.top_down_mode, self.ar_camera_mode
            self.ar_camera_mode = False
            self.top_down_mode = not self.top_down_mode
            self.room.convert_scene_positions(
                self.scene_items, from_top_down=old_td, to_top_down=self.top_down_mode, from_ar=old_ar, to_ar=False
            )
            mode_lbl = "2B Kuşbakışı Kat Planı" if self.top_down_mode else "3B İzometrik Stüdyo"
            self.set_status(f"GÖRÜNÜM DEĞİŞTİ: {mode_lbl} (Eşya konumları korundu)", "INFO")

        elif action_id == "ar_toggle":
            if not self.has_camera:
                self.set_status("UYARI: Kamera bulunmadığı için Canlı AR modu kullanılamıyor.", "WARNING")
                return
            old_td, old_ar = self.top_down_mode, self.ar_camera_mode
            self.ar_camera_mode = not self.ar_camera_mode
            if self.ar_camera_mode:
                self.top_down_mode = False
                self.room.convert_scene_positions(
                    self.scene_items, from_top_down=old_td, to_top_down=False, from_ar=old_ar, to_ar=True
                )
                self.set_status("CANLI AR KAMERA AKTİF: Gerçek odanıza 3B mobilya yerleştirin ([ / ] ile eğim ayarı)!", "SUCCESS")
            else:
                self.room.convert_scene_positions(
                    self.scene_items, from_top_down=old_td, to_top_down=False, from_ar=old_ar, to_ar=False
                )
                self.set_status("3B SANAL STÜDYO AKTİF: Sanal mimari mekana dönüldü.", "SUCCESS")

        elif action_id == "room_floor":
            self.push_undo()
            self.set_status(f"ZEMİN DEĞİŞTİ: {self.room.cycle_floor()['name']}", "SUCCESS")

        elif action_id == "room_wall":
            self.push_undo()
            self.set_status(f"DUVAR DEĞİŞTİ: {self.room.cycle_wall()['name']}", "SUCCESS")

        elif action_id == "room_size":
            self.push_undo()
            uv_list = self._capture_room_uvs(self.top_down_mode, self.ar_camera_mode, w=w, h=h)
            old_ppm = self.room.get_px_per_meter()
            sz = self.room.cycle_size()
            ratio = self.room.get_px_per_meter() / max(1.0, old_ppm)
            self._apply_room_uvs(uv_list, self.top_down_mode, self.ar_camera_mode, w=w, h=h, scale_ratio=ratio)
            self.set_status(f"ODA BOYUTU: {sz['name']} (Mobilyalar gerçek cm ölçüsünde ölçeklendi)", "SUCCESS")

        elif action_id == "rotate_room":
            self.push_undo()
            old_td = self.top_down_mode
            self.top_down_mode = False
            uv_list = self._capture_room_uvs(old_td, self.ar_camera_mode, w=w, h=h)
            new_yaw = self.room.cycle_view_angle(1)
            self._apply_room_uvs(uv_list, False, self.ar_camera_mode, w=w, h=h)
            self.set_status(f"ODA DÖNDÜRÜLDÜ: Köşe {self.room.view_angle_idx + 1}/4 ({int(new_yaw)}°)", "INFO")

        elif action_id == "cycle_slot":
            new_slot = self.history.cycle_slot()
            self.set_status(f"KAYIT YUVASI DEĞİŞTİ: Slot {new_slot} aktif (KAYDET/YÜKLE hazır)", "INFO")

        elif action_id == "ar_pitch_down":
            self.adjust_ar_calibration(d_pitch=-2.0, w=w, h=h)
        elif action_id == "ar_pitch_up":
            self.adjust_ar_calibration(d_pitch=2.0, w=w, h=h)
        elif action_id == "ar_height_up":
            self.adjust_ar_calibration(d_cy=-12.0, w=w, h=h)
        elif action_id == "ar_height_dn":
            self.adjust_ar_calibration(d_cy=12.0, w=w, h=h)
        elif action_id == "ar_edges":
            self.ar_edge_overlay = not self.ar_edge_overlay
            self.set_status(f"CANNY + HOUGH KENAR ALGILAMA: {'AÇIK' if self.ar_edge_overlay else 'KAPALI'}", "INFO")
        elif action_id == "ar_homography":
            self.ar_picking_homography = not self.ar_picking_homography
            self.ar_pick_points = []
            if self.ar_picking_homography:
                self.set_status("4-NOKTA HOMOGRAFİ: Gerçek zeminde 4 köşe noktasına tıklayın/çimdikleyin (1/4).", "HOLDING")
            else:
                self.set_status("4-Nokta zemin seçimi iptal edildi.", "INFO")
        elif action_id == "ar_reset":
            self.ar_picking_homography = False
            self.ar_pick_points = []
            self.adjust_ar_calibration(reset=True, w=w, h=h)

        elif action_id in ("preset_salon", "preset_ofis", "preset_yatak"):
            preset_key = action_id.replace("preset_", "")
            self.push_undo()
            new_items, title = RoomTemplates.load_preset(
                preset_key,
                self.models_dir,
                top_down_mode=self.top_down_mode,
                room=self.room,
                ar_camera_mode=self.ar_camera_mode,
            )
            if new_items:
                self.scene_items = new_items
                self._clear_hold_and_cooldowns()
                self.menu_open = False
                self.active_menu_item = self.scene_items[-1]
                self.active_preset = preset_key
                self.set_status(f"ŞABLON YÜKLENDİ: {title} ({len(self.scene_items)} eşya hazır!)", "SUCCESS")

        elif action_id == "delete_item":
            target_del = self.held_item if self.held_item is not None else self.active_menu_item
            if target_del is not None and target_del in self.scene_items:
                if target_del.is_locked:
                    self.set_status(f"KİLİTLİ: {target_del.name} silinmeden önce menüden kilidi açın.", "WARNING")
                else:
                    self.push_undo()
                    deleted_name = target_del.name
                    self.dropped_cooldowns.pop(target_del, None)
                    self.scene_items.remove(target_del)
                    self.held_item = None
                    self.grabbed_via_pinch = False
                    self._held_spawned_fresh = False
                    self._last_valid_hold_pos = None
                    self.menu_open = False
                    self.active_menu_item = self.scene_items[-1] if self.scene_items else None
                    self.set_status(f"SİLİNDİ: {deleted_name} sahneden kaldırıldı (Z ile geri alabilirsiniz).", "SUCCESS")
            else:
                self.set_status("SİL: Silinecek seçili bir eşya yok.", "WARNING")

        elif action_id == "clear_room":
            if self.scene_items:
                self.push_undo()
                self.scene_items = []
                self._clear_hold_and_cooldowns()
                self.menu_open = False
                self.active_menu_item = None
                self.active_preset = None
                self.set_status("BOŞ ODA: Sahnedeki tüm eşyalar temizlendi (Z ile geri alabilirsiniz).", "INFO")

        elif action_id in ("undo", "redo"):
            fn = self.history.pop_undo if action_id == "undo" else self.history.pop_redo
            restored = fn(
                self.models_dir,
                top_down_mode=self.top_down_mode,
                room=self.room,
                current_items=self.scene_items,
                ar_camera_mode=self.ar_camera_mode,
            )
            if restored is not None:
                self.scene_items = restored
                self._clear_hold_and_cooldowns()
                self.menu_open = False
                self.active_menu_item = self.scene_items[-1] if self.scene_items else None
                msg = (
                    f"GERİ ALINDI: Önceki sahne durumuna dönüldü ({len(self.scene_items)} eşya)."
                    if action_id == "undo"
                    else f"İLERİ ALINDI: Sonraki sahne durumuna geçildi ({len(self.scene_items)} eşya)."
                )
                self.set_status(msg, "SUCCESS")
            else:
                empty_msg = "GERİ AL: Geri alınacak işlem bulunamadı." if action_id == "undo" else "İLERİ AL: İleri alınacak işlem bulunamadı."
                self.set_status(empty_msg, "WARNING")

        elif action_id == "save":
            save_path = self.history.save_to_disk(
                self.scene_items, room=self.room, top_down_mode=self.top_down_mode, ar_camera_mode=self.ar_camera_mode
            )
            rel_path = os.path.relpath(save_path, self.base_dir)
            self.set_status(
                f"KAYDEDİLDİ (Slot {self.history.active_slot}): '{rel_path}' dosyasına kaydedildi ({len(self.scene_items)} eşya).",
                "SUCCESS",
            )

        elif action_id == "load":
            loaded = self.history.load_from_disk(
                self.models_dir, top_down_mode=self.top_down_mode, room=self.room, ar_camera_mode=self.ar_camera_mode
            )
            if loaded is not None:
                self.push_undo()
                self.scene_items = loaded
                self._clear_hold_and_cooldowns()
                self.menu_open = False
                self.active_menu_item = self.scene_items[-1] if self.scene_items else None
                self.active_preset = None
                self.set_status(
                    f"YÜKLENDİ (Slot {self.history.active_slot}): Kayıtlı oda sahneye yüklendi ({len(self.scene_items)} eşya).",
                    "SUCCESS",
                )
            else:
                self.set_status(
                    f"UYARI: Slot {self.history.active_slot} için kayıtlı oda bulunamadı (Önce S ile kaydedin).",
                    "WARNING",
                )

        elif action_id == "snapshot":
            snap_bg = (
                self.room.decorate_ar_camera_frame(raw_frame, show_stamp=False)
                if (self.ar_camera_mode and self.has_camera and raw_frame is not None)
                else current_bg_canvas
            )
            snap_name = self.history.export_snapshot(
                snap_bg, self.scene_items, top_down_mode=self.top_down_mode, room=self.room, ar_camera_mode=self.ar_camera_mode
            )
            self.set_status(f"FOTOĞRAF ÇEKİLDİ: 'snapshots/{snap_name}' kaydedildi!", "SUCCESS")

        elif action_id == "export_bom":
            out_path, _, uniq_cnt, tot_cnt = self.history.export_bom(self.scene_items, room=self.room)
            rel_path = os.path.relpath(out_path, self.base_dir)
            self.set_status(f"LİSTE DIŞA AKTARILDI: '{rel_path}' ({uniq_cnt} kalem / {tot_cnt} adet)", "SUCCESS")

    def spawn_catalog_item(self, card_info, spawn_cursor, w=1280, h=720):
        self.push_undo()
        spawn_pos = self.room.clamp_position(
            spawn_cursor[0], spawn_cursor[1], top_down_mode=self.top_down_mode, w=w, h=h, ar_camera_mode=self.ar_camera_mode
        )
        new_item = FurnitureItem(
            card_info["name"],
            card_info["obj_path"],
            initial_pos=spawn_pos,
            initial_scale=card_info["scale"],
        )
        new_item.rotation_x = 89.0 if self.top_down_mode else (self.room.ar_pitch if self.ar_camera_mode else 16.0)
        self.scene_items.append(new_item)
        self.held_item = new_item
        self.grabbed_at_time = time.time()
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = True
        self._last_valid_hold_pos = (float(new_item.pos[0]), float(new_item.pos[1]))
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.card_dwell_timer.reset()
        self.drawer.close()
        self.menu_open = False
        self.active_menu_item = new_item
        self.set_status(f"ALINDI: {new_item.name} - Bırakmak için tıklayın/çimdik yapın (veya SPACE).", "HOLDING")

    # ------------------------------------------------------------------
    # Sol El ile Bağımsız Boyutlandırma ve 360° Döndürme (Basılı Tut-Sürükle)
    # ------------------------------------------------------------------
    def finish_left_hand_scaling(self):
        if not self.is_scaling_mode:
            return
        now_f = time.time()
        if self.left_locked_item is not None and self.left_locked_item in self.scene_items:
            if self.left_active_axis == "ROTATE":
                for cardinal in (35.0, 125.0, 215.0, 305.0):
                    diff = ((self.left_locked_item.rotation_y - cardinal + 180.0) % 360.0) - 180.0
                    if abs(diff) <= 5.5:
                        self.left_locked_item.rotation_y = cardinal
                        break
            deg_now = int(self.left_locked_item.rotation_y) % 360
            pct_now = int((self.left_locked_item.scale / 135.0) * 100)
            self.set_status(
                f"SOL EL SABİTLENDİ: {self.left_locked_item.name} (Ölçek: %{pct_now}, Yön: {deg_now}°) - Devam için tekrar çimdikleyin.",
                "SUCCESS",
            )

        self.is_scaling_mode = False
        self.left_locked_item = None
        self.left_active_axis = None
        self.left_anchor_drive_pt = None
        self.left_anchor_visual_pt = None
        self.left_release_grace_since = 0.0
        self.left_pinch_streak = 0
        self.left_rearm_until = now_f + 0.28
        self.scaling_cooldown_until = now_f + 0.14
        if self.held_item is not None and self.cursor.get_pos() is not None:
            cpos = self.cursor.get_pos()
            eff_y = self.held_item.pos[1] - (self.held_item.elevation_px if (self.held_item.is_wall_item and not self.top_down_mode) else 0.0)
            self.offset_x = self.held_item.pos[0] - cpos[0]
            self.offset_y = eff_y - cpos[1]

    def process_left_hand(self, left_hand, tracker, frame_h=720):
        now_t = time.time()
        if self.drawer.is_open or tracker is None:
            if self.is_scaling_mode:
                self.finish_left_hand_scaling()
            self.was_left_pinching_prev = False
            self.left_pinch_streak = 0
            self._prev_left_drive_y = None
            self.left_ctrl_pt = None
            self.left_drive_pt = None
            self.target_scale_item = self.active_menu_item
            return

        if left_hand is not None:
            left_pinch, lx_raw, ly_raw, pinch_dist = tracker.get_pinch(
                left_hand,
                threshold_px=40,
                adaptive=True,
                was_pinching=(self.was_left_pinching_prev or self.is_scaling_mode),
            )
            raw_lx, raw_ly = (lx_raw, ly_raw) if left_pinch else (left_hand[8][0], left_hand[8][1])
            palm_raw = tracker.get_stable_palm_anchor(left_hand) or (float(lx_raw), float(ly_raw))

            if self.left_ctrl_pt is None:
                self.left_ctrl_pt = (float(raw_lx), float(raw_ly))
            else:
                self.left_ctrl_pt = (
                    0.42 * float(raw_lx) + 0.58 * self.left_ctrl_pt[0],
                    0.42 * float(raw_ly) + 0.58 * self.left_ctrl_pt[1],
                )

            if self.left_drive_pt is None:
                self.left_drive_pt = (float(palm_raw[0]), float(palm_raw[1]))
                palm_vy = 0.0
            else:
                prev_y = self._prev_left_drive_y if self._prev_left_drive_y is not None else self.left_drive_pt[1]
                self.left_drive_pt = (
                    0.45 * float(palm_raw[0]) + 0.55 * self.left_drive_pt[0],
                    0.45 * float(palm_raw[1]) + 0.55 * self.left_drive_pt[1],
                )
                palm_vy = self.left_drive_pt[1] - prev_y
            self._prev_left_drive_y = self.left_drive_pt[1]

            in_rest_zone = self.left_drive_pt[1] > (float(frame_h) * 0.78)
            dropping_down = palm_vy > 5.0
            hovered_left_item = self._find_hit_item((int(self.left_ctrl_pt[0]), int(self.left_ctrl_pt[1])))

            if not self.is_scaling_mode:
                if left_pinch and (now_t >= self.left_rearm_until) and not in_rest_zone and not dropping_down:
                    self.left_pinch_streak += 1
                else:
                    self.left_pinch_streak = 0

            # 1. Ardışık 3 kare boyunca kararlı çimdik onaylandığında sürüklemeyi başlat
            if not self.is_scaling_mode and self.left_pinch_streak >= 3:
                chosen = self.held_item or hovered_left_item or self.active_menu_item
                if chosen is not None and chosen in self.scene_items:
                    if chosen.is_locked:
                        if self.left_pinch_streak == 3:
                            self.set_status(
                                f"KİLİTLİ: {chosen.name} boyut/yön kilitli (Menüden kilidi açabilirsiniz).", "WARNING"
                            )
                    else:
                        self.push_undo()
                        self.left_locked_item = chosen
                        self.active_menu_item = chosen
                        self.is_scaling_mode = True
                        self.left_anchor_drive_pt = self.left_drive_pt
                        self.left_anchor_visual_pt = self.left_ctrl_pt
                        self.left_start_scale = float(chosen.scale)
                        self.left_start_rot = float(chosen.rotation_y)
                        self.left_active_axis = None
                        self.left_release_grace_since = 0.0
                        self.left_pinch_streak = 0
                        self.set_status(
                            f"SOL EL SÜRÜKLÜYOR: {chosen.name} | Yukarı/Aşağı: Boyut, Sağ/Sol: Yön (Bırakınca Sabitlenir)",
                            "HOLDING",
                        )

            # 2. Çimdik basılı tutulduğu sürece başlangıç çapasına göre ölçek/yön güncelle
            if self.is_scaling_mode:
                is_loosening = tracker.is_pinch_loosening(left_hand, pinch_dist) if hasattr(tracker, "is_pinch_loosening") else False
                if self.left_locked_item is None or self.left_locked_item not in self.scene_items:
                    self.finish_left_hand_scaling()
                elif left_pinch and not is_loosening:
                    self.left_release_grace_since = 0.0
                    total_dx = self.left_drive_pt[0] - self.left_anchor_drive_pt[0]
                    total_dy_up = self.left_anchor_drive_pt[1] - self.left_drive_pt[1]
                    new_scale, new_rot, self.left_active_axis = compute_left_hand_anchor_transform(
                        total_dx,
                        total_dy_up,
                        self.left_start_scale,
                        self.left_start_rot,
                        active_axis=self.left_active_axis,
                    )
                    self.left_locked_item.scale = new_scale
                    self.left_locked_item.rotation_y = new_rot
                    self.target_scale_item = self.left_locked_item
                    self.current_mode = f"SOL EL AKTİF: {self.left_locked_item.name} (Bırakınca Sabitlenir)"
                else:
                    # Parmaklar gevşemeye/açılmaya başladığında boyutu dondur; 0.08 sn sonra temizce sabitle
                    if self.left_release_grace_since == 0.0:
                        self.left_release_grace_since = now_t
                    elif (not left_pinch and now_t - self.left_release_grace_since >= 0.08) or (now_t - self.left_release_grace_since >= 0.16):
                        self.finish_left_hand_scaling()
                    if self.is_scaling_mode and self.left_locked_item is not None:
                        self.target_scale_item = self.left_locked_item
            else:
                self.target_scale_item = self.held_item or hovered_left_item or self.active_menu_item

            self.was_left_pinching_prev = left_pinch
        else:
            self.left_pinch_streak = 0
            self._prev_left_drive_y = None
            # El kadraj kenarında 1-2 kare kaybolursa hemen kesme; devam ederse sabitle
            if self.is_scaling_mode:
                if self.left_release_grace_since == 0.0:
                    self.left_release_grace_since = now_t
                elif now_t - self.left_release_grace_since >= 0.16:
                    self.finish_left_hand_scaling()
            if not self.is_scaling_mode:
                self.was_left_pinching_prev = False
                self.left_ctrl_pt = None
                self.left_drive_pt = None
                self.left_active_axis = None
                self.target_scale_item = self.active_menu_item

    # ------------------------------------------------------------------
    # Sağ El Hava Faresi / Fiziksel Fare İmleç Yönlendirme
    # ------------------------------------------------------------------
    def _handle_drawer_dwell(self):
        hovered_card = self.drawer.get_hovered_card(self.cursor_pos)
        if hovered_card:
            self.drawer_nav_dwell_timer.reset()
            self.cursor_state = "DWELL"
            c_prog, c_trig = self.card_dwell_timer.update(self.cursor_pos, hovered_card["name"])
            self.dwell_progress = c_prog
            self.current_mode = f"MOBİLYA SEÇİLİYOR (%{int(c_prog * 100)})"
            if c_trig:
                self.spawn_catalog_item(hovered_card, self.cursor_pos)
            return

        self.card_dwell_timer.reset()
        nav_or_cat = self.drawer.check_category_click(self.cursor_pos)
        if nav_or_cat in ("PAGE_PREV", "PAGE_NEXT", "SEARCH_CLEAR"):
            self.cursor_state = "DWELL"
            n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, nav_or_cat)
            self.dwell_progress = n_prog
            if n_trig:
                if nav_or_cat == "PAGE_PREV":
                    self.drawer.page_prev()
                elif nav_or_cat == "PAGE_NEXT":
                    self.drawer.page_next()
                else:
                    self.drawer.clear_search()
                self.drawer_nav_dwell_timer.reset()
        elif nav_or_cat == "SEARCH_BOX":
            self.drawer_nav_dwell_timer.reset()
        elif nav_or_cat and nav_or_cat != self.drawer.active_category:
            self.cursor_state = "DWELL"
            n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, f"CAT:{nav_or_cat}")
            self.dwell_progress = n_prog
            if n_trig:
                self.drawer.set_category(nav_or_cat)
                self.set_status(f"Kategori Değişti: {nav_or_cat} ({len(self.drawer.filtered_items)} Eşya)", "INFO")
                self.drawer_nav_dwell_timer.reset()
        elif self.drawer.check_tab_click(self.cursor_pos):
            self.cursor_state = "DWELL"
            n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, "DRAWER_TAB_CLOSE")
            self.dwell_progress = n_prog
            if n_trig:
                self.drawer.close()
                self.set_status("Çekmece Kapatıldı", "INFO")
                self.drawer_nav_dwell_timer.reset()
        else:
            self.drawer_nav_dwell_timer.reset()

    def _handle_primary_click(self, base_bg, w, h):
        hovered_menu_btn = self._find_hovered_menu_btn(self.cursor_pos)
        if hovered_menu_btn is not None and self.held_item is None and not self.drawer.is_open:
            self.apply_palette_button(hovered_menu_btn, cursor_pt=self.cursor_pos)
            return

        if self.hovered_toolbar_btn is not None and self.held_item is None:
            self.trigger_toolbar_action(self.hovered_toolbar_btn["id"], base_bg)
            self.toolbar_dwell_timer.reset()
            return

        if self.hovered_ar_btn is not None and self.held_item is None:
            self.trigger_toolbar_action(self.hovered_ar_btn["id"], base_bg)
            self.ar_cal_dwell_timer.reset()
            return

        if self.ar_camera_mode and self.ar_picking_homography and self.held_item is None and not self.drawer.is_open:
            self.ar_pick_points.append((int(self.cursor_pos[0]), int(self.cursor_pos[1])))
            if len(self.ar_pick_points) >= 4:
                self.push_undo()
                old_uvs = self._capture_room_uvs(False, True, w=w, h=h)
                self.room.set_ar_homography_quad(self.ar_pick_points)
                self._apply_room_uvs(old_uvs, False, True, w=w, h=h, clamp_uv=True)
                self.ar_picking_homography = False
                self.ar_pick_points = []
                self.set_status("4-NOKTA HOMOGRAFİ AKTİF: Gerçek zemin düzlemi perspektife kilitlendi!", "SUCCESS")
            else:
                self.set_status(
                    f"4-NOKTA HOMOGRAFİ: Köşe {len(self.ar_pick_points)}/4 seçildi ({len(self.ar_pick_points) + 1}/4 için tıklayın).",
                    "HOLDING",
                )
            return

        if self.drawer.check_tab_click(self.cursor_pos):
            self.drawer.toggle()
            self.set_status("Çekmece Açıldı" if self.drawer.is_open else "Çekmece Kapatıldı", "INFO")
            return

        if self.drawer.is_open:
            clicked_cat = self.drawer.check_category_click(self.cursor_pos)
            if clicked_cat == "SEARCH_CLEAR":
                self.drawer.clear_search()
                self.set_status("Katalog araması temizlendi.", "INFO")
            elif clicked_cat == "SEARCH_BOX":
                self.drawer.search_active = True
                self.set_status("ARAMA MODU: Klavyeden mobilya adı yazın (Enter: Bitir).", "INFO")
            elif clicked_cat == "PAGE_PREV":
                self.drawer.page_prev()
            elif clicked_cat == "PAGE_NEXT":
                self.drawer.page_next()
            elif clicked_cat:
                self.drawer.set_category(clicked_cat)
                self.set_status(f"Kategori Değişti: {clicked_cat} ({len(self.drawer.filtered_items)} Eşya)", "INFO")
            else:
                clicked_card = self.drawer.get_hovered_card(self.cursor_pos)
                if clicked_card is not None and self.held_item is None:
                    self.spawn_catalog_item(clicked_card, self.cursor_pos, w=w, h=h)
            return

        if self.held_item is not None:
            self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
            return

        clicked_item = self._find_hit_item(self.cursor_pos)
        if not clicked_item:
            self.menu_open = False
            return
        if clicked_item.is_locked:
            self.active_menu_item = clicked_item
            self.set_status(f"KİLİTLİ: {clicked_item.name} kilitli (Üzerinde bekleyip kilidi açabilirsiniz).", "WARNING")
            return
        now_cd = time.time()
        for stale_it in [it for it, ts in self.dropped_cooldowns.items() if now_cd - ts >= 2.0]:
            self.dropped_cooldowns.pop(stale_it, None)
        if clicked_item in self.dropped_cooldowns:
            elapsed = now_cd - self.dropped_cooldowns[clicked_item]
            if elapsed < 2.0:
                self.set_status(f"KORUMA: {clicked_item.name} henüz bırakıldı ({round(2.0 - elapsed, 1)}sn bekleyin)", "WARNING")
                return

        self.push_undo()
        self.held_item = clicked_item
        self.grabbed_at_time = now_cd
        self.grabbed_via_pinch = True
        self._held_spawned_fresh = False
        self._last_valid_hold_pos = (float(clicked_item.pos[0]), float(clicked_item.pos[1]))
        self.offset_x = clicked_item.pos[0] - self.cursor_pos[0]
        eff_y = clicked_item.pos[1] - (clicked_item.elevation_px if (clicked_item.is_wall_item and not self.top_down_mode) else 0.0)
        self.offset_y = eff_y - self.cursor_pos[1]
        self.set_status(f"SAĞ EL TUTUYOR: {clicked_item.name} | SOL EL çimdikle Boyut & 360° Yön ayarlayın.", "HOLDING")
        self.menu_open = False
        self.active_menu_item = clicked_item
        self.item_dwell_timer.reset()

    def process_pointer(self, right_hand, left_hand, tracker, mouse_state, base_bg, w, h, curr_time):
        m_clicked = mouse_state["clicked"]
        m_released = mouse_state["released"]
        m_right_clicked = mouse_state["right_clicked"]
        m_wheel = mouse_state["wheel_delta"]
        mouse_state["clicked"] = False
        mouse_state["released"] = False
        mouse_state["right_clicked"] = False
        mouse_state["wheel_delta"] = 0

        mouse_active = (
            mouse_state["pos"] is not None
            and (
                not self.has_camera
                or mouse_state["down"]
                or m_clicked
                or m_right_clicked
                or m_wheel != 0
                or (curr_time - mouse_state["last_move_time"] < 6.0)
            )
        )
        input_is_mouse = (right_hand is None) and mouse_active
        has_pointer = (right_hand is not None) or input_is_mouse

        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.cursor_pos = None
        self.active_guides = []
        self.hovered_scene_item = None
        self.hovered_ar_btn = None

        is_scaling_active_or_cooldown = self.is_scaling_mode or (time.time() < self.scaling_cooldown_until)

        if not has_pointer:
            self.was_pinching_prev = False
            self._reset_all_dwell_timers()
            return

        if right_hand is not None:
            fingers = tracker.get_fingers_up(right_hand)
            self.cursor_pos = self.cursor.update((right_hand[8][0], right_hand[8][1]))
            is_pinching, _, _, _ = tracker.get_pinch(right_hand, threshold_px=42, was_pinching=self.was_pinching_prev)
            pinch_clicked = is_pinching and not self.was_pinching_prev
            pinch_released = not is_pinching and self.was_pinching_prev
            self.was_pinching_prev = is_pinching
        else:
            fingers = {}
            self.cursor_pos = mouse_state["pos"]
            self.cursor.x, self.cursor.y = float(self.cursor_pos[0]), float(self.cursor_pos[1])
            is_pinching = mouse_state["down"]
            pinch_clicked = m_clicked or (is_pinching and not self.was_pinching_prev)
            pinch_released = m_released or (not is_pinching and self.was_pinching_prev)
            self.was_pinching_prev = is_pinching

        if pinch_clicked and self.is_scaling_mode:
            self.finish_left_hand_scaling()
            is_scaling_active_or_cooldown = False

        if self.is_scaling_mode and self.held_item is not None and self.cursor_pos is not None:
            eff_y = self.held_item.pos[1] - (self.held_item.elevation_px if (self.held_item.is_wall_item and not self.top_down_mode) else 0.0)
            self.offset_x = self.held_item.pos[0] - self.cursor_pos[0]
            self.offset_y = eff_y - self.cursor_pos[1]

        self.hovered_toolbar_btn = None
        if not self.drawer.is_open and self.cursor_pos is not None:
            for tb in self.toolbar_buttons:
                bx1, by1, bx2, by2 = tb["bbox"]
                if bx1 <= self.cursor_pos[0] <= bx2 and by1 <= self.cursor_pos[1] <= by2:
                    self.hovered_toolbar_btn = tb
                    break
            if self.ar_camera_mode and self.hovered_toolbar_btn is None:
                for ab in self.ar_cal_buttons:
                    bx1, by1, bx2, by2 = ab["bbox"]
                    if bx1 <= self.cursor_pos[0] <= bx2 and by1 <= self.cursor_pos[1] <= by2:
                        self.hovered_ar_btn = ab
                        break

        hovered_menu_btn = self._find_hovered_menu_btn(self.cursor_pos)
        if not input_is_mouse and hovered_menu_btn is None and self.hovered_toolbar_btn is not None and self.held_item is None and not is_pinching:
            self.cursor_state = "DWELL"
            t_prog, t_trig = self.toolbar_dwell_timer.update(self.cursor_pos, self.hovered_toolbar_btn["id"])
            self.dwell_progress = t_prog
            if t_trig:
                self.trigger_toolbar_action(self.hovered_toolbar_btn["id"], base_bg)
                self.toolbar_dwell_timer.reset()
            self.ar_cal_dwell_timer.reset()
        elif not input_is_mouse and hovered_menu_btn is None and self.hovered_ar_btn is not None and self.held_item is None and not is_pinching:
            self.cursor_state = "DWELL"
            a_prog, a_trig = self.ar_cal_dwell_timer.update(self.cursor_pos, self.hovered_ar_btn["id"])
            self.dwell_progress = a_prog
            if a_trig:
                self.trigger_toolbar_action(self.hovered_ar_btn["id"], base_bg)
                self.ar_cal_dwell_timer.reset()
            self.toolbar_dwell_timer.reset()
        else:
            self.toolbar_dwell_timer.reset()
            self.ar_cal_dwell_timer.reset()
            if input_is_mouse and (self.hovered_toolbar_btn is not None or self.hovered_ar_btn is not None):
                self.cursor_state = "HOVER"

        if pinch_released and self.held_item is not None and not is_scaling_active_or_cooldown:
            if self.grabbed_via_pinch and (time.time() - self.grabbed_at_time >= 0.35):
                self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
            else:
                self.grabbed_via_pinch = False

        if right_hand is not None and left_hand is None and self.held_item is None:
            self.drawer.update_gesture(right_hand, fingers)

        if self.drawer.is_open and m_wheel != 0:
            self.drawer.target_scroll_x = max(0.0, min(self.drawer._max_scroll(), self.drawer.target_scroll_x - m_wheel * 140.0))
        elif not self.drawer.is_open and m_wheel != 0:
            wheel_target = self.held_item if self.held_item is not None else self.active_menu_item
            if wheel_target is not None and wheel_target in self.scene_items and not wheel_target.is_locked:
                now_w = time.time()
                if (wheel_target is not self._last_wheel_undo_item) or (now_w - self._last_wheel_undo_time > 0.45):
                    self.push_undo()
                self._last_wheel_undo_time = now_w
                self._last_wheel_undo_item = wheel_target
                wheel_target.update_transform(delta_scale=m_wheel * 12.0)
        self.drawer.update_scroll(self.cursor_pos)

        if not input_is_mouse and self.drawer.is_open and self.held_item is None and not is_pinching:
            self._handle_drawer_dwell()
        elif not input_is_mouse and not self.drawer.is_open and self.held_item is None and not is_pinching and not self.menu_open and self.hovered_toolbar_btn is None and self.hovered_ar_btn is None:
            self.card_dwell_timer.reset()
            if self.drawer.check_tab_click(self.cursor_pos):
                self.cursor_state = "DWELL"
                n_prog, n_trig = self.drawer_nav_dwell_timer.update(self.cursor_pos, "DRAWER_TAB_OPEN")
                self.dwell_progress = n_prog
                if n_trig:
                    self.drawer.open()
                    self.set_status("Çekmece Açıldı", "INFO")
                    self.drawer_nav_dwell_timer.reset()
            else:
                self.drawer_nav_dwell_timer.reset()
        else:
            self.card_dwell_timer.reset()
            self.drawer_nav_dwell_timer.reset()

        if m_right_clicked and self.held_item is None and not self.drawer.is_open:
            r_item = self._find_hit_item(self.cursor_pos)
            if r_item is not None:
                self.active_menu_item = r_item
                self.menu_open = True
                self.set_status(f"Ayar Menüsü: {r_item.name} (Renk, Döndür, Duvara As, +Kopyala)", "INFO")
            else:
                self.menu_open = False

        if pinch_clicked and not is_scaling_active_or_cooldown:
            self._handle_primary_click(base_bg, w, h)

        if self.held_item is not None:
            if not self.is_scaling_mode:
                if self.trash_can.contains_point(self.cursor_pos):
                    self.held_item.pos[0] = float(self.cursor_pos[0])
                    self.held_item.pos[1] = float(self.cursor_pos[1])
                    self.active_guides = []
                    if not input_is_mouse:
                        del_prog, del_trig = self.trash_dwell_timer.update(self.cursor_pos, "TRASH_DROP")
                        self.dwell_progress = del_prog
                        self.current_mode = f"SİLİNİYOR: {self.held_item.name} (%{int(del_prog * 100)})"
                        if del_trig:
                            self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
                    else:
                        self.current_mode = f"SİLMEK İÇİN BIRAKIN: {self.held_item.name}"
                else:
                    self.trash_dwell_timer.reset()
                    raw_x = self.cursor_pos[0] + self.offset_x
                    raw_y = self.cursor_pos[1] + self.offset_y
                    sx, sy, self.active_guides = compute_smart_alignment(
                        raw_x, raw_y, self.held_item, self.scene_items, w, h,
                        top_down_mode=self.top_down_mode, room=self.room, ar_camera_mode=self.ar_camera_mode,
                    )
                    self.held_item.pos[0], self.held_item.pos[1] = sx, sy
                    self._last_valid_hold_pos = (float(sx), float(sy))
                    self.current_mode = f"TAŞIYOR: {self.held_item.name}"
            else:
                self.trash_dwell_timer.reset()
                self.current_mode = f"İKİ EL ÖLÇEK & 360° DÖNDÜRME ({self.held_item.name})"
            if self.held_item is not None:
                self.cursor_state = "HOLDING"
            self.item_dwell_timer.reset()

        elif not is_pinching and not self.drawer.is_open and not self.drawer.check_tab_click(self.cursor_pos):
            if self.menu_open and self.active_menu_item and self.active_menu_item in self.scene_items:
                self.current_mode = f"AYAR MENÜSÜ ({self.active_menu_item.name})"
                if hovered_menu_btn is not None:
                    if not input_is_mouse:
                        self.cursor_state = "DWELL"
                        b_prog, b_trig = self.menu_dwell_timer.update(self.cursor_pos, hovered_menu_btn["name"])
                        self.dwell_progress = b_prog
                        if b_trig:
                            self.apply_palette_button(hovered_menu_btn, cursor_pt=self.cursor_pos)
                    else:
                        self.menu_dwell_timer.reset()
                        self.cursor_state = "HOVER"
                else:
                    self.menu_dwell_timer.reset()
                    self.cursor_state = "HOVER"
            elif self.hovered_toolbar_btn is None and self.hovered_ar_btn is None:
                self.hovered_scene_item = self._find_hit_item(self.cursor_pos)
                if self.hovered_scene_item:
                    if not self.is_scaling_mode:
                        self.active_menu_item = self.hovered_scene_item
                    if not input_is_mouse:
                        self.cursor_state = "DWELL"
                        self.current_mode = f"EŞYA ÜZERİNDE BEKLEME ({self.hovered_scene_item.name})"
                        prog, triggered = self.item_dwell_timer.update(self.cursor_pos, self.hovered_scene_item.name)
                        self.dwell_progress = prog
                        if triggered:
                            self.menu_open = True
                            self.active_menu_item = self.hovered_scene_item
                            self.set_status(
                                f"Ayar Menüsü: {self.hovered_scene_item.name} (Renk, 45° Döndür, +Kopyala)", "INFO"
                            )
                            self.item_dwell_timer.reset()
                    else:
                        self.item_dwell_timer.reset()
                        self.cursor_state = "HOVER"
                        self.current_mode = f"SEÇİLİ: {self.hovered_scene_item.name} (Sol Tık: Taşı, Sağ Tık: Menü)"
                else:
                    self.item_dwell_timer.reset()
                    self.cursor_state = "DEFAULT"
                    self.current_mode = (
                        "CANLI AR AKTİF" if self.ar_camera_mode
                        else ("2B KAT PLANI AKTİF" if self.top_down_mode else "3B STÜDYO AKTİF")
                    )
        elif is_pinching and self.held_item is None:
            self.cursor_state = "GRAB"

    # ------------------------------------------------------------------
    # Çizim Hattı ve Klavye Girdileri
    # ------------------------------------------------------------------
    def render(self, display_frame, raw_frame, proc_frame, tracker, hands, fps):
        h, w = display_frame.shape[:2]

        if self.ar_camera_mode and self.has_camera:
            g_now, t_now, _ = estimate_ambient_lighting(raw_frame)
            self.ar_ambient_gain = 0.85 * self.ar_ambient_gain + 0.15 * g_now
            self.ar_ambient_tint = tuple(
                0.85 * self.ar_ambient_tint[i] + 0.15 * t_now[i] for i in range(3)
            )
            if self.ar_edge_overlay:
                h_lines, _ = detect_architectural_lines(raw_frame)
                draw_hough_edge_overlay(display_frame, h_lines)

        if self.status_type in ("SUCCESS", "WARNING") and time.time() - self.status_timer > 3.5:
            msg = (
                "SAĞ EL: İmleç/Tut/Taşı | SOL EL (Çimdik Basılı Tut): Yukarı/Aşağı Boyut, Sağa/Sola 360° Yön"
                if self.has_camera
                else "FARE MODU: Sol Tık (Tut/Taşı), Sağ Tık (Menü), Tekerlek (Boyut), R (Döndür), D (Çekmece)"
            )
            self.set_status(msg, "INFO")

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

        if self.ar_camera_mode and self.ar_picking_homography and self.ar_pick_points:
            for px_i, py_i in self.ar_pick_points:
                cv2.circle(display_frame, (px_i, py_i), 7, (0, 255, 180), -1, lineType=cv2.LINE_AA)
                cv2.circle(display_frame, (px_i, py_i), 11, (255, 255, 255), 1, lineType=cv2.LINE_AA)
            if len(self.ar_pick_points) >= 2:
                cv2.polylines(display_frame, [np.array(self.ar_pick_points, dtype=np.int32)], False, (0, 255, 180), 2, cv2.LINE_AA)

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

        if self.has_camera and tracker is not None:
            if self.show_pip_camera and not self.ar_camera_mode:
                pip_view = proc_frame.copy()
                tracker.draw_landmarks(pip_view, hands=hands)
                UIOverlay.draw_pip_camera(display_frame, pip_view, pos=(w - 195, 52), size=(180, 115), clahe_active=self.clahe_applied)
            elif self.ar_camera_mode and self.show_pip_camera:
                tracker.draw_landmarks(display_frame, hands=hands)

        if self.cursor_pos is not None:
            holding_name = self.held_item.name if self.held_item is not None else None
            self.cursor.draw(display_frame, state=self.cursor_state, progress=self.dwell_progress, holding_item_name=holding_name)

    def handle_key(self, key, base_bg, raw_frame, w, h):
        """Tek bir OpenCV klavye tuşunu işler; çıkış istendiğinde False döner."""
        if key in (-1, 255):
            return True

        if self.drawer.is_open and self.drawer.search_active:
            if key in (10, 13, 27):
                self.drawer.search_active = False
            elif key in (8, 127):
                self.drawer.backspace_search()
            elif 0 < key <= 0xFFFF:
                ch = chr(key)
                if (32 <= key <= 126) or (ch in _TURKISH_SEARCH_CHARS):
                    if ch == "/" and not self.drawer.search_query:
                        self.drawer.search_active = False
                    else:
                        self.drawer.append_search_char(ch)
            return True

        if key in (ord('q'), 27):
            return False

        toolbar_keys = {
            ord('1'): "preset_salon",
            ord('2'): "preset_ofis",
            ord('3'): "preset_yatak",
            ord('0'): "clear_room",
            ord('p'): "view_toggle",
            ord('a'): "ar_toggle",
            ord('o'): "room_floor",
            ord('u'): "room_wall",
            ord('b'): "room_size",
            ord('g'): "rotate_room",
            ord('z'): "undo",
            ord('y'): "redo",
            ord('s'): "save",
            ord('l'): "load",
            ord('f'): "snapshot",
            ord('m'): "export_bom",
            ord('x'): "delete_item",
            8: "delete_item",
            127: "delete_item",
        }
        lower_key = ord(chr(key).lower()) if 65 <= key <= 90 else key
        if lower_key in toolbar_keys:
            self.trigger_toolbar_action(toolbar_keys[lower_key], base_bg, raw_frame=raw_frame)
            return True

        if key == 9:  # TAB
            new_slot = self.history.cycle_slot()
            self.set_status(f"KAYIT YUVASI DEĞİŞTİ: Slot {new_slot} aktif (S: Kaydet, L: Yükle)", "INFO")
        elif key == ord('/'):
            self.drawer.open()
            self.drawer.search_active = True
            self.set_status("ARAMA MODU: Klavyeden mobilya adı yazın (Enter: Bitir).", "INFO")
        elif key in (ord(','), ord('[')):
            if key == ord('[') and self.ar_camera_mode:
                self.adjust_ar_calibration(d_pitch=-2.0, w=w, h=h)
            elif self.drawer.is_open:
                self.drawer.page_prev()
        elif key in (ord('.'), ord(']')):
            if key == ord(']') and self.ar_camera_mode:
                self.adjust_ar_calibration(d_pitch=2.0, w=w, h=h)
            elif self.drawer.is_open:
                self.drawer.page_next()
        elif lower_key == ord('w') and self.ar_camera_mode:
            self.adjust_ar_calibration(d_cy=-12.0, w=w, h=h)
        elif lower_key == ord('n') and self.ar_camera_mode:
            self.adjust_ar_calibration(d_cy=12.0, w=w, h=h)
        elif lower_key == ord('d'):
            self.drawer.toggle()
        elif lower_key == ord('v') and self.has_camera:
            self.show_pip_camera = not self.show_pip_camera
        elif lower_key == ord('e'):
            modes_e = ("AUTO", "ON", "OFF")
            self.clahe_mode = modes_e[(modes_e.index(self.clahe_mode) + 1) % len(modes_e)]
            lbl_e = {"AUTO": "OTOMATİK (Düşük Işıkta)", "ON": "HER ZAMAN AÇIK", "OFF": "KAPALI"}[self.clahe_mode]
            self.set_status(f"CLAHE HİSTOGRAM EŞİTLEME: {lbl_e}", "INFO")
        elif lower_key == ord('t') and self.ar_camera_mode:
            self.trigger_toolbar_action("ar_edges", base_bg, raw_frame=raw_frame)
        elif lower_key == ord('k'):
            target_it = self.held_item if self.held_item is not None else self.active_menu_item
            self.clone_and_hold(target_it, offset=(45, 25), cursor_pt=self.cursor_pos)
        elif key == 32:  # SPACE
            if self.is_scaling_mode:
                self.finish_left_hand_scaling()
            self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
        else:
            target_it = self.held_item if self.held_item is not None else self.active_menu_item
            if target_it and target_it in self.scene_items:
                if lower_key in (ord('r'), ord('h'), ord('c'), ord('+'), ord('='), ord('-'), ord('_')) and target_it.is_locked:
                    self.set_status(f"KİLİTLİ: {target_it.name} değiştirilmeden önce kilidini açın.", "WARNING")
                    return True
                if lower_key == ord('r'):
                    self.push_undo()
                    target_it.update_transform(delta_rot=45)
                elif lower_key == ord('h'):
                    self.active_menu_item = target_it
                    self.apply_palette_button({"action": "toggle_wall"})
                elif key in (ord('+'), ord('=')):
                    self.push_undo()
                    target_it.update_transform(delta_scale=20)
                elif key in (ord('-'), ord('_')):
                    self.push_undo()
                    target_it.update_transform(delta_scale=-20)
                elif lower_key == ord('c'):
                    self.push_undo()
                    color_choices = [p["bgr"] for p in UIOverlay.PALETTE if "action" not in p] + [None]
                    if target_it.custom_color in color_choices:
                        idx = color_choices.index(target_it.custom_color)
                        target_it.custom_color = color_choices[(idx + 1) % len(color_choices)]
                    else:
                        target_it.custom_color = color_choices[0]

        return True
