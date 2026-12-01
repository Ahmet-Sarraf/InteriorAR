"""Stüdyo bileşenlerini birleştiren uygulama kontrolcüsü."""

import os
import time
from src.cursor import AirCursor
from src.drawer import FurnitureDrawer
from src.furniture import FurnitureItem
from src.gesture import DwellTimer
from src.physics import sort_scene_for_depth
from src.room import VirtualRoom
from src.templates import SceneHistory
from src.trash import TrashCan
from src.left_hand_control import LeftHandControl
from src.pointer_click import PointerClick
from src.pointer_input import PointerInput
from src.pointer_scene import PointerScene
from src.studio_file_actions import StudioFileActions
from src.studio_keyboard import StudioKeyboard
from src.studio_render import StudioRender
from src.studio_scene_actions import StudioSceneActions
from src.studio_view_actions import StudioViewActions

class StudioController(
    PointerInput,
    PointerClick,
    PointerScene,
    LeftHandControl,
    StudioViewActions,
    StudioSceneActions,
    StudioFileActions,
    StudioRender,
    StudioKeyboard,
):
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

        self._init_pointer_state()
        self._init_overlay_state()
        self._init_view_state()
        self._init_status()
        self._init_left_hand_state()

    def _init_pointer_state(self):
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
        # Kare bazlı geçici imleç durumu
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.cursor_pos = None
        self.current_mode = "3B STÜDYO"

    def _init_overlay_state(self):
        self.menu_open = False
        self.active_menu_buttons = []
        self.active_guides = []
        self.toolbar_buttons = []
        self.hovered_toolbar_btn = None
        self.ar_cal_buttons = []
        self.hovered_ar_btn = None
        self.hovered_scene_item = None

    def _init_view_state(self):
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

    def _init_status(self):
        if self.has_camera:
            self.status_message = "Hoş Geldiniz! ZEMİN (O), DUVAR (U), BOYUT (B) veya CANLI AR (A) ile mekanı özelleştirin."
        else:
            self.status_message = "FARE MODU AKTİF: Sol Tık (Tut/Taşı), Sağ Tık (Menü), Tekerlek (Boyut), D (Çekmece)."
        self.status_type = "INFO"
        self.status_timer = time.time()

    def _init_left_hand_state(self):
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

    def trigger_toolbar_action(self, action_id, current_bg_canvas, raw_frame=None):
        h, w = current_bg_canvas.shape[:2]
        if action_id in ("preset_salon", "preset_ofis", "preset_yatak"):
            self._action_load_preset(action_id)
        elif action_id in ("undo", "redo"):
            self._action_step_history(action_id)
        elif action_id == "snapshot":
            self._action_snapshot(current_bg_canvas, raw_frame)
        elif action_id in (
            "room_size", "rotate_room", "ar_pitch_down", "ar_pitch_up",
            "ar_height_up", "ar_height_dn", "ar_reset",
        ):
            getattr(self, f"_action_{action_id}")(w, h)
        elif action_id in (
            "view_toggle", "ar_toggle", "room_floor", "room_wall", "cycle_slot",
            "ar_edges", "ar_homography", "delete_item", "clear_room", "save", "load", "export_bom",
        ):
            getattr(self, f"_action_{action_id}")()
