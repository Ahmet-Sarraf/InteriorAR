"""
3B Stüdyo Ana Kontrolcü Modülü
Sağ/sol el girişleri, tıklama yönlendirme, sahne eylemleri, dosya işlemleri ve
çizim katmanlarını `StudioController` sınıfında birleştirerek tek merkezden yönetir.
"""

import os
import time
from src.cursor import AirCursor
from src.drawer import FurnitureDrawer
from src.furniture import FurnitureItem
from src.gesture import DwellTimer
from src.left_hand_control import LeftHandControl
from src.pointer_click import PointerClick
from src.pointer_input import PointerInput
from src.pointer_scene import PointerScene
from src.room import VirtualRoom
from src.scene_render import pick_scene_item_at_point
from src.studio_file_actions import StudioFileActions
from src.studio_render import StudioRender
from src.studio_scene_actions import StudioSceneActions
from src.templates import SceneHistory
from src.trash import TrashCan


class StudioController(
    PointerInput,
    PointerClick,
    PointerScene,
    LeftHandControl,
    StudioSceneActions,
    StudioFileActions,
    StudioRender,
):
    """El hareketleriyle yönetilen 3B oda stüdyosunun durumunu ve tüm alt karışım modüllerini birleştirir."""

    def __init__(self, base_dir, room_id=None, package_id=None, package_name=None, auto_load=False):
        """Oda, geçmiş yöneticisi, imleç, çekmece, çöp kutusu ve başlangıç sahne eşyalarını hazırlar."""
        self.base_dir = base_dir
        self.assets_dir = os.path.join(base_dir, "assets")
        self.models_dir = os.path.join(self.assets_dir, "models")
        self.package_id = package_id
        self.package_name = package_name

        self.room = VirtualRoom(room_id=room_id)
        self.history = SceneHistory(
            base_dir=base_dir,
            max_steps=30,
            room_id=self.room.room_id,
            package_id=package_id,
        )
        self.cursor = AirCursor()
        self.drawer = FurnitureDrawer(assets_dir=self.assets_dir, screen_w=1280, screen_h=720)
        self.trash_can = TrashCan(center=(170, 642))

        loaded_items = self.history.load_from_disk(self.models_dir) if auto_load else None
        self.loaded_from_save = loaded_items is not None
        self.scene_items = loaded_items if loaded_items is not None else self._create_initial_scene_items()
        self.active_menu_item = self.scene_items[0] if self.scene_items else None

        self._init_pointer_state()
        self._init_overlay_state()
        self._init_status()
        self._init_left_hand_state()

    def _create_initial_scene_items(self):
        """Kayıtlı tasarım yoksa odanın tanımlı başlangıç mobilyasını oda ölçeğine uyarlayarak oluşturur."""
        starter = self.room.starter_item
        if not starter:
            return []
        name, obj_file, base_scale = starter
        obj_path = os.path.join(self.models_dir, obj_file)
        if not os.path.exists(obj_path):
            return []
        scale_factor = self.room.get_furniture_scale_factor()
        init_scale = max(32.0, min(320.0, float(base_scale) * scale_factor))
        center_x, center_y = self.room.room_uv_to_screen(0.0, 0.0)
        # Standart salonda başlangıç konumunu mevcut test ve görsel beklentiyle koru
        init_pos = (640, 440) if self.room.room_id == VirtualRoom.DEFAULT_ROOM_ID else (center_x, center_y - 45.0)
        return [
            FurnitureItem(
                name,
                obj_path,
                initial_pos=init_pos,
                initial_scale=init_scale,
            )
        ]

    def _init_pointer_state(self):
        """Sağ el bekleme (dwell) zamanlayıcılarını, tutma/sürükleme bayraklarını ve çimdik izleme değişkenlerini başlatır."""
        # Bekleme süresi (dwell) zamanlayıcıları (Hava Faresi)
        self.item_dwell_timer = DwellTimer(target_time=1.8, max_drift_px=45)
        self.card_dwell_timer = DwellTimer(target_time=2.0, max_drift_px=36)
        self.drawer_nav_dwell_timer = DwellTimer(target_time=0.80, max_drift_px=28)
        self.menu_dwell_timer = DwellTimer(target_time=0.80, max_drift_px=32)
        self.toolbar_dwell_timer = DwellTimer(target_time=0.85, max_drift_px=30)
        self.trash_dwell_timer = DwellTimer(target_time=0.85, max_drift_px=45)
        self.exit_dwell_timer = DwellTimer(target_time=2.0, max_drift_px=55)

        # İmleç ve tutma durumu
        self.held_item = None
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.grabbed_via_pinch = False
        self.was_pinching_prev = False
        self._right_pinch_streak = 0
        self._right_release_streak = 0
        self._prev_right_palm = None
        self._palm_speed_ema = 0.0
        self._prev_pinch_dist = None
        self._pointing_vec = None
        self._post_pinch_blend_frames = 0
        self._last_right_hand_ts = 0.0
        self._grab_cursor_origin = None
        self._prev_drag_cursor = None
        self._carried_surface_items = []
        self._drawer_gesture_lock_until = 0.0
        self.dropped_cooldowns = {}
        self.grabbed_at_time = 0.0
        self._held_spawned_fresh = False
        self._last_valid_hold_pos = None

        # Kare bazlı geçici imleç durumu
        self.cursor_state = "DEFAULT"
        self.dwell_progress = 0.0
        self.cursor_pos = None
        self.current_mode = "3B STÜDYO"
        self.clahe_applied = False

    def _init_overlay_state(self):
        """Ayar menüsü, hizalama kılavuzları, üst araç çubuğu ve oda çıkış düğmesi durumlarını başlatır."""
        self.menu_open = False
        self.active_menu_buttons = []
        self.active_guides = []
        self.toolbar_buttons = []
        self.hovered_toolbar_btn = None
        self.hovered_scene_item = None
        self.exit_button_bbox = (18, 674, 368, 712)
        self.exit_hovered = False
        self.exit_dwell_progress = 0.0
        self.exit_requested = False

    def _init_status(self):
        """Odanın kayıtlı yüklenme durumuna göre alt bildirim çubuğunun açılış mesajını ayarlar."""
        room_name = self.room.current_size["name"]
        prefix = f"{self.package_name} • " if self.package_name else ""
        if self.loaded_from_save:
            self.status_message = f"{prefix}ODA: {room_name} ({len(self.scene_items)} kayıtlı eşya yüklendi) | Alttan 2 sn bekleyip çıkabilirsiniz"
            self.status_type = "SUCCESS"
        else:
            self.status_message = f"{prefix}ODA: {room_name} | SAĞ EL: Tut-Taşı | SOL EL: Boyut & 360° Yön | Çıkış: Sol altta 2 sn bekle"
            self.status_type = "INFO"
        self.status_timer = time.time()

    def _init_left_hand_state(self):
        """Sol el ölçekleme/döndürme çapaları, soğuma süreleri ve hedef kilitleme durumlarını başlatır."""
        self.left_ctrl_pt = None
        self.left_drive_pt = None
        self.left_anchor_drive_pt = None
        self.left_anchor_visual_pt = None
        self.left_start_scale = 135.0
        self.left_start_rot = 215.0
        self.left_release_grace_since = 0.0
        self.left_pinch_streak = 0
        self.left_rearm_until = 0.0
        self._prev_left_drive_pt = None
        self._prev_left_drive_y = None
        self.was_left_pinching_prev = False
        self.left_locked_item = None
        self.left_active_axis = None
        self.is_scaling_mode = False
        self.scaling_cooldown_until = 0.0
        self.target_scale_item = None
        self._left_pointing_vec = None
        self._left_prev_pinch_dist = None
        self._left_pinch_candidate = None

    def set_status(self, message, status_type="INFO"):
        """Alt durum çubuğunun mesajını, önem türünü ve zaman damgasını günceller."""
        self.status_message = message
        self.status_type = status_type
        self.status_timer = time.time()

    def push_undo(self):
        """Mevcut sahne eşyalarının anlık kopyasını geri al (undo) yığınına ekler."""
        self.history.push_undo(self.scene_items)

    def _find_hit_item(self, pt):
        """Verilen ekran noktasının isabet ettiği en üstteki sahne mobilyasını döner."""
        return pick_scene_item_at_point(self.scene_items, pt, room=self.room)

    def _find_hovered_menu_btn(self, pt):
        """Ayar palet menüsü açıkken verilen noktanın üzerinde durduğu menü düğmesini döner."""
        if pt is None or not (self.menu_open and self.active_menu_item and self.active_menu_item in self.scene_items):
            return None
        for btn in self.active_menu_buttons:
            bx1, by1, bx2, by2 = btn["bbox"]
            if bx1 <= pt[0] <= bx2 and by1 <= pt[1] <= by2:
                return btn
        return None

    def is_over_exit_button(self, pt):
        """İmleç noktasının sol alttaki 'ODADAN ÇIK' düğmesi içinde olup olmadığını kontrol eder."""
        if pt is None or self.exit_button_bbox is None:
            return False
        x1, y1, x2, y2 = self.exit_button_bbox
        return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2

    def save_and_exit_room(self):
        """Mevcut odayı aktif ev paketine/diske otomatik kaydeder ve oda çıkış bayrağını işaretler."""
        save_path = self.history.save_to_disk(self.scene_items, room=self.room)
        self.exit_requested = True
        self.exit_dwell_timer.reset()
        self.exit_dwell_progress = 0.0
        self.set_status(f"OTOMATİK KAYDEDİLDİ: {self.room.preset['title']} ({len(self.scene_items)} eşya).", "SUCCESS")
        return save_path

    def _reset_all_dwell_timers(self):
        """El takibi kesildiğinde tüm bekleme (dwell) zamanlayıcılarını sıfırlar."""
        self.item_dwell_timer.reset()
        self.card_dwell_timer.reset()
        self.drawer_nav_dwell_timer.reset()
        self.menu_dwell_timer.reset()
        self.toolbar_dwell_timer.reset()
        self.trash_dwell_timer.reset()
        self.exit_dwell_timer.reset()

    def trigger_toolbar_action(self, action_id, current_bg_canvas):
        """Üst araç çubuğundan tetiklenen eylem kimliğini ilgili geçmiş, sahne veya dosya metoduna yönlendirir."""
        if action_id in ("undo", "redo"):
            self._action_step_history(action_id)
        elif action_id == "snapshot":
            self._action_snapshot(current_bg_canvas)
        elif action_id in ("delete_item", "clear_room", "save", "load"):
            getattr(self, f"_action_{action_id}")()
