"""
Templates & Scene Management Module
Provides ready-made interior room templates (Modern Salon, Çalışma Odası, Yatak Odası),
JSON scene save/load persistence with multi-slot support, Undo & Redo history stacks,
and clean high-res snapshot export.
"""

import os
import json
import time
import cv2
from src.furniture import FurnitureItem
from src.text_renderer import put_text


class RoomTemplates:
    """Curated multi-item 3D room presets with coordinated positions, angles, scales, and colors."""

    PRESETS = {
        "salon": {
            "title": "Modern Salon",
            "items": [
                {
                    "name": "Dikdörtgen Halı",
                    "obj_file": "rugRectangle.obj",
                    "pos": [640, 485],
                    "scale": 210.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]  # Warm Beige
                },
                {
                    "name": "Tasarım Kanepe",
                    "obj_file": "loungeDesignSofa.obj",
                    "pos": [530, 400],
                    "scale": 155.0,
                    "rotation_y": 215.0,
                    "custom_color": [220, 110, 40]   # Royal Blue
                },
                {
                    "name": "Cam Orta Sehpa",
                    "obj_file": "tableCoffeeGlass.obj",
                    "pos": [640, 485],
                    "scale": 120.0,
                    "rotation_y": 215.0,
                    "custom_color": None
                },
                {
                    "name": "Modern Berjer",
                    "obj_file": "chairModernCushion.obj",
                    "pos": [790, 465],
                    "scale": 125.0,
                    "rotation_y": 130.0,
                    "custom_color": [45, 45, 215]    # Ruby Red
                },
                {
                    "name": "Yuvarlak Lambader",
                    "obj_file": "lampRoundFloor.obj",
                    "pos": [380, 395],
                    "scale": 145.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]
                },
                {
                    "name": "Büyük Saksı Bitkisi",
                    "obj_file": "pottedPlant.obj",
                    "pos": [890, 410],
                    "scale": 105.0,
                    "rotation_y": 215.0,
                    "custom_color": [50, 160, 45]
                }
            ]
        },
        "ofis": {
            "title": "Çalışma Odası",
            "items": [
                {
                    "name": "Yuvarlak Halı",
                    "obj_file": "rugRound.obj",
                    "pos": [640, 485],
                    "scale": 195.0,
                    "rotation_y": 215.0,
                    "custom_color": [50, 50, 50]     # Charcoal
                },
                {
                    "name": "Açık Kitaplık",
                    "obj_file": "bookcaseOpen.obj",
                    "pos": [430, 395],
                    "scale": 145.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]
                },
                {
                    "name": "Çalışma Masası",
                    "obj_file": "desk.obj",
                    "pos": [610, 440],
                    "scale": 145.0,
                    "rotation_y": 215.0,
                    "custom_color": None
                },
                {
                    "name": "Dizüstü Bilgisayar",
                    "obj_file": "laptop.obj",
                    "pos": [610, 440],
                    "scale": 65.0,
                    "rotation_y": 215.0,
                    "elevation_px": 34.0,
                    "custom_color": None
                },
                {
                    "name": "Çalışma Koltuğu",
                    "obj_file": "chairDesk.obj",
                    "pos": [665, 495],
                    "scale": 115.0,
                    "rotation_y": 35.0,              # Facing desk
                    "custom_color": [220, 110, 40]
                },
                {
                    "name": "Konfor Dinlenme Koltuğu",
                    "obj_file": "loungeChairRelax.obj",
                    "pos": [820, 465],
                    "scale": 125.0,
                    "rotation_y": 140.0,
                    "custom_color": [50, 160, 45]    # Forest Green
                },
                {
                    "name": "Kare Lambader",
                    "obj_file": "lampSquareFloor.obj",
                    "pos": [885, 395],
                    "scale": 145.0,
                    "rotation_y": 215.0,
                    "custom_color": None
                }
            ]
        },
        "yatak": {
            "title": "Yatak Odası",
            "items": [
                {
                    "name": "Oval Kenarlı Halı",
                    "obj_file": "rugRounded.obj",
                    "pos": [640, 490],
                    "scale": 220.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]
                },
                {
                    "name": "Kapaklı Gardırop",
                    "obj_file": "bookcaseClosedDoors.obj",
                    "pos": [385, 435],
                    "scale": 150.0,
                    "rotation_y": 125.0,
                    "custom_color": None
                },
                {
                    "name": "Sol Komodin",
                    "obj_file": "cabinetBedDrawerTable.obj",
                    "pos": [520, 410],
                    "scale": 68.0,
                    "rotation_y": 215.0,
                    "custom_color": None
                },
                {
                    "name": "Çift Kişilik Yatak",
                    "obj_file": "bedDouble.obj",
                    "pos": [640, 445],
                    "scale": 165.0,
                    "rotation_y": 215.0,
                    "custom_color": [220, 110, 40]
                },
                {
                    "name": "Sağ Komodin",
                    "obj_file": "cabinetBedDrawerTable.obj",
                    "pos": [760, 470],
                    "scale": 68.0,
                    "rotation_y": 215.0,
                    "custom_color": None
                },
                {
                    "name": "Büyük Saksı Bitkisi",
                    "obj_file": "pottedPlant.obj",
                    "pos": [885, 415],
                    "scale": 105.0,
                    "rotation_y": 215.0,
                    "custom_color": [50, 160, 45]
                }
            ]
        }
    }

    @classmethod
    def load_preset(cls, preset_key, models_dir, top_down_mode=False, room=None):
        """Instantiates and returns a list of FurnitureItem objects for the given preset key."""
        preset = cls.PRESETS.get(preset_key)
        if not preset:
            return [], "Bilinmeyen Şablon"

        items = []
        for data in preset["items"]:
            obj_path = os.path.join(models_dir, data["obj_file"])
            if os.path.exists(obj_path):
                items.append(FurnitureItem.from_dict(data, models_dir, top_down_mode=top_down_mode))

        if top_down_mode and room is not None:
            room.convert_scene_positions(items, from_top_down=False, to_top_down=True)

        return items, preset["title"]


class SceneHistory:
    """Manages Undo & Redo history stacks, multi-slot JSON persistence, and clean snapshot export."""
    def __init__(self, base_dir, max_steps=30):
        self.base_dir = base_dir
        self.max_steps = max_steps
        self.undo_stack = []
        self.redo_stack = []
        self.active_slot = 1
        self.designs_dir = os.path.join(base_dir, "designs")
        self.snapshots_dir = os.path.join(base_dir, "snapshots")
        self.default_save_path = os.path.join(self.designs_dir, "kayitli_oda.json")

    def cycle_slot(self):
        self.active_slot = (self.active_slot % 3) + 1
        return self.active_slot

    def get_slot_path(self, slot=None):
        s = slot if slot is not None else self.active_slot
        if s == 1:
            return self.default_save_path
        return os.path.join(self.designs_dir, f"kayitli_oda_slot{s}.json")

    def _serialize_state(self, scene_items, room=None):
        return {
            "items": [it.to_dict() for it in scene_items],
            "room": room.to_dict() if room else None
        }

    def push_undo(self, scene_items, room=None, clear_redo=True):
        """Saves current scene state onto the undo stack before a mutating operation."""
        state = self._serialize_state(scene_items, room=room)
        if self.undo_stack and self.undo_stack[-1] == state:
            return
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_steps:
            self.undo_stack.pop(0)
        if clear_redo:
            self.redo_stack.clear()

    def pop_undo(self, models_dir, top_down_mode=False, room=None, current_items=None):
        """Restores and returns the previous scene_items list from the undo stack, pushing current onto redo."""
        if not self.undo_stack:
            return None
        if current_items is not None:
            curr_state = self._serialize_state(current_items, room=room)
            self.redo_stack.append(curr_state)
            if len(self.redo_stack) > self.max_steps:
                self.redo_stack.pop(0)

        state = self.undo_stack.pop()
        return self._restore_state(state, models_dir, top_down_mode=top_down_mode, room=room)

    def pop_redo(self, models_dir, top_down_mode=False, room=None, current_items=None):
        """Restores and returns the next scene_items list from the redo stack."""
        if not self.redo_stack:
            return None
        if current_items is not None:
            curr_state = self._serialize_state(current_items, room=room)
            self.undo_stack.append(curr_state)
            if len(self.undo_stack) > self.max_steps:
                self.undo_stack.pop(0)

        state = self.redo_stack.pop()
        return self._restore_state(state, models_dir, top_down_mode=top_down_mode, room=room)

    @staticmethod
    def _restore_state(state, models_dir, top_down_mode=False, room=None):
        if isinstance(state, list):
            items_data = state
        else:
            items_data = state.get("items", [])
            if room and state.get("room"):
                room.from_dict(state["room"])

        return [
            FurnitureItem.from_dict(d, models_dir, top_down_mode=top_down_mode)
            for d in items_data
            if os.path.exists(os.path.join(models_dir, d["obj_file"]))
        ]

    def save_to_disk(self, scene_items, room=None, slot=None):
        """Saves current scene to designs/kayitli_oda.json (or active slot)."""
        os.makedirs(self.designs_dir, exist_ok=True)
        target_path = self.get_slot_path(slot)
        payload = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "slot": slot if slot is not None else self.active_slot,
            "item_count": len(scene_items),
            "room": room.to_dict() if room else None,
            "items": [it.to_dict() for it in scene_items]
        }
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return target_path

    def load_from_disk(self, models_dir, top_down_mode=False, room=None, slot=None):
        """Loads scene from designs/kayitli_oda.json (or active slot) if it exists."""
        target_path = self.get_slot_path(slot)
        if not os.path.exists(target_path):
            return None
        with open(target_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if room and payload.get("room"):
            room.from_dict(payload["room"])
        items_data = payload.get("items", [])
        return [
            FurnitureItem.from_dict(d, models_dir, top_down_mode=top_down_mode)
            for d in items_data
            if os.path.exists(os.path.join(models_dir, d["obj_file"]))
        ]

    def export_snapshot(self, base_canvas, scene_items, top_down_mode=False, room=None):
        """Renders a clean, HUD-free architectural image of the room and saves to snapshots/."""
        os.makedirs(self.snapshots_dir, exist_ok=True)
        clean_frame = base_canvas.copy()
        room_yaw = room.camera_yaw if room is not None else 215.0

        sorted_scene = sorted(scene_items, key=lambda it: (it.render_layer, float(it.pos[1])))
        for it in sorted_scene:
            was_grabbed = it.is_grabbed
            it.is_grabbed = False
            it.render(clean_frame, top_down_mode=top_down_mode, room_yaw=room_yaw)
            it.is_grabbed = was_grabbed

        h, w = clean_frame.shape[:2]
        mode_tag = "2B KAT PLANI" if top_down_mode else "3B STÜDYO RENDER"
        stamp = f"InteriorAR Studio  |  {mode_tag}  |  {len(scene_items)} Eşya"
        put_text(clean_frame, stamp, (w - 360, h - 18), 0.45, (180, 210, 230), 1)

        fname = f"tasarim_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out_path = os.path.join(self.snapshots_dir, fname)
        cv2.imwrite(out_path, clean_frame)
        return fname
