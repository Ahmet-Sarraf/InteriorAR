"""
Templates & Scene Management Module
Provides ready-made interior room templates (Modern Salon, Calisma Odasi, Yatak Odasi),
JSON scene save/load persistence, Undo history stack, and clean high-res snapshot export.
"""

import os
import json
import time
import cv2
from src.furniture import FurnitureItem


class RoomTemplates:
    """Curated multi-item 3D room presets with coordinated positions, angles, scales, and colors."""

    PRESETS = {
        "salon": {
            "title": "Modern Salon",
            "items": [
                {
                    "name": "Modern Hali",
                    "obj_file": "rugRectangle.obj",
                    "pos": [640, 485],
                    "scale": 210.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]  # Warm Beige
                },
                {
                    "name": "Tasarim Kanepe",
                    "obj_file": "loungeDesignSofa.obj",
                    "pos": [530, 400],
                    "scale": 155.0,
                    "rotation_y": 215.0,
                    "custom_color": [220, 110, 40]   # Royal Blue
                },
                {
                    "name": "Cam Sehpa",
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
                    "custom_color": [45, 45, 215]    # Ruby Red (facing coffee table)
                },
                {
                    "name": "Ayakli Lamba",
                    "obj_file": "lampRoundFloor.obj",
                    "pos": [380, 395],
                    "scale": 145.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]
                },
                {
                    "name": "Saksi Bitkisi",
                    "obj_file": "pottedPlant.obj",
                    "pos": [890, 410],
                    "scale": 105.0,
                    "rotation_y": 215.0,
                    "custom_color": [50, 160, 45]
                }
            ]
        },
        "ofis": {
            "title": "Calisma Odasi",
            "items": [
                {
                    "name": "Yuvarlak Hali",
                    "obj_file": "rugRound.obj",
                    "pos": [640, 485],
                    "scale": 195.0,
                    "rotation_y": 215.0,
                    "custom_color": [50, 50, 50]     # Charcoal
                },
                {
                    "name": "Acik Kitaplik",
                    "obj_file": "bookcaseOpen.obj",
                    "pos": [430, 395],
                    "scale": 145.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]
                },
                {
                    "name": "Calisma Masasi",
                    "obj_file": "desk.obj",
                    "pos": [610, 440],
                    "scale": 145.0,
                    "rotation_y": 215.0,
                    "custom_color": None
                },
                {
                    "name": "Ofis Koltugu",
                    "obj_file": "chairDesk.obj",
                    "pos": [665, 495],
                    "scale": 115.0,
                    "rotation_y": 35.0,              # Facing desk
                    "custom_color": [220, 110, 40]
                },
                {
                    "name": "Konfor Koltuk",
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
            "title": "Yatak Odasi",
            "items": [
                {
                    "name": "Yatak Halisi",
                    "obj_file": "rugRounded.obj",
                    "pos": [640, 490],
                    "scale": 220.0,
                    "rotation_y": 215.0,
                    "custom_color": [175, 215, 235]
                },
                {
                    "name": "Kapili Gardirop",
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
                    "name": "Cift Kisilik Yatak",
                    "obj_file": "bedDouble.obj",
                    "pos": [640, 445],
                    "scale": 165.0,
                    "rotation_y": 215.0,
                    "custom_color": [220, 110, 40]
                },
                {
                    "name": "Sag Komodin",
                    "obj_file": "cabinetBedDrawerTable.obj",
                    "pos": [760, 470],
                    "scale": 68.0,
                    "rotation_y": 215.0,
                    "custom_color": None
                },
                {
                    "name": "Saksi Bitkisi",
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
    def load_preset(cls, preset_key, models_dir, top_down_mode=False):
        """Instantiates and returns a list of FurnitureItem objects for the given preset key."""
        preset = cls.PRESETS.get(preset_key)
        if not preset:
            return [], "Bilinmeyen Sablon"

        items = []
        for data in preset["items"]:
            obj_path = os.path.join(models_dir, data["obj_file"])
            if os.path.exists(obj_path):
                items.append(FurnitureItem.from_dict(data, models_dir, top_down_mode=top_down_mode))
        return items, preset["title"]


class SceneHistory:
    """Manages Undo history snapshots and JSON file persistence."""
    def __init__(self, base_dir, max_steps=25):
        self.base_dir = base_dir
        self.max_steps = max_steps
        self.undo_stack = []
        self.designs_dir = os.path.join(base_dir, "designs")
        self.snapshots_dir = os.path.join(base_dir, "snapshots")
        self.default_save_path = os.path.join(self.designs_dir, "kayitli_oda.json")

    def push_undo(self, scene_items, room=None):
        """Saves current scene state onto the undo stack before a mutating operation."""
        state = {
            "items": [it.to_dict() for it in scene_items],
            "room": room.to_dict() if room else None
        }
        # Avoid pushing duplicate consecutive states
        if self.undo_stack and self.undo_stack[-1] == state:
            return
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_steps:
            self.undo_stack.pop(0)

    def pop_undo(self, models_dir, top_down_mode=False, room=None):
        """Restores and returns the previous scene_items list from the undo stack, or None if empty."""
        if not self.undo_stack:
            return None
        state = self.undo_stack.pop()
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

    def save_to_disk(self, scene_items, room=None):
        """Saves current scene to designs/kayitli_oda.json."""
        os.makedirs(self.designs_dir, exist_ok=True)
        payload = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "item_count": len(scene_items),
            "room": room.to_dict() if room else None,
            "items": [it.to_dict() for it in scene_items]
        }
        with open(self.default_save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return self.default_save_path

    def load_from_disk(self, models_dir, top_down_mode=False, room=None):
        """Loads scene from designs/kayitli_oda.json if it exists."""
        if not os.path.exists(self.default_save_path):
            return None
        with open(self.default_save_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if room and payload.get("room"):
            room.from_dict(payload["room"])
        items_data = payload.get("items", [])
        return [
            FurnitureItem.from_dict(d, models_dir, top_down_mode=top_down_mode)
            for d in items_data
            if os.path.exists(os.path.join(models_dir, d["obj_file"]))
        ]

    def export_snapshot(self, base_canvas, scene_items, top_down_mode=False):
        """Renders a clean, HUD-free architectural image of the room and saves to snapshots/."""
        os.makedirs(self.snapshots_dir, exist_ok=True)
        clean_frame = base_canvas.copy()

        sorted_scene = sorted(scene_items, key=lambda it: (0 if it.is_floor_item else 1, it.pos[1]))
        for it in sorted_scene:
            was_grabbed = it.is_grabbed
            it.is_grabbed = False
            it.render(clean_frame, top_down_mode=top_down_mode)
            it.is_grabbed = was_grabbed

        # Subtle watermark badge in bottom-right corner
        h, w = clean_frame.shape[:2]
        mode_tag = "2B KAT PLANI" if top_down_mode else "3B STUDIO RENDER"
        stamp = f"InteriorAR Studio  |  {mode_tag}"
        cv2.putText(clean_frame, stamp, (w - 310, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 210, 230), 1, cv2.LINE_AA)

        fname = f"tasarim_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out_path = os.path.join(self.snapshots_dir, fname)
        cv2.imwrite(out_path, clean_frame)
        return fname
