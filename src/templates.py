"""
Sahne Geçmişi ve Kayıt Modülü
Geri/İleri Al (Undo/Redo) yığınını, tek dosyalı JSON kaydet/yükle işlemlerini
ve arayüzsüz temiz fotoğraf çıktısını (snapshot) yönetir.
"""

import json
import os
import time
import cv2
from src.furniture import FurnitureItem, render_scene_items
from src.text_renderer import put_text


class SceneHistory:
    """Undo/Redo geçmişini, tek dosyalı JSON kaydını ve temiz fotoğraf çıktısını yönetir."""

    def __init__(self, base_dir, max_steps=30, room_id="standart"):
        self.base_dir = base_dir
        self.max_steps = max_steps
        self.room_id = room_id or "standart"
        self.undo_stack = []
        self.redo_stack = []
        self.designs_dir = os.path.join(base_dir, "designs")
        self.snapshots_dir = os.path.join(base_dir, "snapshots")
        self.default_save_path = self.get_save_path(base_dir, self.room_id)

    @staticmethod
    def get_save_path(base_dir, room_id="standart"):
        """Oda kimliğine göre kayıt dosyası yolunu döner (standart oda için kayitli_oda.json)."""
        rid = room_id or "standart"
        fname = "kayitli_oda.json" if rid == "standart" else f"kayitli_{rid}.json"
        return os.path.join(base_dir, "designs", fname)

    @classmethod
    def has_saved_design(cls, base_dir, room_id="standart"):
        """Verilen oda için kayıtlı bir tasarım dosyası bulunup bulunmadığını döner."""
        return os.path.exists(cls.get_save_path(base_dir, room_id))

    @staticmethod
    def _serialize_state(scene_items):
        return {
            "items": [it.to_dict() for it in scene_items],
        }

    def push_undo(self, scene_items, clear_redo=True):
        """Değişiklik öncesinde güncel sahne durumunu Undo yığınına kaydeder."""
        state = self._serialize_state(scene_items)
        if self.undo_stack and self.undo_stack[-1] == state:
            return
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_steps:
            self.undo_stack.pop(0)
        if clear_redo:
            self.redo_stack.clear()

    def _step_history(self, pop_stack, push_stack, models_dir, current_items):
        if not pop_stack:
            return None
        if current_items is not None:
            curr_state = self._serialize_state(current_items)
            push_stack.append(curr_state)
            if len(push_stack) > self.max_steps:
                push_stack.pop(0)
        state = pop_stack.pop()
        return self._restore_state(state, models_dir)

    def pop_undo(self, models_dir, current_items=None):
        """Undo yığınından bir önceki sahneyi geri yükler ve mevcut sahneyi Redo yığınına atar."""
        return self._step_history(self.undo_stack, self.redo_stack, models_dir, current_items)

    def pop_redo(self, models_dir, current_items=None):
        """Redo yığınından bir sonraki sahneyi geri yükler."""
        return self._step_history(self.redo_stack, self.undo_stack, models_dir, current_items)

    @staticmethod
    def _restore_state(state, models_dir):
        items_data = state if isinstance(state, list) else state.get("items", [])
        return [
            FurnitureItem.from_dict(d, models_dir)
            for d in items_data
            if isinstance(d, dict) and "obj_file" in d and os.path.exists(os.path.join(models_dir, d["obj_file"]))
        ]

    def save_to_disk(self, scene_items, room=None):
        """Mevcut sahneyi oda profiline ait JSON dosyasına kaydeder."""
        os.makedirs(self.designs_dir, exist_ok=True)
        payload = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "room_id": getattr(room, "room_id", self.room_id),
            "room_name": room.current_size["name"] if room is not None else self.room_id,
            "item_count": len(scene_items),
            "items": [it.to_dict() for it in scene_items],
        }
        with open(self.default_save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return self.default_save_path

    def load_from_disk(self, models_dir):
        """Kayıtlı JSON dosyasını okuyup sahneyi yükler; dosya yoksa veya bozuksa None döner."""
        if not os.path.exists(self.default_save_path):
            return None
        try:
            with open(self.default_save_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            return self._restore_state(payload, models_dir)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def export_snapshot(self, base_canvas, scene_items, room=None):
        """HUD ve imleç olmadan temiz 3B stüdyo görüntüsünü snapshots/ klasörüne kaydeder."""
        os.makedirs(self.snapshots_dir, exist_ok=True)
        clean_frame = base_canvas.copy()

        saved_grabbed = [it.is_grabbed for it in scene_items]
        for it in scene_items:
            it.is_grabbed = False
        render_scene_items(clean_frame, scene_items, room=room)
        for it, was_g in zip(scene_items, saved_grabbed):
            it.is_grabbed = was_g

        h, w = clean_frame.shape[:2]
        room_lbl = room.preset["title"].upper() if room is not None and hasattr(room, "preset") else "3B STÜDYO"
        stamp = f"InteriorAR Studio  |  {room_lbl}  |  {len(scene_items)} Eşya"
        put_text(clean_frame, stamp, (w - 390, h - 18), 0.45, (180, 210, 230), 1)

        fname = f"tasarim_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out_path = os.path.join(self.snapshots_dir, fname)
        cv2.imwrite(out_path, clean_frame)
        return fname
