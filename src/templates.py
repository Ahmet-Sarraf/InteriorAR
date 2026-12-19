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
    """Undo/Redo geçmişini, oda/paket bazlı JSON kaydını ve temiz fotoğraf çıktısını yönetir."""

    def __init__(self, base_dir, max_steps=30, room_id="standart", package_id=None):
        self.base_dir = base_dir
        self.max_steps = max_steps
        self.room_id = room_id or "standart"
        self.package_id = package_id
        self.undo_stack = []
        self.redo_stack = []
        self.designs_dir = (
            os.path.join(base_dir, "designs", "packages", package_id)
            if package_id
            else os.path.join(base_dir, "designs")
        )
        self.snapshots_dir = os.path.join(base_dir, "snapshots")
        self.default_save_path = self.get_save_path(base_dir, self.room_id, package_id=self.package_id)

    @staticmethod
    def get_save_path(base_dir, room_id="standart", package_id=None):
        """Oda ve opsiyonel ev paketi kimliğine göre kayıt dosyası yolunu döner."""
        rid = room_id or "standart"
        if package_id:
            return os.path.join(base_dir, "designs", "packages", package_id, f"kayitli_{rid}.json")
        fname = "kayitli_oda.json" if rid == "standart" else f"kayitli_{rid}.json"
        return os.path.join(base_dir, "designs", fname)

    @classmethod
    def has_saved_design(cls, base_dir, room_id="standart", package_id=None):
        """Verilen oda (ve varsa ev paketi) için kayıtlı bir tasarım dosyası bulunup bulunmadığını döner."""
        return os.path.exists(cls.get_save_path(base_dir, room_id, package_id=package_id))

    @classmethod
    def read_saved_summary(cls, base_dir, room_id="standart", package_id=None):
        """Kayıtlı oda dosyasının geçerliliğini, eşya sayısını ve tarihini güvenli biçimde okur."""
        path = cls.get_save_path(base_dir, room_id, package_id=package_id)
        if not os.path.exists(path):
            return {"saved": False, "item_count": 0, "saved_at": ""}
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if not isinstance(payload, (list, dict)):
                return {"saved": False, "item_count": 0, "saved_at": ""}
            items = payload if isinstance(payload, list) else payload.get("items", [])
            if not isinstance(items, list):
                return {"saved": False, "item_count": 0, "saved_at": ""}
            saved_at = payload.get("saved_at", "") if isinstance(payload, dict) else ""
            return {
                "saved": True,
                "item_count": len(items),
                "saved_at": saved_at if isinstance(saved_at, str) else "",
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return {"saved": False, "item_count": 0, "saved_at": ""}

    @staticmethod
    def _serialize_state(scene_items):
        """Sahnedeki tüm mobilyaları Undo/Redo yığınında saklanabilir sözlük yapısına çevirir."""
        return {
            "items": [it.to_dict() for it in scene_items],
        }

    def push_undo(self, scene_items, clear_redo=True):
        """Değişiklik öncesinde güncel sahne durumunu Undo yığınına kaydeder."""
        state = self._serialize_state(scene_items)
        # Art arda özdeş anlık görüntülerin yığını şişirmesini engelle
        if self.undo_stack and self.undo_stack[-1] == state:
            return
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_steps:
            self.undo_stack.pop(0)
        if clear_redo:
            self.redo_stack.clear()

    def _step_history(self, pop_stack, push_stack, models_dir, current_items):
        """Undo ve Redo geçişlerinin ortak yığın değişimi ve sahne geri yükleme adımını yürütür."""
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
        """Serileştirilmiş sahne verisinden yalnızca diskte modeli mevcut olan mobilyaları yeniden oluşturur."""
        items_data = state if isinstance(state, list) else state.get("items", [])
        return [
            FurnitureItem.from_dict(d, models_dir)
            for d in items_data
            if isinstance(d, dict) and "obj_file" in d and os.path.exists(os.path.join(models_dir, d["obj_file"]))
        ]

    def save_to_disk(self, scene_items, room=None):
        """Mevcut sahneyi oda/paket profiline ait JSON dosyasına kaydeder."""
        save_dir = os.path.dirname(self.default_save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        payload = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "package_id": self.package_id,
            "room_id": getattr(room, "room_id", self.room_id),
            "room_name": room.current_size["name"] if room is not None else self.room_id,
            "item_count": len(scene_items),
            "items": [it.to_dict() for it in scene_items],
        }
        with open(self.default_save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        if self.package_id:
            self._touch_package_meta()
        return self.default_save_path

    def _touch_package_meta(self):
        """Ev paketi içindeki bir oda kaydedildiğinde paketin meta.json 'updated_at' tarihini günceller."""
        meta_path = os.path.join(os.path.dirname(self.default_save_path), "meta.json")
        if not os.path.exists(meta_path):
            return
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict):
                meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M")
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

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

        # Fotoğraf çıktısında seçim tel kafesi/rozetleri görünmesin diye tutma bayrağını geçici sıfırla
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
