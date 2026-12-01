"""
Şablonlar ve Sahne Geçmişi Modülü
Hazır iç mekan şablonlarını (Modern Salon, Çalışma Odası, Yatak Odası), çok yuvalı
JSON kaydet/yükle işlemlerini, Geri/İleri Al (Undo/Redo) yığınını ve fotoğraf/CSV çıktısını yönetir.
"""

import csv
import json
import os
import time
import cv2
from src.catalog import determine_category
from src.furniture import FurnitureItem, render_scene_items
from src.room import VirtualRoom
from src.text_renderer import put_text


def _load_presets():
    """assets/presets.json dosyasından hazır oda şablonlarını yükler."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    presets_path = os.path.join(base_dir, "assets", "presets.json")
    if not os.path.exists(presets_path):
        return {}
    with open(presets_path, "r", encoding="utf-8") as f:
        return json.load(f)


class RoomTemplates:
    """Konum, açı, ölçek ve renkleri uyumlu hazır 3B oda şablonlarını sağlar."""

    PRESETS = _load_presets()

    @classmethod
    def load_preset(cls, preset_key, models_dir, top_down_mode=False, room=None, ar_camera_mode=False):
        """
        Verilen şablon anahtarı için FurnitureItem listesini ve başlığını oluşturur.
        Şablon koordinatları Standart Salon ve 215° referans açısından tanımlandığı için,
        oda döndürülmüşse, boyutu farklıysa veya 2B/AR modundaysa (u, v) üzerinden dönüştürür.
        """
        preset = cls.PRESETS.get(preset_key)
        if not preset:
            return [], "Bilinmeyen Şablon"

        items = [
            FurnitureItem.from_dict(data, models_dir, top_down_mode=False)
            for data in preset["items"]
            if os.path.exists(os.path.join(models_dir, data["obj_file"]))
        ]

        if room is None:
            if top_down_mode:
                for it in items:
                    it.rotation_x = 89.0
            return items, preset["title"]

        ref_room = VirtualRoom(size_idx=0, view_angle_idx=0)
        scale_ratio = room.get_px_per_meter() / max(1.0, ref_room.get_px_per_meter())
        needs_remap = (
            top_down_mode
            or ar_camera_mode
            or (room.size_idx != 0)
            or (room.view_angle_idx != 0)
        )

        if needs_remap:
            pitch_to, _ = room.get_effective_view_params(ar_camera_mode)
            for it in items:
                off_ref = it.get_ground_offset_y(top_down_mode=False, pitch_deg=16.0)
                u, v = ref_room.screen_to_room_uv(
                    it.pos[0], it.pos[1] + off_ref, top_down_mode=False
                )
                if scale_ratio != 1.0:
                    it.scale = max(45.0, min(350.0, it.scale * scale_ratio))
                    it.elevation_px = float(it.elevation_px) * scale_ratio
                lim = 0.49 if it.is_wall_item else 0.46
                u = max(-lim, min(lim, u))
                v = max(-lim, min(lim, v))
                off_to = it.get_ground_offset_y(top_down_mode=top_down_mode, pitch_deg=pitch_to)
                gx_out, gy_out = room.room_uv_to_screen(
                    u, v, top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode
                )
                it.pos[0] = float(gx_out)
                it.pos[1] = float(gy_out - off_to)
                it.rotation_x = 89.0 if top_down_mode else float(pitch_to)

        return items, preset["title"]


class SceneHistory:
    """Undo/Redo geçmişini, 3 yuvalı JSON kaydını ve temiz görüntü/CSV dışa aktarımını yönetir."""

    def __init__(self, base_dir, max_steps=30):
        self.base_dir = base_dir
        self.max_steps = max_steps
        self.undo_stack = []
        self.redo_stack = []
        self.active_slot = 1
        self.designs_dir = os.path.join(base_dir, "designs")
        self.snapshots_dir = os.path.join(base_dir, "snapshots")
        self.exports_dir = os.path.join(base_dir, "exports")
        self.default_save_path = os.path.join(self.designs_dir, "kayitli_oda.json")

    def cycle_slot(self):
        """Aktif kayıt yuvasını 1 -> 2 -> 3 -> 1 şeklinde değiştirir."""
        self.active_slot = (self.active_slot % 3) + 1
        return self.active_slot

    def get_slot_path(self, slot=None):
        """Seçili kayıt yuvasına ait JSON dosya yolunu döner."""
        s = slot if slot is not None else self.active_slot
        if s == 1:
            return self.default_save_path
        return os.path.join(self.designs_dir, f"kayitli_oda_slot{s}.json")

    @staticmethod
    def _mode_tag(top_down_mode=False, ar_camera_mode=False):
        if top_down_mode:
            return "2d"
        if ar_camera_mode:
            return "ar"
        return "3d"

    def _serialize_state(self, scene_items, room=None, top_down_mode=False, ar_camera_mode=False):
        return {
            "view_mode": self._mode_tag(top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode),
            "items": [it.to_dict() for it in scene_items],
            "room": room.to_dict() if room else None
        }

    def push_undo(self, scene_items, room=None, clear_redo=True, top_down_mode=False, ar_camera_mode=False):
        """Değişiklik öncesinde güncel sahne durumunu Undo yığınına kaydeder."""
        state = self._serialize_state(
            scene_items, room=room, top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode
        )
        if self.undo_stack and self.undo_stack[-1] == state:
            return
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_steps:
            self.undo_stack.pop(0)
        if clear_redo:
            self.redo_stack.clear()

    def _step_history(self, pop_stack, push_stack, models_dir, top_down_mode, room, current_items, ar_camera_mode):
        if not pop_stack:
            return None
        if current_items is not None:
            curr_state = self._serialize_state(
                current_items, room=room, top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode
            )
            push_stack.append(curr_state)
            if len(push_stack) > self.max_steps:
                push_stack.pop(0)
        state = pop_stack.pop()
        return self._restore_state(
            state, models_dir, top_down_mode=top_down_mode, room=room, ar_camera_mode=ar_camera_mode
        )

    def pop_undo(self, models_dir, top_down_mode=False, room=None, current_items=None, ar_camera_mode=False):
        """Undo yığınından bir önceki sahneyi geri yükler ve mevcut sahneyi Redo yığınına atar."""
        return self._step_history(
            self.undo_stack, self.redo_stack, models_dir, top_down_mode, room, current_items, ar_camera_mode
        )

    def pop_redo(self, models_dir, top_down_mode=False, room=None, current_items=None, ar_camera_mode=False):
        """Redo yığınından bir sonraki sahneyi geri yükler."""
        return self._step_history(
            self.redo_stack, self.undo_stack, models_dir, top_down_mode, room, current_items, ar_camera_mode
        )

    @staticmethod
    def _restore_state(state, models_dir, top_down_mode=False, room=None, ar_camera_mode=False):
        if isinstance(state, list):
            items_data = state
            saved_mode = "3d"
        else:
            items_data = state.get("items", [])
            saved_mode = state.get("view_mode", "3d")
            if room and state.get("room"):
                room.from_dict(state["room"])

        items = [
            FurnitureItem.from_dict(d, models_dir, top_down_mode=top_down_mode)
            for d in items_data
            if os.path.exists(os.path.join(models_dir, d["obj_file"]))
        ]
        if not top_down_mode and ar_camera_mode and room is not None:
            for it in items:
                it.rotation_x = float(room.ar_pitch)

        saved_td = (saved_mode == "2d")
        saved_ar = (saved_mode == "ar")
        if room is not None and (saved_td != top_down_mode or saved_ar != ar_camera_mode):
            room.convert_scene_positions(
                items,
                from_top_down=saved_td,
                to_top_down=top_down_mode,
                from_ar=saved_ar,
                to_ar=ar_camera_mode,
            )
        return items

    def save_to_disk(self, scene_items, room=None, slot=None, top_down_mode=False, ar_camera_mode=False):
        """Mevcut sahneyi aktif kayıt yuvasına JSON olarak yazar."""
        os.makedirs(self.designs_dir, exist_ok=True)
        target_path = self.get_slot_path(slot)
        payload = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "slot": slot if slot is not None else self.active_slot,
            "view_mode": self._mode_tag(top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode),
            "item_count": len(scene_items),
            "room": room.to_dict() if room else None,
            "items": [it.to_dict() for it in scene_items]
        }
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return target_path

    def load_from_disk(self, models_dir, top_down_mode=False, room=None, slot=None, ar_camera_mode=False):
        """Aktif kayıt yuvasındaki JSON dosyasını okuyup sahneyi yükler."""
        target_path = self.get_slot_path(slot)
        if not os.path.exists(target_path):
            return None
        with open(target_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return self._restore_state(
            payload, models_dir, top_down_mode=top_down_mode, room=room, ar_camera_mode=ar_camera_mode
        )

    def export_snapshot(self, base_canvas, scene_items, top_down_mode=False, room=None, ar_camera_mode=False):
        """HUD ve imleç olmadan temiz mimari sahne görüntüsünü snapshots/ klasörüne kaydeder."""
        os.makedirs(self.snapshots_dir, exist_ok=True)
        clean_frame = base_canvas.copy()
        room_yaw = room.camera_yaw if room is not None else 215.0
        target_pitch = room.ar_pitch if (ar_camera_mode and room is not None) else 16.0

        saved_grabbed = [it.is_grabbed for it in scene_items]
        for it in scene_items:
            it.is_grabbed = False
        render_scene_items(
            clean_frame,
            scene_items,
            top_down_mode=top_down_mode,
            target_pitch=target_pitch,
            room_yaw=room_yaw,
            room=room,
            ar_camera_mode=ar_camera_mode,
        )
        for it, was_g in zip(scene_items, saved_grabbed):
            it.is_grabbed = was_g

        h, w = clean_frame.shape[:2]
        mode_tag = "CANLI AR RENDER" if ar_camera_mode else ("2B KAT PLANI" if top_down_mode else "3B STÜDYO RENDER")
        stamp = f"InteriorAR Studio  |  {mode_tag}  |  {len(scene_items)} Eşya"
        put_text(clean_frame, stamp, (w - 360, h - 18), 0.45, (180, 210, 230), 1)

        fname = f"tasarim_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out_path = os.path.join(self.snapshots_dir, fname)
        cv2.imwrite(out_path, clean_frame)
        return fname

    def export_bom(self, scene_items, room=None):
        """
        Sahnedeki eşyaları metrik boyutları (cm), adetleri, yerleşim türü ve renk koduyla
        gruplayarak exports/ klasörüne CSV malzeme listesi olarak aktarır.
        """
        os.makedirs(self.exports_dir, exist_ok=True)
        fname = f"malzeme_listesi_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        out_path = os.path.join(self.exports_dir, fname)

        area_m2 = round(float(room.current_size["w_m"]) * float(room.current_size["d_m"]), 1) if room is not None else 0.0
        room_name = room.current_size["name"] if room is not None else "Standart"

        grouped = {}
        for it in scene_items:
            w_cm, d_cm, h_cm = it.get_metric_dimensions_cm(room)
            if it.is_floor_item:
                place = "Zemin (Halı)"
            elif it.is_ceiling_item:
                place = "Tavan"
            elif it.is_wall_item:
                place = "Duvar"
            elif it.is_tabletop_item and it.elevation_px > 5.0:
                place = "Masaüstü"
            else:
                place = "Zemin"

            if it.custom_color is not None:
                b, g, r = [int(c) for c in it.custom_color]
                color_str = f"#{r:02x}{g:02x}{b:02x}"
            else:
                color_str = "Orijinal"

            cat = determine_category(os.path.splitext(os.path.basename(it.obj_path))[0])
            key = (it.name, cat, w_cm, d_cm, h_cm, place, color_str)
            grouped[key] = grouped.get(key, 0) + 1

        with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Sıra", "Ürün Adı", "Kategori", "Adet",
                "Genişlik (cm)", "Derinlik (cm)", "Yükseklik (cm)",
                "Yerleşim", "Renk", "Oda", "Oda Alanı (m²)"
            ])
            for idx, ((name, cat, w_cm, d_cm, h_cm, place, color_str), qty) in enumerate(grouped.items(), start=1):
                writer.writerow([idx, name, cat, qty, w_cm, d_cm, h_cm, place, color_str, room_name, area_m2])

        return out_path, fname, len(grouped), len(scene_items)
