"""Tasarım kayıtları ve dışa aktarma eylemleri."""

import os

class StudioFileActions:
    def _action_cycle_slot(self):
        new_slot = self.history.cycle_slot()
        self.set_status(f"KAYIT YUVASI DEĞİŞTİ: Slot {new_slot} aktif (KAYDET/YÜKLE hazır)", "INFO")

    def _action_save(self):
        save_path = self.history.save_to_disk(
            self.scene_items, room=self.room, top_down_mode=self.top_down_mode, ar_camera_mode=self.ar_camera_mode
        )
        rel_path = os.path.relpath(save_path, self.base_dir)
        self.set_status(
            f"KAYDEDİLDİ (Slot {self.history.active_slot}): '{rel_path}' dosyasına kaydedildi ({len(self.scene_items)} eşya).",
            "SUCCESS",
        )

    def _action_load(self):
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

    def _action_snapshot(self, current_bg_canvas, raw_frame):
        snap_bg = (
            self.room.decorate_ar_camera_frame(raw_frame, show_stamp=False)
            if (self.ar_camera_mode and self.has_camera and raw_frame is not None)
            else current_bg_canvas
        )
        snap_name = self.history.export_snapshot(
            snap_bg, self.scene_items, top_down_mode=self.top_down_mode, room=self.room, ar_camera_mode=self.ar_camera_mode
        )
        self.set_status(f"FOTOĞRAF ÇEKİLDİ: 'snapshots/{snap_name}' kaydedildi!", "SUCCESS")

    def _action_export_bom(self):
        out_path, _, uniq_cnt, tot_cnt = self.history.export_bom(self.scene_items, room=self.room)
        rel_path = os.path.relpath(out_path, self.base_dir)
        self.set_status(f"LİSTE DIŞA AKTARILDI: '{rel_path}' ({uniq_cnt} kalem / {tot_cnt} adet)", "SUCCESS")
