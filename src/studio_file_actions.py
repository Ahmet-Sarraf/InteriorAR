"""Tasarım kaydetme, yükleme ve fotoğraf çıktısı eylemleri."""

import os


class StudioFileActions:
    def _action_save(self):
        save_path = self.history.save_to_disk(self.scene_items, room=self.room)
        rel_path = os.path.relpath(save_path, self.base_dir)
        self.set_status(
            f"KAYDEDİLDİ: '{rel_path}' dosyasına kaydedildi ({len(self.scene_items)} eşya).",
            "SUCCESS",
        )

    def _action_load(self):
        loaded = self.history.load_from_disk(self.models_dir)
        if loaded is not None:
            self.push_undo()
            self.scene_items = loaded
            self._clear_hold_and_cooldowns()
            self.menu_open = False
            self.active_menu_item = self.scene_items[-1] if self.scene_items else None
            self.set_status(
                f"YÜKLENDİ: Kayıtlı oda sahneye yüklendi ({len(self.scene_items)} eşya).",
                "SUCCESS",
            )
        else:
            self.set_status(
                "UYARI: Kayıtlı oda bulunamadı veya okunamadı (Önce KAYDET ile kaydedin).",
                "WARNING",
            )

    def _action_snapshot(self, current_bg_canvas):
        snap_name = self.history.export_snapshot(current_bg_canvas, self.scene_items, room=self.room)
        self.set_status(f"FOTOĞRAF ÇEKİLDİ: 'snapshots/{snap_name}' kaydedildi!", "SUCCESS")
