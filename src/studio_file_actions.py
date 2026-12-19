"""
Stüdyo Dosya Eylemleri Modülü
Aktif oda tasarımını diske kaydetme, diskten geri yükleme ve anlık yüksek
çözünürlüklü fotoğraf (snapshot) çıktısı alma işlemlerini sağlar.
"""

import os


class StudioFileActions:
    """StudioController için kaydetme, yükleme ve fotoğraf çıktısı karışım sınıfı."""

    def _action_save(self):
        """Sahnedeki tüm mobilyaları ve oda bilgisini JSON kayıt dosyasına yazar."""
        save_path = self.history.save_to_disk(self.scene_items, room=self.room)
        rel_path = os.path.relpath(save_path, self.base_dir)
        self.set_status(
            f"KAYDEDİLDİ: '{rel_path}' dosyasına kaydedildi ({len(self.scene_items)} eşya).",
            "SUCCESS",
        )

    def _action_load(self):
        """Diskteki kayıtlı oda düzenini yükler; geri alınabilmesi için önceki sahneyi geçmişe ekler."""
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
        """Mevcut sahneyi arka plan tuvaliyle birleştirip `snapshots/` klasörüne PNG olarak kaydeder."""
        snap_name = self.history.export_snapshot(current_bg_canvas, self.scene_items, room=self.room)
        self.set_status(f"FOTOĞRAF ÇEKİLDİ: 'snapshots/{snap_name}' kaydedildi!", "SUCCESS")
