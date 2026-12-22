"""
Stüdyo Sahne ve Geçmiş Eylemleri Modülü
Mobilya ekleme, çoğaltma, bırakma/silme, duvar montajı geçişi, palet menüsü
eylemleri ve geri/ileri al (undo/redo) adımlarını yönetir.
"""

import time
from src.furniture import FurnitureItem


class StudioSceneActions:
    """StudioController için sahne eşyası düzenleme ve geçmiş yönetimi karışım sınıfı."""

    def _action_delete_item(self):
        """Elde tutulan veya son seçili kilitli olmayan mobilyayı geri alınabilir biçimde sahneden kaldırır."""
        target_del = self.held_item if self.held_item is not None else self.active_menu_item
        if target_del is not None and target_del in self.scene_items:
            if target_del.is_locked:
                self.set_status(f"KİLİTLİ: {target_del.name} silinmeden önce menüden kilidi açın.", "WARNING")
            else:
                self.push_undo()
                deleted_name = target_del.name
                self.dropped_cooldowns.pop(target_del, None)
                self.scene_items.remove(target_del)
                self.held_item = None
                self.grabbed_via_pinch = False
                self._held_spawned_fresh = False
                self._grab_cursor_origin = None
                self._prev_drag_cursor = None
                self._carried_surface_items = []
                self._last_valid_hold_pos = None
                self.menu_open = False
                self.active_menu_item = self.scene_items[-1] if self.scene_items else None
                self.set_status(f"SİLİNDİ: {deleted_name} sahneden kaldırıldı (GERİ AL ile geri alabilirsiniz).", "SUCCESS")
        else:
            self.set_status("SİL: Silinecek seçili bir eşya yok.", "WARNING")

    def _action_clone_item(self):
        """Seçili veya en son etkileşime girilen mobilyayı boyutu ve yönüyle klonlayıp ele alır."""
        target = self.held_item if self.held_item is not None else self.active_menu_item
        if (target is None or target not in self.scene_items) and self.scene_items:
            target = self.scene_items[-1]
        if target is not None and target in self.scene_items:
            self.clone_and_hold(
                target,
                offset=(55, 22),
                cursor_pt=None,
                msg_suffix="İstediğiniz yere götürüp çimdikle bırakın.",
            )
        else:
            self.set_status("KOPYALA: Klonlanacak bir mobilya yok.", "WARNING")

    def _action_clear_room(self):
        """Sahnedeki tüm eşyaları temizler ve işlemi geri al yığınına kaydeder."""
        if self.scene_items:
            self.push_undo()
            self.scene_items = []
            self._clear_hold_and_cooldowns()
            self.menu_open = False
            self.active_menu_item = None
            self.set_status("BOŞ ODA: Sahnedeki tüm eşyalar temizlendi (GERİ AL ile geri alabilirsiniz).", "INFO")

    def _action_step_history(self, action_id):
        """Geri al (`undo`) veya ileri al (`redo`) yığınından sahne durumunu geri yükler."""
        fn = self.history.pop_undo if action_id == "undo" else self.history.pop_redo
        restored = fn(self.models_dir, current_items=self.scene_items)
        if restored is not None:
            self.scene_items = restored
            self._clear_hold_and_cooldowns()
            self.menu_open = False
            self.active_menu_item = self.scene_items[-1] if self.scene_items else None
            msg = (
                f"GERİ ALINDI: Önceki sahne durumuna dönüldü ({len(self.scene_items)} eşya)."
                if action_id == "undo"
                else f"İLERİ ALINDI: Sonraki sahne durumuna geçildi ({len(self.scene_items)} eşya)."
            )
            self.set_status(msg, "SUCCESS")
        else:
            empty_msg = "GERİ AL: Geri alınacak işlem bulunamadı." if action_id == "undo" else "İLERİ AL: İleri alınacak işlem bulunamadı."
            self.set_status(empty_msg, "WARNING")

    def _clear_hold_and_cooldowns(self):
        """Aktif sürükleme durumunu, taşınan yüzey eşyalarını ve bırakma soğuma tablosunu sıfırlar."""
        self.held_item = None
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = False
        self._grab_cursor_origin = None
        self._prev_drag_cursor = None
        self._carried_surface_items = []
        self._last_valid_hold_pos = None
        self.dropped_cooldowns.clear()

    def clone_and_hold(self, source_item, offset=(45, 25), cursor_pt=None, msg_suffix="Bırakmak için çimdik yapın."):
        """Seçili mobilyanın boyutu, yönü, rengi ve duvar durumunu koruyarak bağımsız kopyasını üretip ele alır."""
        if source_item is None or source_item not in self.scene_items:
            return
        self.push_undo()
        cloned = source_item.clone(offset=offset)
        # Oda sınırları dışına taşmaması için başlangıç konumunu duvar açısını bozmadan oda içine kırp
        if not cloned.is_wall_item and self.room is not None:
            g_off = cloned.get_ground_offset_y(pitch_deg=16.0)
            cx, cy = self.room.clamp_position(cloned.pos[0], cloned.pos[1], ground_offset_y=g_off)
            cloned.pos[0], cloned.pos[1] = cx, cy

        self.scene_items.append(cloned)
        self.held_item = cloned
        self.active_menu_item = cloned
        self.grabbed_at_time = time.time()
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = True
        self._grab_cursor_origin = cursor_pt
        self._prev_drag_cursor = cursor_pt
        self._carried_surface_items = []
        self._last_valid_hold_pos = (float(cloned.pos[0]), float(cloned.pos[1]))

        # Araç çubuğu gibi üst kenardan klonlandıysa eşyayı duvara zıplatmadan doğal ofsetle takip ettir
        if cursor_pt is not None and cursor_pt[1] >= 145:
            self.offset_x = float(cloned.pos[0]) - float(cursor_pt[0])
            self.offset_y = cloned.get_visual_anchor_y() - float(cursor_pt[1])
        else:
            self.offset_x = 0.0
            self.offset_y = 0.0

        self.menu_open = False
        pct = int(round((float(cloned.scale) / 135.0) * 100.0))
        deg = int(round(float(cloned.rotation_y))) % 360
        self.set_status(f"KLONLANDI: {cloned.name} (Boyut: %{pct}, Yön: {deg}°) - {msg_suffix}", "HOLDING")

    def release_held_item(self, allow_trash=True, cursor_pt=None):
        """Tutulan mobilyayı odaya sabitler veya çöp kutusu üzerindeyse sahneden siler."""
        if self.held_item is None:
            return
        if allow_trash and self.trash_can.contains_point(cursor_pt):
            # Yeni eklenen/kopyalanan eşya direkt çöpe atılırsa geri alınca çöp üstünde değil son geçerli konumda dönsün
            if self._held_spawned_fresh:
                if self._last_valid_hold_pos is not None:
                    self.held_item.pos[0], self.held_item.pos[1] = self._last_valid_hold_pos
                self.push_undo()
            deleted_name = self.held_item.name
            self.dropped_cooldowns.pop(self.held_item, None)
            if self.held_item in self.scene_items:
                self.scene_items.remove(self.held_item)
            if self.active_menu_item == self.held_item:
                self.active_menu_item = self.scene_items[-1] if self.scene_items else None
                self.menu_open = False
            self.set_status(f"SİLİNDİ: {deleted_name} çöp kutusuna atıldı (GERİ AL ile geri alabilirsiniz).", "SUCCESS")
        else:
            self.dropped_cooldowns[self.held_item] = time.time()
            self.set_status(f"YERLEŞTİRİLDİ: {self.held_item.name} odaya sabitlendi.", "SUCCESS")
        self.held_item = None
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = False
        self._grab_cursor_origin = None
        self._prev_drag_cursor = None
        self._carried_surface_items = []
        self._last_valid_hold_pos = None
        self.trash_dwell_timer.reset()

    def apply_palette_button(self, btn_info, cursor_pt=None):
        """Ayar paleti menüsünden seçilen renk veya düzenleme komutunu aktif mobilyaya uygular."""
        if self.active_menu_item is None or self.active_menu_item not in self.scene_items:
            return
        item = self.active_menu_item
        action = btn_info.get("action")

        if action == "close":
            self.menu_open = False
            self.set_status("Ayar menüsü kapatıldı.", "INFO")
            self.menu_dwell_timer.reset()
            return
        if action == "toggle_lock":
            self.push_undo()
            item.is_locked = not item.is_locked
            state_lbl = "KİLİTLENDİ" if item.is_locked else "KİLİDİ AÇILDI"
            self.set_status(f"{item.name} {state_lbl}.", "SUCCESS")
            self.menu_dwell_timer.reset()
            return
        if action == "duplicate":
            self.clone_and_hold(item, offset=(30, 20), cursor_pt=cursor_pt, msg_suffix="İstediğiniz yere bırakın.")
            self.menu_dwell_timer.reset()
            return

        # Kapatma, kilitleme ve kopyalama dışındaki tüm değiştirici eylemleri kilitli eşyada engelle
        if item.is_locked:
            self.set_status(f"KİLİTLİ: {item.name} değiştirilmeden önce kilidini açın.", "WARNING")
            self.menu_dwell_timer.reset()
            return

        if action == "reset_color":
            self.push_undo()
            item.custom_color = None
            self.set_status(f"ORİJİNAL RENK: {item.name} varsayılan dokusuna döndü.", "INFO")
        elif action == "rotate":
            self.push_undo()
            item.update_transform(delta_rot=45)
            self.set_status(f"{item.name} 45° döndürüldü.", "INFO")
        elif action == "toggle_wall":
            self._toggle_item_wall_mount(item)
        elif action == "delete":
            self.push_undo()
            deleted_name = item.name
            self.dropped_cooldowns.pop(item, None)
            self.scene_items.remove(item)
            self.active_menu_item = self.scene_items[-1] if self.scene_items else None
            self.menu_open = False
            self.set_status(f"SİLİNDİ: {deleted_name} menüden silindi (GERİ AL ile geri alabilirsiniz).", "SUCCESS")
        else:
            self.push_undo()
            item.custom_color = btn_info["bgr"]
            self.set_status(f"Renk güncellendi: {btn_info['name']}", "INFO")

        self.menu_dwell_timer.reset()

    def _toggle_item_wall_mount(self, item):
        """Mobilyayı duvar montajı ile zemin modu arasında geçirir; duvara geçerken en yakın duvara hizalar."""
        self.push_undo()
        item.is_wall_item = not item.is_wall_item
        item._auto_wall_mounted = False
        if item.is_wall_item:
            g_off = item.get_ground_offset_y(pitch_deg=16.0)
            dims = getattr(item.model, "dimensions", (0.6, 0.6, 0.3))
            wx, wy, elev, w_rot, _, _, _, _ = self.room.screen_to_wall_mount(
                item.pos[0],
                item.pos[1] - max(58.0, item.elevation_px),
                ground_offset_y=g_off,
                item_scale=item.scale,
                item_dims=dims,
            )
            item.pos[0], item.pos[1] = wx, wy
            item.elevation_px = elev
            item.rotation_y = w_rot
            self.set_status(f"DUVAR MODU: {item.name} artık duvara asılabilir.", "SUCCESS")
        else:
            if not item.is_ceiling_item:
                item.elevation_px = 0.0
            self.set_status(f"ZEMİN MODU: {item.name} zemine indirildi.", "SUCCESS")

    def spawn_catalog_item(self, card_info, spawn_cursor, w=1280, h=720):
        """Katalog kartından seçilen mobilyayı oda ölçeğine göre üretir, çekmeceyi kapatır ve ele alır."""
        self.push_undo()
        spawn_pos = self.room.clamp_position(spawn_cursor[0], spawn_cursor[1], w=w, h=h)
        scale_factor = self.room.get_furniture_scale_factor() if hasattr(self.room, "get_furniture_scale_factor") else 1.0
        scaled_initial = max(32.0, min(320.0, float(card_info["scale"]) * scale_factor))
        new_item = FurnitureItem(
            card_info["name"],
            card_info["obj_path"],
            initial_pos=spawn_pos,
            initial_scale=scaled_initial,
        )
        self.scene_items.append(new_item)
        self.held_item = new_item
        self.grabbed_at_time = time.time()
        self.grabbed_via_pinch = False
        self._held_spawned_fresh = True
        self._grab_cursor_origin = spawn_cursor
        self._prev_drag_cursor = spawn_cursor
        self._carried_surface_items = []
        self._last_valid_hold_pos = (float(new_item.pos[0]), float(new_item.pos[1]))
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.card_dwell_timer.reset()
        self.drawer.close()
        self.menu_open = False
        self.active_menu_item = new_item
        self.set_status(f"ALINDI: {new_item.name} - Bırakmak için sağ elle çimdik yapın.", "HOLDING")
