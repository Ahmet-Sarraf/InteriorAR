"""İmleçle mobilya taşıma ve sahne üzerinde bekleme."""

from src.physics import compute_smart_alignment

class ScenePointer:
    def _update_scene_pointer(self, input_is_mouse, is_pinching, hovered_menu_btn, w, h):
        if self.held_item is not None:
            self._drag_scene_item(input_is_mouse, w, h)
        elif not is_pinching and not self.drawer.is_open and not self.drawer.check_tab_click(self.cursor_pos):
            if self.menu_open and self.active_menu_item and self.active_menu_item in self.scene_items:
                self._hover_palette(input_is_mouse, hovered_menu_btn)
            elif self.hovered_toolbar_btn is None and self.hovered_ar_btn is None:
                self._hover_scene_item(input_is_mouse)
        elif is_pinching:
            self.cursor_state = "GRAB"

    def _drag_scene_item(self, input_is_mouse, w, h):
        if self.is_scaling_mode:
            self.trash_dwell_timer.reset()
            self.current_mode = f"İKİ EL ÖLÇEK & 360° DÖNDÜRME ({self.held_item.name})"
        elif self.trash_can.contains_point(self.cursor_pos):
            self._hover_trash(input_is_mouse)
        else:
            self._move_held_item(w, h)

        if self.held_item is not None:
            self.cursor_state = "HOLDING"
        self.item_dwell_timer.reset()

    def _hover_trash(self, input_is_mouse):
        self.held_item.pos[0] = float(self.cursor_pos[0])
        self.held_item.pos[1] = float(self.cursor_pos[1])
        self.active_guides = []
        if not input_is_mouse:
            del_prog, del_trig = self.trash_dwell_timer.update(self.cursor_pos, "TRASH_DROP")
            self.dwell_progress = del_prog
            self.current_mode = f"SİLİNİYOR: {self.held_item.name} (%{int(del_prog * 100)})"
            if del_trig:
                self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
        else:
            self.current_mode = f"SİLMEK İÇİN BIRAKIN: {self.held_item.name}"

    def _move_held_item(self, w, h):
        self.trash_dwell_timer.reset()
        raw_x = self.cursor_pos[0] + self.offset_x
        raw_y = self.cursor_pos[1] + self.offset_y
        sx, sy, self.active_guides = compute_smart_alignment(
            raw_x, raw_y, self.held_item, self.scene_items, w, h,
            top_down_mode=self.top_down_mode, room=self.room, ar_camera_mode=self.ar_camera_mode,
        )
        self.held_item.pos[0], self.held_item.pos[1] = sx, sy
        self._last_valid_hold_pos = (float(sx), float(sy))
        self.current_mode = f"TAŞIYOR: {self.held_item.name}"

    def _hover_palette(self, input_is_mouse, hovered_menu_btn):
        self.current_mode = f"AYAR MENÜSÜ ({self.active_menu_item.name})"
        if hovered_menu_btn is not None:
            if not input_is_mouse:
                self.cursor_state = "DWELL"
                b_prog, b_trig = self.menu_dwell_timer.update(self.cursor_pos, hovered_menu_btn["name"])
                self.dwell_progress = b_prog
                if b_trig:
                    self.apply_palette_button(hovered_menu_btn, cursor_pt=self.cursor_pos)
            else:
                self.menu_dwell_timer.reset()
                self.cursor_state = "HOVER"
        else:
            self.menu_dwell_timer.reset()
            self.cursor_state = "HOVER"

    def _hover_scene_item(self, input_is_mouse):
        self.hovered_scene_item = self._find_hit_item(self.cursor_pos)
        if self.hovered_scene_item:
            if not self.is_scaling_mode:
                self.active_menu_item = self.hovered_scene_item
            if not input_is_mouse:
                self.cursor_state = "DWELL"
                self.current_mode = f"EŞYA ÜZERİNDE BEKLEME ({self.hovered_scene_item.name})"
                prog, triggered = self.item_dwell_timer.update(self.cursor_pos, self.hovered_scene_item.name)
                self.dwell_progress = prog
                if triggered:
                    self.menu_open = True
                    self.active_menu_item = self.hovered_scene_item
                    self.set_status(
                        f"Ayar Menüsü: {self.hovered_scene_item.name} (Renk, 45° Döndür, +Kopyala)", "INFO"
                    )
                    self.item_dwell_timer.reset()
            else:
                self.item_dwell_timer.reset()
                self.cursor_state = "HOVER"
                self.current_mode = f"SEÇİLİ: {self.hovered_scene_item.name} (Sol Tık: Taşı, Sağ Tık: Menü)"
        else:
            self.item_dwell_timer.reset()
            self.cursor_state = "DEFAULT"
            self.current_mode = (
                "CANLI AR AKTİF" if self.ar_camera_mode
                else ("2B KAT PLANI AKTİF" if self.top_down_mode else "3B STÜDYO AKTİF")
            )
