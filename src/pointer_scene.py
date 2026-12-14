"""El imleciyle mobilya taşıma ve sahne üzerinde bekleme etkileşimleri."""

import math
from src.physics import compute_smart_alignment


class PointerScene:
    def _update_scene_pointer(self, is_pinching, hovered_menu_btn, w, h):
        if self.held_item is not None:
            self._drag_scene_item(w, h)
        elif not is_pinching and not self.drawer.is_open and not self.drawer.check_tab_click(self.cursor_pos):
            if self.menu_open and self.active_menu_item and self.active_menu_item in self.scene_items:
                self._hover_palette(hovered_menu_btn)
            elif self.hovered_toolbar_btn is None:
                self._hover_scene_item()
        elif is_pinching:
            self.cursor_state = "GRAB"

    def _drag_scene_item(self, w, h):
        if self.is_scaling_mode:
            self.trash_dwell_timer.reset()
            self.current_mode = f"İKİ EL ÖLÇEK & 360° DÖNDÜRME ({self.held_item.name})"
        elif self.trash_can.contains_point(self.cursor_pos):
            self._hover_trash()
        else:
            self._move_held_item(w, h)

        if self.held_item is not None:
            self.cursor_state = "HOLDING"
        self.item_dwell_timer.reset()

    def _hover_trash(self):
        self.held_item.pos[0] = float(self.cursor_pos[0])
        self.held_item.pos[1] = float(self.cursor_pos[1])
        self.active_guides = []
        del_prog, del_trig = self.trash_dwell_timer.update(self.cursor_pos, "TRASH_DROP")
        self.dwell_progress = del_prog
        self.current_mode = f"SİLİNİYOR: {self.held_item.name} (%{int(del_prog * 100)})"
        if del_trig:
            self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)

    def _move_held_item(self, w, h):
        self.trash_dwell_timer.reset()
        c_fpos = self.cursor.get_float_pos() if hasattr(self, "cursor") else None
        fpos = c_fpos if (c_fpos is not None and self.cursor.get_pos() == self.cursor_pos) else self.cursor_pos
        self._decay_drag_offset(fpos)
        raw_x = fpos[0] + self.offset_x
        raw_y = fpos[1] + self.offset_y
        sx, sy, self.active_guides = compute_smart_alignment(
            raw_x, raw_y, self.held_item, self.scene_items, w, h, room=self.room
        )
        self.held_item.pos[0], self.held_item.pos[1] = sx, sy
        for child, rel_dx, rel_dy in getattr(self, "_carried_surface_items", ()):
            if child in self.scene_items:
                child.pos[0] = float(sx) + rel_dx
                child.pos[1] = float(sy) + rel_dy
        self._last_valid_hold_pos = (float(sx), float(sy))
        self.current_mode = f"TAŞIYOR: {self.held_item.name}"

    def _decay_drag_offset(self, cur_pt=None):
        """Büyük kenar tutuşlarını veya iki el ölçekleme sonrası oluşan imleç-eşya farkını hareketle yumuşakça sıfırlar."""
        cur_pt = self.cursor_pos if cur_pt is None else cur_pt
        if cur_pt is None or self.held_item is None:
            return
        if self._prev_drag_cursor is None:
            self._prev_drag_cursor = cur_pt
            return
        step = math.hypot(
            cur_pt[0] - self._prev_drag_cursor[0],
            cur_pt[1] - self._prev_drag_cursor[1],
        )
        self._prev_drag_cursor = cur_pt
        if step < 0.5:
            return

        target_y = float(self.held_item.elevation_px) if self.held_item.is_ceiling_item else 0.0
        dx_off = self.offset_x
        dy_off = self.offset_y - target_y
        mag = math.hypot(dx_off, dy_off)
        comfort_r = 16.0
        if mag > comfort_r:
            blend = min(0.32, step / 75.0)
            scale = max(comfort_r / mag, 1.0 - blend)
            self.offset_x = dx_off * scale
            self.offset_y = target_y + dy_off * scale

    def _hover_palette(self, hovered_menu_btn):
        self.current_mode = f"AYAR MENÜSÜ ({self.active_menu_item.name})"
        if hovered_menu_btn is not None:
            self.cursor_state = "DWELL"
            b_prog, b_trig = self.menu_dwell_timer.update(self.cursor_pos, hovered_menu_btn["name"])
            self.dwell_progress = b_prog
            if b_trig:
                self.apply_palette_button(hovered_menu_btn, cursor_pt=self.cursor_pos)
        else:
            self.menu_dwell_timer.reset()
            self.cursor_state = "HOVER"

    def _hover_scene_item(self):
        self.hovered_scene_item = self._find_hit_item(self.cursor_pos)
        if self.hovered_scene_item:
            if not self.is_scaling_mode:
                self.active_menu_item = self.hovered_scene_item
            self.cursor_state = "DWELL"
            self.current_mode = f"EŞYA ÜZERİNDE BEKLEME ({self.hovered_scene_item.name})"
            prog, triggered = self.item_dwell_timer.update(self.cursor_pos, self.hovered_scene_item.name)
            self.dwell_progress = prog
            if triggered:
                self.menu_open = True
                self.active_menu_item = self.hovered_scene_item
                self.set_status(
                    f"Ayar Menüsü: {self.hovered_scene_item.name} (Renk, 45° Döndür, +Kopyala, Duvara As, Sil)", "INFO"
                )
                self.item_dwell_timer.reset()
        else:
            self.item_dwell_timer.reset()
            self.cursor_state = "DEFAULT"
            self.current_mode = "3B STÜDYO AKTİF"
