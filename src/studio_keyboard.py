"""Klavye kısayolları ve katalog arama girdisi."""

from src.ui import UIOverlay

_TURKISH_SEARCH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")

_TOOLBAR_KEYS = {
    ord('1'): "preset_salon",
    ord('2'): "preset_ofis",
    ord('3'): "preset_yatak",
    ord('0'): "clear_room",
    ord('p'): "view_toggle",
    ord('a'): "ar_toggle",
    ord('o'): "room_floor",
    ord('u'): "room_wall",
    ord('b'): "room_size",
    ord('g'): "rotate_room",
    ord('z'): "undo",
    ord('y'): "redo",
    ord('s'): "save",
    ord('l'): "load",
    ord('f'): "snapshot",
    ord('m'): "export_bom",
    ord('x'): "delete_item",
    8: "delete_item",
    127: "delete_item",
}


class StudioKeyboard:
    def handle_key(self, key, base_bg, raw_frame, w, h):
        """Tek bir OpenCV klavye tuşunu işler; çıkış istendiğinde False döner."""
        if key in (-1, 255):
            return True

        if self.drawer.is_open and self.drawer.search_active:
            self._edit_drawer_search(key)
            return True

        if key in (ord('q'), 27):
            return False

        lower_key = ord(chr(key).lower()) if 65 <= key <= 90 else key
        if lower_key in _TOOLBAR_KEYS:
            self.trigger_toolbar_action(_TOOLBAR_KEYS[lower_key], base_bg, raw_frame=raw_frame)
            return True

        if key == 9:  # TAB
            new_slot = self.history.cycle_slot()
            self.set_status(f"KAYIT YUVASI DEĞİŞTİ: Slot {new_slot} aktif (S: Kaydet, L: Yükle)", "INFO")
        elif key == ord('/'):
            self.drawer.open()
            self.drawer.search_active = True
            self.set_status("ARAMA MODU: Klavyeden mobilya adı yazın (Enter: Bitir).", "INFO")
        elif key in (ord(','), ord('[')):
            if key == ord('[') and self.ar_camera_mode:
                self.adjust_ar_calibration(d_pitch=-2.0, w=w, h=h)
            elif self.drawer.is_open:
                self.drawer.page_prev()
        elif key in (ord('.'), ord(']')):
            if key == ord(']') and self.ar_camera_mode:
                self.adjust_ar_calibration(d_pitch=2.0, w=w, h=h)
            elif self.drawer.is_open:
                self.drawer.page_next()
        elif lower_key == ord('w') and self.ar_camera_mode:
            self.adjust_ar_calibration(d_cy=-12.0, w=w, h=h)
        elif lower_key == ord('n') and self.ar_camera_mode:
            self.adjust_ar_calibration(d_cy=12.0, w=w, h=h)
        elif lower_key == ord('d'):
            self.drawer.toggle()
        elif lower_key == ord('v') and self.has_camera:
            self.show_pip_camera = not self.show_pip_camera
        elif lower_key == ord('e'):
            modes_e = ("AUTO", "ON", "OFF")
            self.clahe_mode = modes_e[(modes_e.index(self.clahe_mode) + 1) % len(modes_e)]
            lbl_e = {"AUTO": "OTOMATİK (Düşük Işıkta)", "ON": "HER ZAMAN AÇIK", "OFF": "KAPALI"}[self.clahe_mode]
            self.set_status(f"CLAHE HİSTOGRAM EŞİTLEME: {lbl_e}", "INFO")
        elif lower_key == ord('t') and self.ar_camera_mode:
            self.trigger_toolbar_action("ar_edges", base_bg, raw_frame=raw_frame)
        elif lower_key == ord('k'):
            target_it = self.held_item if self.held_item is not None else self.active_menu_item
            self.clone_and_hold(target_it, offset=(45, 25), cursor_pt=self.cursor_pos)
        elif key == 32:  # SPACE
            if self.is_scaling_mode:
                self.finish_left_hand_scaling()
            self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
        else:
            self._apply_item_shortcut(key, lower_key)

        return True

    def _edit_drawer_search(self, key):
        if key in (10, 13, 27):
            self.drawer.search_active = False
        elif key in (8, 127):
            self.drawer.backspace_search()
        elif 0 < key <= 0xFFFF:
            ch = chr(key)
            if (32 <= key <= 126) or (ch in _TURKISH_SEARCH_CHARS):
                if ch == "/" and not self.drawer.search_query:
                    self.drawer.search_active = False
                else:
                    self.drawer.append_search_char(ch)

    def _apply_item_shortcut(self, key, lower_key):
        target_it = self.held_item if self.held_item is not None else self.active_menu_item
        if target_it and target_it in self.scene_items:
            if lower_key in (ord('r'), ord('h'), ord('c'), ord('+'), ord('='), ord('-'), ord('_')) and target_it.is_locked:
                self.set_status(f"KİLİTLİ: {target_it.name} değiştirilmeden önce kilidini açın.", "WARNING")
                return True
            if lower_key == ord('r'):
                self.push_undo()
                target_it.update_transform(delta_rot=45)
            elif lower_key == ord('h'):
                self.active_menu_item = target_it
                self.apply_palette_button({"action": "toggle_wall"})
            elif key in (ord('+'), ord('=')):
                self.push_undo()
                target_it.update_transform(delta_scale=20)
            elif key in (ord('-'), ord('_')):
                self.push_undo()
                target_it.update_transform(delta_scale=-20)
            elif lower_key == ord('c'):
                self.push_undo()
                color_choices = [p["bgr"] for p in UIOverlay.PALETTE if "action" not in p] + [None]
                if target_it.custom_color in color_choices:
                    idx = color_choices.index(target_it.custom_color)
                    target_it.custom_color = color_choices[(idx + 1) % len(color_choices)]
                else:
                    target_it.custom_color = color_choices[0]
