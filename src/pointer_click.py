"""İmleç tıklamalarını arayüze ve sahneye yönlendirir."""

import time

class PointerClick:
    def _handle_primary_click(self, base_bg, w, h):
        hovered_menu_btn = self._find_hovered_menu_btn(self.cursor_pos)
        if hovered_menu_btn is not None and self.held_item is None and not self.drawer.is_open:
            self.apply_palette_button(hovered_menu_btn, cursor_pt=self.cursor_pos)
            return

        if self.hovered_toolbar_btn is not None and self.held_item is None:
            self.trigger_toolbar_action(self.hovered_toolbar_btn["id"], base_bg)
            self.toolbar_dwell_timer.reset()
            return

        if self.hovered_ar_btn is not None and self.held_item is None:
            self.trigger_toolbar_action(self.hovered_ar_btn["id"], base_bg)
            self.ar_cal_dwell_timer.reset()
            return

        if self.ar_camera_mode and self.ar_picking_homography and self.held_item is None and not self.drawer.is_open:
            self._pick_calibration_corner(w, h)
            return

        if self.drawer.check_tab_click(self.cursor_pos):
            self.drawer.toggle()
            self.set_status("Çekmece Açıldı" if self.drawer.is_open else "Çekmece Kapatıldı", "INFO")
            return

        if self.drawer.is_open:
            self._click_catalog(w, h)
            return
        if self.held_item is not None:
            self.release_held_item(allow_trash=True, cursor_pt=self.cursor_pos)
            return
        self._grab_hovered_item()

    def _pick_calibration_corner(self, w, h):
        self.ar_pick_points.append((int(self.cursor_pos[0]), int(self.cursor_pos[1])))
        if len(self.ar_pick_points) >= 4:
            self.push_undo()
            old_uvs = self._capture_room_uvs(False, True, w=w, h=h)
            self.room.set_ar_homography_quad(self.ar_pick_points)
            self._apply_room_uvs(old_uvs, False, True, w=w, h=h, clamp_uv=True)
            self.ar_picking_homography = False
            self.ar_pick_points = []
            self.set_status("4-NOKTA HOMOGRAFİ AKTİF: Gerçek zemin düzlemi perspektife kilitlendi!", "SUCCESS")
        else:
            self.set_status(
                f"4-NOKTA HOMOGRAFİ: Köşe {len(self.ar_pick_points)}/4 seçildi ({len(self.ar_pick_points) + 1}/4 için tıklayın).",
                "HOLDING",
            )

    def _click_catalog(self, w, h):
        clicked_cat = self.drawer.check_category_click(self.cursor_pos)
        if clicked_cat == "SEARCH_CLEAR":
            self.drawer.clear_search()
            self.set_status("Katalog araması temizlendi.", "INFO")
        elif clicked_cat == "SEARCH_BOX":
            self.drawer.search_active = True
            self.set_status("ARAMA MODU: Klavyeden mobilya adı yazın (Enter: Bitir).", "INFO")
        elif clicked_cat == "PAGE_PREV":
            self.drawer.page_prev()
        elif clicked_cat == "PAGE_NEXT":
            self.drawer.page_next()
        elif clicked_cat:
            self.drawer.set_category(clicked_cat)
            self.set_status(f"Kategori Değişti: {clicked_cat} ({len(self.drawer.filtered_items)} Eşya)", "INFO")
        else:
            clicked_card = self.drawer.get_hovered_card(self.cursor_pos)
            if clicked_card is not None and self.held_item is None:
                self.spawn_catalog_item(clicked_card, self.cursor_pos, w=w, h=h)

    def _grab_hovered_item(self):
        clicked_item = self._find_hit_item(self.cursor_pos)
        if not clicked_item:
            self.menu_open = False
            return
        if clicked_item.is_locked:
            self.active_menu_item = clicked_item
            self.set_status(f"KİLİTLİ: {clicked_item.name} kilitli (Üzerinde bekleyip kilidi açabilirsiniz).", "WARNING")
            return
        now_cd = time.time()
        for stale_it in [it for it, ts in self.dropped_cooldowns.items() if now_cd - ts >= 2.0]:
            self.dropped_cooldowns.pop(stale_it, None)
        if clicked_item in self.dropped_cooldowns:
            elapsed = now_cd - self.dropped_cooldowns[clicked_item]
            if elapsed < 2.0:
                self.set_status(f"KORUMA: {clicked_item.name} henüz bırakıldı ({round(2.0 - elapsed, 1)}sn bekleyin)", "WARNING")
                return

        self.push_undo()
        self.held_item = clicked_item
        self.grabbed_at_time = now_cd
        self.grabbed_via_pinch = True
        self._held_spawned_fresh = False
        self._last_valid_hold_pos = (float(clicked_item.pos[0]), float(clicked_item.pos[1]))
        self.offset_x = clicked_item.pos[0] - self.cursor_pos[0]
        eff_y = clicked_item.pos[1] - (clicked_item.elevation_px if (clicked_item.is_wall_item and not self.top_down_mode) else 0.0)
        self.offset_y = eff_y - self.cursor_pos[1]
        self.set_status(f"SAĞ EL TUTUYOR: {clicked_item.name} | SOL EL çimdikle Boyut & 360° Yön ayarlayın.", "HOLDING")
        self.menu_open = False
        self.active_menu_item = clicked_item
        self.item_dwell_timer.reset()
