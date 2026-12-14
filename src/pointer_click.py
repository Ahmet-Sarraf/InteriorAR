"""Sağ el çimdik tıklamalarını arayüze ve sahneye yönlendirir."""

import time
from src.physics import find_supporting_surface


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

    def _click_catalog(self, w, h):
        clicked_cat = self.drawer.check_category_click(self.cursor_pos)
        if clicked_cat == "PAGE_PREV":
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
        for stale_it in [it for it, ts in self.dropped_cooldowns.items() if now_cd - ts >= 0.45]:
            self.dropped_cooldowns.pop(stale_it, None)
        if clicked_item in self.dropped_cooldowns:
            elapsed = now_cd - self.dropped_cooldowns[clicked_item]
            if elapsed < 0.45:
                return

        self.push_undo()
        self.held_item = clicked_item
        self.grabbed_at_time = now_cd
        self.grabbed_via_pinch = True
        self._held_spawned_fresh = False
        self._grab_cursor_origin = self.cursor_pos
        self._prev_drag_cursor = self.cursor_pos
        self._last_valid_hold_pos = (float(clicked_item.pos[0]), float(clicked_item.pos[1]))
        self.offset_x = clicked_item.pos[0] - self.cursor_pos[0]
        eff_y = clicked_item.get_visual_anchor_y()
        self.offset_y = eff_y - self.cursor_pos[1]

        # Yüzey sağlayıcı (masa/sehpa/ünite) tutulursa üzerindeki kilitli olmayan eşyaları da birlikte taşı
        self._carried_surface_items = []
        if clicked_item.is_surface_provider:
            for child in self.scene_items:
                if child is clicked_item or not child.is_tabletop_item or child.is_wall_item or child.is_locked:
                    continue
                supp, _ = find_supporting_surface(child, [clicked_item], pitch_deg=16.0)
                if supp is clicked_item:
                    self._carried_surface_items.append((
                        child,
                        float(child.pos[0] - clicked_item.pos[0]),
                        float(child.pos[1] - clicked_item.pos[1]),
                    ))
        self.set_status(f"SAĞ EL TUTUYOR: {clicked_item.name} | SOL EL çimdikle Boyut & 360° Yön ayarlayın.", "HOLDING")
        self.menu_open = False
        self.active_menu_item = clicked_item
        self.item_dwell_timer.reset()
