"""Mobilya kataloğu filtreleri, kaydırma ve seçim durumu."""

from src.catalog import AssetCatalog
from src.drawer_render import DrawerRender

class FurnitureDrawer(DrawerRender):
    def __init__(self, assets_dir=None, screen_w=1280, screen_h=720):
        self.w = screen_w
        self.h = screen_h

        # Dinamik Katalog
        self.catalog = AssetCatalog(assets_dir=assets_dir)
        self.active_category = "TÜMÜ"
        self.search_query = ""
        self.search_active = False
        self.filtered_items = self.catalog.get_items(self.active_category, self.search_query)

        # Çekmece Durumu ve Açılma Animasyonu
        self.is_open = False
        self.max_height = 192
        self.current_height = 0.0

        # Yatay Kaydırma
        self.scroll_x = 0.0
        self.target_scroll_x = 0.0
        self.card_w = 106
        self.card_h = 124
        self.card_gap = 12
        self.padding_x = 24

        # Düz el hareketi (swipe) geçmişi
        self.wrist_history = []

        # Etkileşimli düğme sınır kutuları
        self.category_chips = []
        self.nav_buttons = []
        self.search_box_bbox = None
        self.clear_btn_bbox = None
        self._cat_counts_query = None
        self._cat_counts_cache = {}

    def _refresh_items(self):
        self.filtered_items = self.catalog.get_items(self.active_category, self.search_query)
        self.scroll_x = 0.0
        self.target_scroll_x = 0.0

    def set_category(self, cat_name):
        """Aktif kategoriyi değiştirir ve yatay kaydırmayı sıfırlar."""
        if cat_name == "TUMU":
            cat_name = "TÜMÜ"
        if cat_name in AssetCatalog.CATEGORIES and cat_name != self.active_category:
            self.active_category = cat_name
            self._refresh_items()

    def set_search_query(self, query):
        """Arama metnini günceller ve listeyi yeniler."""
        self.search_query = str(query)[:24]
        self._refresh_items()

    def clear_search(self):
        """Arama metnini temizler ve yazma modundan çıkar."""
        self.search_query = ""
        self.search_active = False
        self._refresh_items()

    def append_search_char(self, ch):
        """Arama kutusuna tek karakter ekler."""
        if len(self.search_query) < 24:
            self.search_query += ch
            self._refresh_items()

    def backspace_search(self):
        """Arama metninden son karakteri siler."""
        if self.search_query:
            self.search_query = self.search_query[:-1]
            self._refresh_items()

    def toggle(self):
        """Çekmeceyi açar veya kapatır."""
        self.is_open = not self.is_open
        if not self.is_open:
            self.search_active = False

    def open(self):
        """Çekmeceyi açar."""
        self.is_open = True

    def close(self):
        """Çekmeceyi ve arama yazma modunu kapatır."""
        self.is_open = False
        self.search_active = False

    def _max_scroll(self):
        total_content_w = len(self.filtered_items) * (self.card_w + self.card_gap) + self.padding_x * 2
        return max(0.0, float(total_content_w - self.w))

    def page_prev(self):
        """Bir ekran genişliği sola atlar."""
        step = float((self.card_w + self.card_gap) * 7)
        self.target_scroll_x = max(0.0, self.target_scroll_x - step)

    def page_next(self):
        """Bir ekran genişliği sağa atlar."""
        step = float((self.card_w + self.card_gap) * 7)
        self.target_scroll_x = min(self._max_scroll(), self.target_scroll_x + step)

    def update_gesture(self, landmarks, fingers):
        """Düz elin yukarı hareketiyle çekmeceyi açar, aşağı hareketiyle kapatır."""
        if not landmarks or len(landmarks) < 21:
            self.wrist_history.clear()
            return

        wrist_y = landmarks[0][1]
        self.wrist_history.append(wrist_y)
        if len(self.wrist_history) > 6:
            self.wrist_history.pop(0)

        is_flat_hand = (
            fingers.get('index', False) and
            fingers.get('middle', False) and
            fingers.get('ring', False) and
            fingers.get('pinky', False)
        )

        if is_flat_hand and len(self.wrist_history) >= 4:
            dy = self.wrist_history[-1] - self.wrist_history[0]
            if dy < -30 and not self.is_open:
                self.open()
                self.wrist_history.clear()
            elif dy > 32 and self.is_open:
                self.close()
                self.wrist_history.clear()

    def update_scroll(self, cursor_pos):
        """İmleç çekmecenin sağ veya sol kenarına yaklaşınca kartları yumuşakça kaydırır."""
        if not self.is_open or self.current_height < 80:
            return

        max_scroll = self._max_scroll()

        if cursor_pos is not None:
            cx, cy = cursor_pos
            drawer_top = self.h - self.current_height
            if cy >= drawer_top + 36:
                if cx > self.w - 175:
                    speed = ((cx - (self.w - 175)) / 175.0) * 20.0
                    self.target_scroll_x = min(max_scroll, self.target_scroll_x + speed)
                elif cx < 175:
                    speed = ((175 - cx) / 175.0) * 20.0
                    self.target_scroll_x = max(0.0, self.target_scroll_x - speed)

        self.scroll_x = 0.80 * self.scroll_x + 0.20 * self.target_scroll_x

    def check_tab_click(self, cursor_pos):
        """İmlecin alt çekmece aç/kapa kulakçığı üzerinde olup olmadığını denetler."""
        if cursor_pos is None:
            return False
        cx, cy = cursor_pos
        tab_w = 285
        tab_h = 28
        tab_x = (self.w - tab_w) // 2
        tab_y = int(self.h - self.current_height - tab_h)

        return (tab_x <= cx <= tab_x + tab_w) and (tab_y <= cy <= tab_y + tab_h)

    def check_category_click(self, cursor_pos):
        """İmlecin kategori düğmeleri, arama kutusu veya sayfalama butonlarından birine gelip gelmediğini döner."""
        if not self.is_open or cursor_pos is None or self.current_height < 100:
            return None
        cx, cy = cursor_pos
        if self.clear_btn_bbox is not None:
            x1, y1, x2, y2 = self.clear_btn_bbox
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return "SEARCH_CLEAR"
        if self.search_box_bbox is not None:
            x1, y1, x2, y2 = self.search_box_bbox
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return "SEARCH_BOX"
        for nav in self.nav_buttons:
            x1, y1, x2, y2 = nav["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return nav["action"]
        for chip in self.category_chips:
            x1, y1, x2, y2 = chip["bbox"]
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return chip["name"]
        return None

    def get_hovered_card(self, cursor_pos):
        """Çekmece açıkken imlecin altındaki katalog eşyası sözlüğünü döner."""
        if not self.is_open or cursor_pos is None or self.current_height < 130:
            return None

        cx, cy = cursor_pos
        drawer_top = int(self.h - self.current_height)
        card_y = drawer_top + 42

        for i, item in enumerate(self.filtered_items):
            card_x = int(self.padding_x + i * (self.card_w + self.card_gap) - self.scroll_x)
            if (card_x <= cx <= card_x + self.card_w) and (card_y <= cy <= card_y + self.card_h):
                return item

        return None

    def _get_category_counts(self):
        if self._cat_counts_query != self.search_query or not self._cat_counts_cache:
            self._cat_counts_cache = {
                cat: len(self.catalog.get_items(cat, self.search_query))
                for cat in AssetCatalog.CATEGORIES
            }
            self._cat_counts_query = self.search_query
        return self._cat_counts_cache
