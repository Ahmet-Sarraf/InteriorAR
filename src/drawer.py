"""Mobilya kataloğu filtreleri, sol/sağ kenar alanından kaydırma ve seçim durumu."""

import time
from src.catalog import AssetCatalog
from src.drawer_render import DrawerRender


class FurnitureDrawer(DrawerRender):
    """Alt katalog çekmecesinin durumunu, el hareketiyle açma/kapamasını, kategori filtresini ve kenar kaydırmasını yönetir."""

    def __init__(self, assets_dir=None, screen_w=1280, screen_h=720):
        self.w = screen_w
        self.h = screen_h

        self.catalog = AssetCatalog(assets_dir=assets_dir)
        self.active_category = "TÜMÜ"
        self.filtered_items = self.catalog.get_items(self.active_category)

        # Çekmece durumu ve açılma animasyonu
        self.is_open = False
        self.max_height = 196
        self.current_height = 0.0

        # Yatay kaydırma ve sol/sağ boş kaydırma bölgeleri
        self.scroll_x = 0.0
        self.target_scroll_x = 0.0
        self.edge_scroll_dir = 0          # -1: sol bölgede sola kayıyor, +1: sağ bölgede sağa kayıyor, 0: durgun
        self.side_zone_w = 112
        self.card_w = 106
        self.card_h = 124
        self.card_gap = 12
        self.padding_x = 24               # kategori şeridi sol boşluğu
        self.card_inner_pad = 12          # orta kart alanı içi kenar boşluğu

        # Zaman tabanlı düz el aç/kapa geçmişi ve soğuma süresi
        self._motion_history = []         # (timestamp, palm_x, palm_y)
        self._gesture_cooldown_until = 0.0

        # Etkileşimli düğme sınır kutuları
        self.category_chips = []
        self.nav_buttons = []
        self._cat_counts_cache = {
            cat: len(self.catalog.get_items(cat))
            for cat in AssetCatalog.CATEGORIES
        }

    def _clear_vertical_history(self):
        """Dikey el hareketi geçmişini temizler."""
        self._motion_history.clear()

    def _refresh_items(self):
        """Aktif kategoriye göre kart listesini yeniler ve yatay kaydırmayı başa alır."""
        self.filtered_items = self.catalog.get_items(self.active_category)
        self.scroll_x = 0.0
        self.target_scroll_x = 0.0
        self.edge_scroll_dir = 0

    def set_category(self, cat_name):
        """Aktif kategoriyi değiştirir ve yatay kaydırmayı sıfırlar."""
        if cat_name == "TUMU":
            cat_name = "TÜMÜ"
        if cat_name in AssetCatalog.CATEGORIES and cat_name != self.active_category:
            self.active_category = cat_name
            self._refresh_items()

    def toggle(self):
        """Çekmeceyi açar veya kapatır."""
        if self.is_open:
            self.close()
        else:
            self.open()

    def open(self):
        """Çekmeceyi açar ve açılış sonrası yanlışlıkla kapanmayı önleyen bekleme süresi başlatır."""
        self.is_open = True
        self.edge_scroll_dir = 0
        self._gesture_cooldown_until = time.time() + 0.85
        self._clear_vertical_history()

    def close(self):
        """Çekmeceyi kapatır ve hemen geri açılmaması için bekleme süresi başlatır."""
        self.is_open = False
        self.edge_scroll_dir = 0
        self._gesture_cooldown_until = time.time() + 0.65
        self._clear_vertical_history()

    def _viewport_bounds(self):
        """Sol ve sağ kaydırma bölgeleri hariç orta kart görünüm alanının (x1, x2) sınırlarını döner."""
        return self.side_zone_w, self.w - self.side_zone_w

    def _max_scroll(self):
        """Filtrelenmiş kartların toplam genişliğine göre izin verilen en büyük yatay kaydırma pikselini hesaplar."""
        vx1, vx2 = self._viewport_bounds()
        viewport_w = max(1, vx2 - vx1)
        if not self.filtered_items:
            return 0.0
        total_content_w = (
            len(self.filtered_items) * (self.card_w + self.card_gap)
            - self.card_gap
            + self.card_inner_pad * 2
        )
        return max(0.0, float(total_content_w - viewport_w))

    def page_prev(self):
        """Bir ekran genişliği sola atlar."""
        step = float((self.card_w + self.card_gap) * 6)
        self.target_scroll_x = max(0.0, self.target_scroll_x - step)

    def page_next(self):
        """Bir ekran genişliği sağa atlar."""
        step = float((self.card_w + self.card_gap) * 6)
        self.target_scroll_x = min(self._max_scroll(), self.target_scroll_x + step)

    def update_gesture(self, landmarks, fingers, is_pinching=False, now=None):
        """
        Yalnızca açık elin yukarı/aşağı hareketiyle çekmeceyi açar ve kapatır.
        Dönüş: "OPENED", "CLOSED" veya None.
        """
        if not landmarks or len(landmarks) < 21:
            self._clear_vertical_history()
            return None

        # Son 0.45 sn içindeki avuç merkezi (bilek + orta parmak kökü ortası) konumlarını takip et
        now = time.time() if now is None else float(now)
        wrist_x, wrist_y = float(landmarks[0][0]), float(landmarks[0][1])
        palm_x = 0.5 * (wrist_x + float(landmarks[9][0]))
        palm_y = 0.5 * (wrist_y + float(landmarks[9][1]))

        self._motion_history.append((now, palm_x, palm_y))
        cutoff = now - 0.45
        while len(self._motion_history) > 2 and self._motion_history[0][0] < cutoff:
            self._motion_history.pop(0)

        # Çimdik kapalıyken ve en az 2 parmak açıkken baskın dikey savurma hareketini algıla
        ext_fingers = sum(1 for k in ('index', 'middle', 'ring', 'pinky') if fingers.get(k, False))
        if ext_fingers >= 2 and not is_pinching and now >= self._gesture_cooldown_until and len(self._motion_history) >= 3:
            if not self.is_open:
                _, x_low, y_low = max(self._motion_history, key=lambda item: item[2])
                dy_up = palm_y - y_low
                dx_up = palm_x - x_low
                if dy_up <= -55.0 and abs(dy_up) >= abs(dx_up) * 1.25:
                    self.open()
                    self._gesture_cooldown_until = now + 0.85
                    return "OPENED"
            else:
                _, x_high, y_high = min(self._motion_history, key=lambda item: item[2])
                dy_dn = palm_y - y_high
                dx_dn = palm_x - x_high
                if dy_dn >= 75.0 and abs(dy_dn) >= abs(dx_dn) * 1.35:
                    self.close()
                    self._gesture_cooldown_until = now + 0.65
                    return "CLOSED"
        return None

    def get_scroll_zone_dir(self, cursor_pos):
        """İmleç sol boş kaydırma bölgesindeyse -1, sağ boş kaydırma bölgesindeyse +1, aksi halde 0 döner."""
        if not self.is_open or cursor_pos is None or self.current_height < 80:
            return 0
        cx, cy = cursor_pos
        drawer_top = self.h - self.current_height
        if cy < drawer_top + 38 or cy > self.h:
            return 0
        vx1, vx2 = self._viewport_bounds()
        if 0 <= cx <= vx1:
            return -1
        if vx2 <= cx <= self.w:
            return 1
        return 0

    def update_scroll(self, cursor_pos=None):
        """Parmak sol veya sağ boş kaydırma bölgesine girdiğinde kartları o yönde akıcı şekilde kaydırır."""
        if not self.is_open or self.current_height < 80:
            self.edge_scroll_dir = 0
            return

        max_scroll = self._max_scroll()
        zone_dir = self.get_scroll_zone_dir(cursor_pos)

        # İmleç kenar bölgesinin dış kenarına yaklaştıkça kaydırma hızı orantılı artar (11..22 px/kare)
        if zone_dir == -1 and self.target_scroll_x > 0.0:
            cx = float(cursor_pos[0])
            depth = max(0.0, min(1.0, (self.side_zone_w - cx) / max(1.0, float(self.side_zone_w))))
            speed = 11.0 + 11.0 * depth
            self.target_scroll_x = max(0.0, self.target_scroll_x - speed)
            self.edge_scroll_dir = -1
        elif zone_dir == 1 and self.target_scroll_x < max_scroll:
            cx = float(cursor_pos[0])
            vx2 = float(self.w - self.side_zone_w)
            depth = max(0.0, min(1.0, (cx - vx2) / max(1.0, float(self.side_zone_w))))
            speed = 11.0 + 11.0 * depth
            self.target_scroll_x = min(max_scroll, self.target_scroll_x + speed)
            self.edge_scroll_dir = 1
        else:
            self.edge_scroll_dir = 0

        # Yumuşak kaydırma için mevcut konumu hedefe üstel ortalama ile yakınsat
        self.scroll_x = 0.75 * self.scroll_x + 0.25 * self.target_scroll_x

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
        """İmlecin kategori düğmeleri veya sayfalama butonlarından birine gelip gelmediğini döner."""
        if not self.is_open or cursor_pos is None or self.current_height < 100:
            return None
        cx, cy = cursor_pos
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
        """Çekmece açıkken orta kart alanındaki imleç altındaki katalog eşyasını döner."""
        if not self.is_open or cursor_pos is None or self.current_height < 130:
            return None

        cx, cy = cursor_pos
        vx1, vx2 = self._viewport_bounds()
        if cx <= vx1 or cx >= vx2:
            return None

        drawer_top = int(self.h - self.current_height)
        card_y = drawer_top + 42

        for i, item in enumerate(self.filtered_items):
            card_x = int(vx1 + self.card_inner_pad + i * (self.card_w + self.card_gap) - self.scroll_x)
            if (card_x <= cx <= card_x + self.card_w) and (card_y <= cy <= card_y + self.card_h):
                return item

        return None

    def _get_category_counts(self):
        """Başlangıçta önbelleklenen kategori başına eşya sayılarını döner."""
        return self._cat_counts_cache
