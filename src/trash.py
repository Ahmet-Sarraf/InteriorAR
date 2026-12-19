"""
Çöp Kutusu Bırakma Alanı Modülü
Mobilya taşırken sol alt köşede beliren ve 3B duvarlarla çakışmayan silme kapsülünü yönetir.
"""

import math
import time
import cv2
import numpy as np
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size


class TrashCan:
    """Taşıma sırasında beliren sol alt silme kapsülü."""

    def __init__(self, center=(170, 642), half_w=142, half_h=22):
        self.center = center
        self.half_w = half_w
        self.half_h = half_h

    def contains_point(self, pt):
        """İmleç koordinatının (x, y) sol alt silme kapsülü içinde olup olmadığını kontrol eder."""
        if pt is None:
            return False
        cx, cy = self.center
        x, y = pt
        return (abs(x - cx) <= self.half_w + 10) and (abs(y - cy) <= self.half_h + 8)

    def draw(self, frame, is_holding=False, is_hovered=False):
        """Yalnızca bir eşya tutulurken silme kapsülünü çizer; aksi halde ekranı temiz bırakır."""
        if not is_holding:
            return

        # Eşya sürüklenirken dikkat çekmek için kapsül genişliğine yumuşak sinüs nabzı uygula
        cx, cy = self.center
        pulse = int(math.sin(time.time() * 8.0) * 4.0)
        hw = self.half_w + (10 if is_hovered else pulse)
        hh = self.half_h + (4 if is_hovered else 0)

        x1, y1 = cx - hw, cy - hh
        x2, y2 = cx + hw, cy + hh

        if is_hovered:
            bg_col = (25, 25, 195)       # Üzerindeyken parlak kırmızı
            border_col = (90, 90, 255)
            alpha = 0.92
        else:
            bg_col = (24, 22, 78)        # Nabız efektli koyu yakut tonu
            border_col = (65, 65, 235)
            alpha = 0.84

        blend_rect(frame, x1, y1, x2, y2, bg_col, alpha)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if is_hovered else 1, lineType=cv2.LINE_AA)

        # Kapsülün sol tarafına kompakt çöp kutusu simgesi çiz
        ix = x1 + 26
        iy = cy + 2
        icon_col = (255, 255, 255) if is_hovered else (210, 210, 255)
        bw, bh = 9, 13
        top_y = iy - 5
        bot_y = top_y + bh
        pts_body = np.array([
            [ix - bw, top_y],
            [ix + bw, top_y],
            [ix + bw - 2, bot_y],
            [ix - bw + 2, bot_y]
        ], dtype=np.int32)
        cv2.polylines(frame, [pts_body], isClosed=True, color=icon_col, thickness=2, lineType=cv2.LINE_AA)
        cv2.line(frame, (ix - 3, top_y + 3), (ix - 2, bot_y - 2), icon_col, 1, lineType=cv2.LINE_AA)
        cv2.line(frame, (ix + 3, top_y + 3), (ix + 2, bot_y - 2), icon_col, 1, lineType=cv2.LINE_AA)

        # İmleç üzerindeyken çöp kutusunun kapağını hafifçe aralanmış açıda çiz
        if is_hovered:
            cv2.line(frame, (ix - bw - 2, top_y - 2), (ix + bw + 2, top_y - 8), icon_col, 2, lineType=cv2.LINE_AA)
        else:
            cv2.line(frame, (ix - bw - 2, top_y), (ix + bw + 2, top_y), icon_col, 2, lineType=cv2.LINE_AA)

        label = "BIRAKINCA SİLİNİR!" if is_hovered else "SİLMEK İÇİN BURAYA BIRAKIN"
        (_, th), _ = get_text_size(label, 0.40, 2 if is_hovered else 1)
        tx = ix + 20
        ty = cy + th // 2
        put_text(frame, label, (tx, ty), 0.40, (255, 255, 255) if is_hovered else (230, 220, 255), 2 if is_hovered else 1)
