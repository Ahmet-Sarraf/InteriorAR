"""
Hava Faresi İmleci Modülü
Hıza duyarlı One-Euro (1€) filtresi ile titreşimsiz imleç takibi ve
duruma göre şekil değiştiren (Varsayılan, Üzerinde, Çimdik, Tutuyor, Bekleme) görsel imleç sunar.
"""

import math
import time
import cv2
import numpy as np
from src.text_renderer import put_text


class _OneEuroAxis:
    """Tek eksen için hıza duyarlı 1€ filtresi; sabitken titreşimi, hızlıyken gecikmeyi azaltır."""

    def __init__(self, min_cutoff=1.25, beta=0.018, d_cutoff=1.0):
        """Taban kesim frekansı (min_cutoff), hız duyarlılığı (beta) ve türev filtresini ayarlar."""
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        """Verilen kesim frekansı (Hz) ve örnekleme aralığı (sn) için üstel yumuşatma katsayısını hesaplar."""
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def filter(self, x, t=None):
        """Gelen ham koordinatı zamana bağlı adaptif alçak geçiren filtreden geçirir."""
        if t is None:
            t = time.time()
        x = float(x)
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            self.t_prev = t
            return x

        dt = max(1e-3, min(0.25, t - self.t_prev))
        self.t_prev = t

        # Önce anlık hızı (türevi) yumuşat, ardından hız arttıkça kesim frekansını yükselt
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        self.dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat


class AirCursor:
    """
    One-Euro filtreli ve dinamik görsel durumlu Hava Faresi imleci.
    Durumlar: DEFAULT (Normal), HOVER (Üzerinde), GRAB (Çimdik), HOLDING (Taşıma), DWELL (Bekleme).
    """

    def __init__(self, min_cutoff=1.18, beta=0.022):
        """X ve Y eksenleri için bağımsız 1€ filtrelerini ve başlangıç imleç durumunu oluşturur."""
        self.x = None
        self.y = None
        self.state = "DEFAULT"
        self.dwell_progress = 0.0
        self._filter_x = _OneEuroAxis(min_cutoff=min_cutoff, beta=beta)
        self._filter_y = _OneEuroAxis(min_cutoff=min_cutoff, beta=beta)

    def update(self, raw_point):
        """Ham parmak ucu konumuna 1€ filtresi uygulayarak yumuşatılmış piksel konumu döner."""
        if raw_point is None:
            return None

        now = time.time()
        rx, ry = raw_point
        self.x = self._filter_x.filter(rx, now)
        self.y = self._filter_y.filter(ry, now)
        return (int(round(self.x)), int(round(self.y)))

    def get_pos(self):
        """Son filtrelenmiş imleç konumunu (x, y) tam sayı demeti olarak döner."""
        if self.x is None or self.y is None:
            return None
        return (int(round(self.x)), int(round(self.y)))

    def get_float_pos(self):
        """Alt-piksel (sub-pixel) akıcı mobilya sürüklemesi için kayan noktalı (x, y) imleç konumunu döner."""
        if self.x is None or self.y is None:
            return None
        return (float(self.x), float(self.y))

    def draw(self, frame, state="DEFAULT", progress=0.0, holding_item_name=None):
        """Duruma göre şekil değiştiren imleci ve bekleme ilerleme halkasını çizer."""
        pos = self.get_pos()
        if pos is None:
            return

        cx, cy = pos
        self.state = state
        self.dwell_progress = progress

        # 1. Bekleme süresi dairesel ilerleme halkası (ilerledikçe kırmızı-turuncudan yeşile döner)
        if progress > 0.0:
            radius = 28
            cv2.circle(frame, (cx, cy), radius, (70, 70, 80), 2, lineType=cv2.LINE_AA)
            end_angle = -90 + int(progress * 360)
            fill_b = 40
            fill_g = int(min(255, 120 + progress * 135))
            fill_r = int(max(0, (1.0 - progress) * 255))
            cv2.ellipse(frame, (cx, cy), (radius, radius), 0, -90, end_angle, (fill_b, fill_g, fill_r), 3, lineType=cv2.LINE_AA)

        # 2. Aktif duruma göre imleç simgesi
        if state == "HOLDING":
            cv2.circle(frame, (cx, cy), 18, (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 8, (0, 255, 120), -1, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx - 14, cy), (cx - 6, cy), (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx + 6, cy), (cx + 14, cy), (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 14), (cx, cy - 6), (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (cx, cy + 6), (cx, cy + 14), (0, 215, 255), 2, lineType=cv2.LINE_AA)

            if holding_item_name:
                badge_text = f"TUTULUYOR: {holding_item_name}"
                put_text(frame, badge_text, (cx + 22, cy - 10), 0.44, (0, 255, 255), 1)

        elif state in ("GRAB", "PINCH"):
            cv2.circle(frame, (cx, cy), 14, (0, 255, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1, lineType=cv2.LINE_AA)

        elif state == "HOVER":
            cv2.circle(frame, (cx, cy), 16, (0, 230, 255), 1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 5, (0, 230, 255), -1, lineType=cv2.LINE_AA)

        else:
            cv2.circle(frame, (cx, cy), 12, (180, 180, 190), 1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 4, (0, 220, 255), -1, lineType=cv2.LINE_AA)
            arrow_pts = np.array([
                [cx, cy],
                [cx, cy + 16],
                [cx + 5, cy + 12],
                [cx + 12, cy + 16],
                [cx + 14, cy + 13],
                [cx + 7, cy + 9],
                [cx + 13, cy + 9]
            ], dtype=np.int32)
            cv2.polylines(frame, [arrow_pts], isClosed=True, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
            cv2.fillPoly(frame, [arrow_pts], (40, 200, 255), lineType=cv2.LINE_AA)
