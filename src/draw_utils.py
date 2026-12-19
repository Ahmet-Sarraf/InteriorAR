"""
Ortak Çizim Yardımcıları Modülü
OpenCV kareleri üzerinde tam kopya almadan hızlı alfa harmanlama (alpha-blend) işlemleri sunar.
"""

import cv2
import numpy as np


def blend_rect(frame, x1, y1, x2, y2, bg_bgr, alpha):
    """Belirtilen dikdörtgen bölgeyi (ROI) tam kare kopyalamadan yerinde yarı saydam boyar."""
    fh, fw = frame.shape[:2]
    # Koordinatları kare sınırlarına kırp ve boş dikdörtgenlerde işlem yapma
    rx1, ry1 = max(0, int(x1)), max(0, int(y1))
    rx2, ry2 = min(fw, int(x2)), min(fh, int(y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = frame[ry1:ry2, rx1:rx2]
    fill = np.empty_like(roi)
    fill[:] = bg_bgr
    cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0, roi)
