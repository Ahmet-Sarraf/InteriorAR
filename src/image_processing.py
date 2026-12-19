"""
Düşük Işık Görüntü İyileştirme Modülü
Karanlık ortamlarda el takibini kararlı tutmak için CIE LAB uzayının L kanalında
CLAHE (Sınırlı Kontrastlı Adaptif Histogram Eşitleme) uygular.
"""

import cv2
import numpy as np


# Her karede yeniden nesne oluşturmamak için paylaşılan tekil CLAHE motoru
_CLAHE_ENGINE = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))


def enhance_low_light_clahe(frame_bgr, force=False, disable=False, low_light_thresh=98.0):
    """
    Kare karanlıksa veya `force=True` ise CIE LAB uzayının L kanalına CLAHE uygular.
    Dönüş: (işlenmiş_bgr, uygulandı_mı, ortalama_parlaklık).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr, False, 0.0

    if disable:
        return frame_bgr, False, 0.0

    if not force:
        # Hızlı parlaklık ölçümü için tam çözünürlük yerine 160x90 önizleme üzerinde ortalama L hesapla
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        mean_luma = float(np.mean(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]))
        if mean_luma >= float(low_light_thresh):
            return frame_bgr, False, mean_luma
    else:
        mean_luma = None

    # Yalnızca parlaklık (L) kanalını eşitleyerek renk tonlarını (a, b) bozmadan kontrastı artır
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    if mean_luma is None:
        mean_luma = float(np.mean(l_chan))

    l_eq = _CLAHE_ENGINE.apply(l_chan)
    # Çok karanlık ortamlarda sensör gürültüsünü abartmamak için orijinal L kanalıyla harmanla
    l_blend = cv2.addWeighted(l_eq, 0.78, l_chan, 0.22, 0)
    merged = cv2.merge((l_blend, a_chan, b_chan))
    enhanced_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced_bgr, True, mean_luma
