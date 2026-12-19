"""
Etkileşim ve Bekleme Süresi (Dwell) Modülü
İmlecin etkileşimli bir nesne üzerinde belirli süre sabit kalmasını ölçerek tetikleme üretir.
"""

import time
import numpy as np


class DwellTimer:
    """
    Bekleme süresi (dwell-time) etkileşimini yönetir.
    İmleç bir hedef üzerinde `target_time` saniye sabit durduğunda aktivasyon olayı üretir.
    """

    def __init__(self, target_time=2.0, max_drift_px=45):
        """Tetikleme süresini (`target_time` sn) ve izin verilen sabit durma yarıçapını (`max_drift_px`) ayarlar."""
        self.target_time = target_time
        self.max_drift_px = max_drift_px
        self.start_time = None
        self.anchor_point = None
        self.target_id = None
        self.has_triggered = False

    def update(self, current_point, target_id):
        """
        Zamanlayıcıyı güncel imleç konumu (x, y) ve hedef kimliğiyle günceller.
        Dönüş:
            progress (float): 0.0 - 1.0 arası ilerleme oranı (dairesel yükleme çubuğu için)
            triggered (bool): Hedef süreye ulaşılan karede True döner.
        """
        if current_point is None or target_id is None:
            self.reset()
            return 0.0, False

        curr_x, curr_y = current_point

        # Hedef değiştiyse veya ilk kez giriliyorsa sayacı başlat
        if self.target_id != target_id:
            self.target_id = target_id
            self.anchor_point = (curr_x, curr_y)
            self.start_time = time.time()
            self.has_triggered = False
            return 0.0, False

        # Sabit noktadan fazla uzaklaşıldıysa sayacı yeni noktaya sıfırla
        dist_from_anchor = np.linalg.norm(np.array(current_point) - np.array(self.anchor_point))
        if dist_from_anchor > self.max_drift_px:
            self.anchor_point = (curr_x, curr_y)
            self.start_time = time.time()
            self.has_triggered = False
            return 0.0, False

        # İlerleme yüzdesini hesapla
        elapsed = time.time() - self.start_time
        progress = min(1.0, elapsed / self.target_time)

        # Süre dolduğunda yalnızca tek bir karede tetikleme üret; imleç hedefi bırakana dek tekrarlama
        if progress >= 1.0 and not self.has_triggered:
            self.has_triggered = True
            return 1.0, True

        return progress, False

    def reset(self):
        """Bekleme sayacını sıfırlar."""
        self.start_time = None
        self.anchor_point = None
        self.target_id = None
        self.has_triggered = False
