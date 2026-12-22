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


class FistLockTimer:
    """
    2 saniye kapalı yumruk tutma ile el takibi kilidini açıp kapatan zamanlayıcı.
    Kısa süreli (<0.22 sn) kamera/eklem kopmalarını tolere eder ve tetikleme sonrasında
    yumruk bırakılmadan yeniden tetiklenmeyi engeller.
    """

    def __init__(self, hold_time=2.0, release_grace=0.22, rearm_release_time=0.18):
        """Tutma süresini (`hold_time` sn), anlık kopma toleransını ve bırakma onay süresini ayarlar."""
        self.hold_time = float(hold_time)
        self.release_grace = float(release_grace)
        self.rearm_release_time = float(rearm_release_time)
        self.hold_start = None
        self._last_fist_ts = None
        self._wait_for_release = False
        self._release_since = None

    def update(self, is_fist, now=None):
        """
        Güncel yumruk algılama durumunu işler.
        Dönüş:
            progress (float): 0.0 - 1.0 arası ilerleme oranı
            toggled (bool): Hedef süre dolduğunda yalnızca tek karede True döner
            holding (bool): Yumruk sayacı aktif olarak ilerliyorsa (veya bırakma bekleniyorsa) True
        """
        now_t = time.time() if now is None else float(now)

        # Bir önceki kilit/açma sonrasında kullanıcı yumruğunu açana kadar tekrar sayma
        if self._wait_for_release:
            if is_fist:
                self._release_since = None
                return 0.0, False, True
            if self._release_since is None:
                self._release_since = now_t
            elif (now_t - self._release_since) >= self.rearm_release_time:
                self._wait_for_release = False
                self._release_since = None
            return 0.0, False, False

        if is_fist:
            if self.hold_start is None:
                self.hold_start = now_t
            self._last_fist_ts = now_t
            elapsed = max(0.0, now_t - self.hold_start)
            progress = min(1.0, elapsed / max(0.05, self.hold_time))
            if progress >= 1.0:
                self.hold_start = None
                self._last_fist_ts = None
                self._wait_for_release = True
                self._release_since = None
                return 1.0, True, True
            return progress, False, True

        # Yumruk anlık 1-2 kare kaybolursa sayacı hemen sıfırlama; grace süresi aşılınca temizle
        if self.hold_start is not None and self._last_fist_ts is not None:
            if (now_t - self._last_fist_ts) < self.release_grace:
                elapsed = max(0.0, self._last_fist_ts - self.hold_start)
                progress = min(0.99, elapsed / max(0.05, self.hold_time))
                return progress, False, True

        self.hold_start = None
        self._last_fist_ts = None
        return 0.0, False, False

    def reset(self):
        """Yumruk kilit zamanlayıcısının tüm durumunu sıfırlar."""
        self.hold_start = None
        self._last_fist_ts = None
        self._wait_for_release = False
        self._release_since = None


class WaveExitDetector:
    """
    Açık elle yanlara doğru el sallama (hoşça kal) hareketini algılayarak uygulamayı kapatır.
    Yanlış tetiklemeyi önlemek için 4 uzun parmağın açık olmasını ve `window_s` penceresi
    içinde en az `required_swings` (varsayılan 3: ör. Sağ->Sol->Sağ) yatay salınım ister.
    """

    def __init__(self, window_s=1.50, required_swings=3, min_swing_px=48.0, release_grace=0.30):
        self.window_s = float(window_s)
        self.required_swings = int(required_swings)
        self.min_swing_px = float(min_swing_px)
        self.release_grace = float(release_grace)
        self._anchor_pt = None
        self._extreme_pt = None
        self._current_dir = 0
        self._swings = []
        self._last_open_ts = None

    def reset(self):
        """El sallama izleme durumunu sıfırlar."""
        self._anchor_pt = None
        self._extreme_pt = None
        self._current_dir = 0
        self._swings.clear()
        self._last_open_ts = None

    def update(self, landmarks, tracker, now=None):
        """
        Tek el için el sallama durumunu günceller.
        Dönüş:
            progress (float): 0.0..1.0 arası görsel geri bildirim oranı
            triggered (bool): El sallama tamamlandığında True döner
        """
        now_t = time.time() if now is None else float(now)

        if not self._is_open_waving_hand(landmarks, tracker):
            if self._last_open_ts is None or (now_t - self._last_open_ts) >= self.release_grace:
                self.reset()
                return 0.0, False
            return self._current_progress(now_t), False

        self._last_open_ts = now_t
        # Hem önkol hem bilek eksenli sallamayı yakalamak için üst parmak uçlarının ortalamasını takip et
        wx = (float(landmarks[8][0]) + float(landmarks[12][0]) + float(landmarks[16][0])) / 3.0
        wy = (float(landmarks[8][1]) + float(landmarks[12][1]) + float(landmarks[16][1])) / 3.0
        palm_sz = (
            float(tracker.get_hand_depth_size(landmarks))
            if hasattr(tracker, "get_hand_depth_size")
            else 90.0
        )
        thresh_x = max(self.min_swing_px, palm_sz * 0.55)

        if self._anchor_pt is None:
            self._anchor_pt = (wx, wy)
            self._extreme_pt = (wx, wy)
            return 0.0, False

        # Zaman penceresi dışındaki eski salınımları temizle
        cutoff = now_t - self.window_s
        while self._swings and self._swings[0][0] < cutoff:
            self._swings.pop(0)
        if not self._swings and self._current_dir != 0:
            self._current_dir = 0
            self._anchor_pt = (wx, wy)
            self._extreme_pt = (wx, wy)

        if self._current_dir == 0:
            dx = wx - self._anchor_pt[0]
            dy = wy - self._anchor_pt[1]
            if abs(dx) >= thresh_x and abs(dx) >= abs(dy) * 1.25:
                self._current_dir = 1 if dx > 0.0 else -1
                self._swings.append((now_t, self._current_dir))
                self._extreme_pt = (wx, wy)
            elif abs(dy) > thresh_x * 1.4 and abs(dy) > abs(dx) * 1.4:
                # Dikey (çekmece vb.) harekette yatay çapayı sıfırla
                self._anchor_pt = (wx, wy)
                self._extreme_pt = (wx, wy)
        else:
            # Aynı yönde ilerliyorsa uç noktayı güncelle
            if (self._current_dir > 0 and wx > self._extreme_pt[0]) or (
                self._current_dir < 0 and wx < self._extreme_pt[0]
            ):
                self._extreme_pt = (wx, wy)
            else:
                rev_dx = wx - self._extreme_pt[0]
                rev_dy = wy - self._extreme_pt[1]
                # Zıt yönde yeterli yatay dönüş oluştuğunda yeni salınım kaydet
                if (
                    (self._current_dir * rev_dx) <= -thresh_x
                    and abs(rev_dx) >= abs(rev_dy) * 1.20
                ):
                    self._current_dir = -self._current_dir
                    self._swings.append((now_t, self._current_dir))
                    self._extreme_pt = (wx, wy)

        if len(self._swings) >= self.required_swings:
            self.reset()
            return 1.0, True

        return self._current_progress(now_t), False

    def _current_progress(self, now_t):
        """En az 2 salınım (1 tam yön dönüşü) tamamlandıysa görsel ilerleme oranı döner."""
        cutoff = now_t - self.window_s
        recent = [s for s in self._swings if s[0] >= cutoff]
        if len(recent) < 2:
            return 0.0
        return min(0.95, float(len(recent)) / float(max(1, self.required_swings)))

    @staticmethod
    def _is_open_waving_hand(landmarks, tracker):
        """Elin 4 uzun parmağı açık, yumruksuz ve çimdiksiz el sallama pozunda olduğunu doğrular."""
        if not landmarks or len(landmarks) < 21 or tracker is None:
            return False
        if hasattr(tracker, "is_fist") and tracker.is_fist(landmarks):
            return False
        if hasattr(tracker, "get_pinch"):
            is_pinch, _, _, _ = tracker.get_pinch(landmarks, adaptive=True, was_pinching=False)
            if is_pinch:
                return False
        fingers = tracker.get_fingers_up(landmarks) if hasattr(tracker, "get_fingers_up") else {}
        ext_count = sum(1 for k in ("index", "middle", "ring", "pinky") if fingers.get(k, False))
        return ext_count >= 4
