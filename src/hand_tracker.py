"""
El Takibi Modülü
Google MediaPipe Tasks Vision HandLandmarker (VIDEO modu) ile çift el takibi,
21 eklem noktasının çıkarımı ve Schmitt tetikleyicili çimdik (pinch) algılamasını sağlar.
"""

import math
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from src.text_renderer import put_text


class HandTracker:
    """MediaPipe tabanlı sağ/sol el ayrıştırma ve parmak eklemi takip sınıfı."""

    # AR iskelet çizimi için eklem bağlantıları
    HAND_CONNECTIONS = [
        # Başparmak
        (0, 1), (1, 2), (2, 3), (3, 4),
        # İşaret parmağı
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Orta parmak
        (9, 10), (10, 11), (11, 12),
        # Yüzük parmağı
        (13, 14), (14, 15), (15, 16),
        # Serçe parmak
        (0, 17), (17, 18), (18, 19), (19, 20),
        # Avuç içi bağlantıları
        (5, 9), (9, 13), (13, 17)
    ]

    def __init__(self, model_path=None, max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5):
        """HandLandmarker modelini VIDEO modunda başlatır ve el sürekliliği durumunu hazırlar."""
        if model_path is None:
            curr_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(curr_dir, "assets", "models", "hand_landmarker.task")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"HandLandmarker model dosyası bulunamadı: {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=vision.RunningMode.VIDEO
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None
        # VIDEO modu artan zaman damgası bekler; önceki avuç konumları ise el kimliğini korur
        self._last_ts_ms = 0
        self._prev_right_palm = None
        self._prev_left_palm = None
        self._prev_right_ts = 0.0
        self._prev_left_ts = 0.0
        self._single_flip_streak = 0

    def process(self, frame_bgr):
        """BGR OpenCV karesini MediaPipe Tasks Vision VIDEO modunda işler."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        # MediaPipe VIDEO modu kesinlikle artan milisaniye zaman damgası gerektirir
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_ts_ms:
            now_ms = self._last_ts_ms + 1
        self._last_ts_ms = now_ms
        self.results = self.detector.detect_for_video(mp_image, now_ms)
        return self.results

    def get_hand_landmarks(self, frame_shape):
        """Tespit edilen her el için piksel uzayında 21 adet (x, y, z) eklem listesi döner."""
        h, w = frame_shape[:2]
        hands_list = []

        if self.results and self.results.hand_landmarks:
            for hand_landmarks in self.results.hand_landmarks:
                landmarks = [(float(lm.x * w), float(lm.y * h), float(lm.z)) for lm in hand_landmarks]
                hands_list.append(landmarks)

        return hands_list

    def get_separated_hands(self, frame_shape):
        """
        Aynalanmış görüntüdeki elleri (sağ_el, sol_el) olarak ayırır.
        Ellerin hareket ortasında yer değiştirmemesi için MediaPipe etiketiyle birlikte
        önceki karedeki avuç içi konumlarının sürekliliğini kullanır.
        """
        h, w = frame_shape[:2]
        now_s = time.monotonic()
        # 0.55 sn'den eski avuç izlerini temizle ki yeniden giren el yanlış tarafla eşleşmesin
        if self._prev_right_palm is not None and (now_s - self._prev_right_ts) > 0.55:
            self._prev_right_palm = None
        if self._prev_left_palm is not None and (now_s - self._prev_left_ts) > 0.55:
            self._prev_left_palm = None

        if not self.results or not self.results.hand_landmarks:
            return None, None

        parsed = self._parse_detected_hands(w, h)
        if len(parsed) >= 2:
            return self._assign_two_hands(parsed, now_s)
        if parsed:
            return self._assign_one_hand(parsed[0], w, now_s)
        return None, None

    def _parse_detected_hands(self, w, h):
        """Algılanan elleri piksel eklemleri, avuç merkezi ve aynalanmış sağ/sol etiketiyle paketler."""
        parsed = []
        handedness_list = getattr(self.results, "handedness", None) or []

        for idx, hand_landmarks in enumerate(self.results.hand_landmarks):
            landmarks = [(float(lm.x * w), float(lm.y * h), float(lm.z)) for lm in hand_landmarks]
            # Bilek (0) ve orta parmak kökü (9) ortalaması kararlı avuç merkezi verir
            palm_x = 0.5 * (landmarks[0][0] + landmarks[9][0])
            palm_y = 0.5 * (landmarks[0][1] + landmarks[9][1])

            # Yatay aynalanmış web kamerası karesinde MediaPipe'ın "Left" etiketi kullanıcının SAĞ elidir.
            mp_label = None
            mp_score = 0.0
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                raw_name = getattr(cat, "category_name", "") or getattr(cat, "display_name", "")
                mp_score = float(getattr(cat, "score", 0.0))
                if raw_name == "Left":
                    mp_label = "RIGHT"
                elif raw_name == "Right":
                    mp_label = "LEFT"

            parsed.append({
                "landmarks": landmarks,
                "palm": (palm_x, palm_y),
                "mp_label": mp_label,
                "mp_score": mp_score
            })
        return parsed

    def _assign_two_hands(self, parsed, now_s=None):
        """İki el aynı anda göründüğünde önce konum sürekliliği, sonra etiket ve X sırasıyla eşleştirir."""
        now_s = time.monotonic() if now_s is None else now_s
        self._single_flip_streak = 0
        assigned_two = False
        h0, h1 = parsed[0], parsed[-1]
        # Önceki karedeki avuç konumlarına göre normal ve çapraz eşleşmenin toplam mesafesini karşılaştır
        if len(parsed) == 2 and self._prev_left_palm is not None and self._prev_right_palm is not None:
            d_normal = (
                float(np.hypot(h0["palm"][0] - self._prev_left_palm[0], h0["palm"][1] - self._prev_left_palm[1]))
                + float(np.hypot(h1["palm"][0] - self._prev_right_palm[0], h1["palm"][1] - self._prev_right_palm[1]))
            )
            d_swapped = (
                float(np.hypot(h1["palm"][0] - self._prev_left_palm[0], h1["palm"][1] - self._prev_left_palm[1]))
                + float(np.hypot(h0["palm"][0] - self._prev_right_palm[0], h0["palm"][1] - self._prev_right_palm[1]))
            )
            if min(d_normal, d_swapped) < 260.0 and abs(d_normal - d_swapped) > 25.0:
                if d_normal <= d_swapped:
                    left_info, right_info = h0, h1
                else:
                    left_info, right_info = h1, h0
                assigned_two = True

        # Aksi halde her iki etiket de belirgin ve yüksek güvenliyse MediaPipe etiketine güven
        if not assigned_two and len(parsed) == 2:
            l0, l1 = h0["mp_label"], h1["mp_label"]
            if l0 in ("LEFT", "RIGHT") and l1 in ("LEFT", "RIGHT") and l0 != l1:
                if min(h0["mp_score"], h1["mp_score"]) >= 0.65:
                    left_info = h0 if l0 == "LEFT" else h1
                    right_info = h1 if l0 == "LEFT" else h0
                    assigned_two = True

        # Yedek olarak ekranın yatay sırasını kullan
        if not assigned_two:
            parsed.sort(key=lambda item: item["palm"][0])
            left_info = parsed[0]
            right_info = parsed[-1]

        left_hand = left_info["landmarks"]
        right_hand = right_info["landmarks"]
        self._prev_left_palm = left_info["palm"]
        self._prev_right_palm = right_info["palm"]
        self._prev_left_ts = now_s
        self._prev_right_ts = now_s
        return right_hand, left_hand

    def _assign_one_hand(self, h_info, w, now_s=None):
        """Tek el göründüğünde konum sürekliliği ve ardışık doğrulama eşiğiyle sağ/sol ataması yapar."""
        now_s = time.monotonic() if now_s is None else now_s
        right_hand = left_hand = None
        px, py = h_info["palm"]
        mp_label = h_info["mp_label"]
        mp_score = h_info["mp_score"]

        d_right = (
            float(np.hypot(px - self._prev_right_palm[0], py - self._prev_right_palm[1]))
            if self._prev_right_palm is not None else 9999.0
        )
        d_left = (
            float(np.hypot(px - self._prev_left_palm[0], py - self._prev_left_palm[1]))
            if self._prev_left_palm is not None else 9999.0
        )

        # Mevcut elin kimliğini hızlı sola geçişlerde ve anlık etiket dalgalanmalarında koru
        if d_right < 340.0 and d_right < d_left:
            if mp_label == "LEFT" and mp_score >= 0.95:
                self._single_flip_streak += 1
            else:
                self._single_flip_streak = 0
            assigned = "LEFT" if self._single_flip_streak >= 5 else "RIGHT"
        elif d_left < 260.0 and d_left < d_right:
            if mp_label == "RIGHT" and mp_score >= 0.88:
                self._single_flip_streak += 1
            else:
                self._single_flip_streak = 0
            assigned = "RIGHT" if self._single_flip_streak >= 3 else "LEFT"
        else:
            self._single_flip_streak = 0
            assigned = mp_label if mp_label is not None else ("RIGHT" if px >= (w * 0.42) else "LEFT")

        if assigned == "RIGHT":
            right_hand = h_info["landmarks"]
            self._prev_right_palm = (px, py)
            self._prev_right_ts = now_s
            self._prev_left_palm = None
        else:
            left_hand = h_info["landmarks"]
            self._prev_left_palm = (px, py)
            self._prev_left_ts = now_s
            self._prev_right_palm = None
        return right_hand, left_hand

    def draw_landmarks(self, frame, hands=None, source_shape=None):
        """Sağ ve sol el iskeletlerini görev renkleriyle (turkuaz/mor) kare üzerine çizer."""
        if not self.results or not self.results.hand_landmarks:
            return

        h, w = frame.shape[:2]
        right_hand, left_hand = hands if hands is not None else self.get_separated_hands((h, w))
        # PiP önizlemesi gibi farklı çözünürlükte bir hedef kareye çiziliyorsa koordinatları ölçekle
        if source_shape is not None and hands is not None:
            sh, sw = source_shape[:2]
            sx = float(w) / max(1.0, float(sw))
            sy = float(h) / max(1.0, float(sh))
        else:
            sx, sy = 1.0, 1.0

        for _, hand_pts, bone_col, tag in [
            ("RIGHT", right_hand, (0, 220, 255), "SAĞ EL (Tut/Taşı)"),
            ("LEFT", left_hand, (180, 120, 255), "SOL EL (Boyut/Yön)")
        ]:
            if hand_pts is None:
                continue
            pts = [(int(round(pt[0] * sx)), int(round(pt[1] * sy))) for pt in hand_pts]

            for start_idx, end_idx in self.HAND_CONNECTIONS:
                cv2.line(frame, pts[start_idx], pts[end_idx], bone_col, 2, lineType=cv2.LINE_AA)

            for i, (x, y) in enumerate(pts):
                if i in (4, 8, 12, 16, 20):
                    cv2.circle(frame, (x, y), 5, (0, 255, 120), -1, lineType=cv2.LINE_AA)
                    cv2.circle(frame, (x, y), 7, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(frame, (x, y), 3, bone_col, -1, lineType=cv2.LINE_AA)

            wx, wy = pts[0]
            put_text(frame, tag, (max(6, wx - 45), min(h - 8, wy + 22)), 0.36, bone_col, 1)

    @staticmethod
    def get_fingers_up(landmarks):
        """Hangi parmakların açık/yukarıda olduğunu sözlük olarak döner."""
        if not landmarks or len(landmarks) < 21:
            return {'thumb': False, 'index': False, 'middle': False, 'ring': False, 'pinky': False}

        # Dört uzun parmak için uç noktanın (tip) orta eklemin (PIP) yukarısında olması açıklığı gösterir
        fingers = {
            'index': landmarks[8][1] < landmarks[6][1],
            'middle': landmarks[12][1] < landmarks[10][1],
            'ring': landmarks[16][1] < landmarks[14][1],
            'pinky': landmarks[20][1] < landmarks[18][1],
        }

        # Başparmak yatay açıldığı için serçe parmak köküne (17) olan Öklid mesafesiyle kontrol edilir
        thumb_tip = np.array(landmarks[4][:2])
        pinky_base = np.array(landmarks[17][:2])
        thumb_ip = np.array(landmarks[3][:2])
        fingers['thumb'] = np.linalg.norm(thumb_tip - pinky_base) > np.linalg.norm(thumb_ip - pinky_base)

        return fingers

    @staticmethod
    def get_hand_depth_size(landmarks):
        """Bilekten parmak köklerine (5, 9, 17) olan ortalama mesafeyle elin kameraya yakınlığını tahmin eder."""
        if not landmarks or len(landmarks) < 21:
            return 0.0

        w0 = np.array(landmarks[0][:2], dtype=np.float32)
        m5 = np.array(landmarks[5][:2], dtype=np.float32)
        m9 = np.array(landmarks[9][:2], dtype=np.float32)
        m17 = np.array(landmarks[17][:2], dtype=np.float32)

        return float((np.linalg.norm(m5 - w0) + np.linalg.norm(m9 - w0) + np.linalg.norm(m17 - w0)) / 3.0)

    @staticmethod
    def get_stable_palm_anchor(landmarks):
        """
        Çimdik açma/kapama sırasında parmak uçlarının bükülmesinden etkilenmeyen
        kararlı avuç/tarak merkezi koordinatını (x, y) döner.
        """
        if not landmarks or len(landmarks) < 21:
            return None
        x = (float(landmarks[0][0]) + float(landmarks[5][0]) + float(landmarks[9][0])) / 3.0
        y = (float(landmarks[0][1]) + float(landmarks[5][1]) + float(landmarks[9][1])) / 3.0
        return (x, y)

    @staticmethod
    def get_pinch(landmarks, threshold_px=42, adaptive=False, was_pinching=False):
        """
        Başparmak ucu (4) ile işaret parmağı ucu (8) arasındaki mesafeden
        Schmitt tetikleyici histerezisli çimdik (pinch) durumunu hesaplar.
        """
        if not landmarks or len(landmarks) < 21:
            return False, 0, 0, 9999

        thumb_tip = np.array(landmarks[4][:2], dtype=np.float32)
        index_tip = np.array(landmarks[8][:2], dtype=np.float32)
        dist = float(np.linalg.norm(thumb_tip - index_tip))
        center = (thumb_tip + index_tip) * 0.5

        if adaptive:
            palm_sz = HandTracker.get_hand_depth_size(landmarks)
            if palm_sz < 20.0:
                return False, int(center[0]), int(center[1]), dist

            # Kapalı yumruk parmak uçlarını başparmağa yaklaştırsa da çimdik olarak algılanmamalı
            if HandTracker.is_fist(landmarks):
                return False, int(center[0]), int(center[1]), dist

            # Düz açık elin kameraya yan (profil) dönmesiyle oluşan sahte 2B çakışmaları ele
            if not was_pinching:
                w0 = np.array(landmarks[0][:2], dtype=np.float32)
                t12 = np.array(landmarks[12][:2], dtype=np.float32)
                t16 = np.array(landmarks[16][:2], dtype=np.float32)
                if (
                    float(np.linalg.norm(index_tip - w0)) > palm_sz * 1.15
                    and float(np.linalg.norm(t12 - w0)) > palm_sz * 1.18
                    and float(np.linalg.norm(t16 - w0)) > palm_sz * 1.12
                    and float(np.linalg.norm(index_tip - t12)) < palm_sz * 0.26
                ):
                    return False, int(center[0]), int(center[1]), dist

            # Kameraya doğru parmak uzatıldığında oluşan 3B perspektif kısalmasını telafi et
            dz_norm = abs(float(landmarks[4][2]) - float(landmarks[8][2])) if len(landmarks[4]) >= 3 else 0.0
            dz_excess = max(0.0, dz_norm * 960.0 - palm_sz * 0.38)
            eff_dist = math.hypot(dist, dz_excess * 0.75)

            # Histerezis eşikleri: çimdik başlatma (on) dar, bırakma (off) daha geniş tutularak titreme önlenir
            on_thresh = min(42.0, max(18.0, palm_sz * 0.27))
            off_thresh = on_thresh + min(14.0, max(7.0, palm_sz * 0.10))
        else:
            eff_dist = dist
            on_thresh = float(threshold_px)
            off_thresh = float(threshold_px) + 8.0

        eff_thresh = off_thresh if was_pinching else on_thresh
        is_pinching = (eff_dist < eff_thresh)
        return is_pinching, int(center[0]), int(center[1]), dist

    @staticmethod
    def is_pinch_loosening(landmarks, pinch_dist):
        """Parmakların çimdikten açılmaya başladığını (on_thresh sınırını geçtiğini) kontrol eder."""
        if not landmarks or len(landmarks) < 21:
            return True
        palm_sz = HandTracker.get_hand_depth_size(landmarks)
        on_thresh = min(42.0, max(18.0, palm_sz * 0.27))
        return float(pinch_dist) >= on_thresh

    @staticmethod
    def is_fist(landmarks):
        """
        Elin kapalı yumruk halinde olup olmadığını dönüşten bağımsız 2B eklem oranlarıyla algılar.
        Dört uzun parmağın tamamı avuç içine kıvrılmış ve başparmak yumruğa bitişik olmalıdır;
        çimdik (pinch), açık el, işaret ve başparmak yukarı pozlarını yumruk saymaz.
        """
        if not landmarks or len(landmarks) < 21:
            return False

        palm_sz = HandTracker.get_hand_depth_size(landmarks)
        if palm_sz < 20.0:
            return False

        pts = np.asarray([(float(p[0]), float(p[1])) for p in landmarks], dtype=np.float32)
        wrist = pts[0]
        palm_center = (pts[0] + pts[5] + pts[9] + pts[13] + pts[17]) * 0.2

        # Dört uzun parmağın her biri için uç nokta (tip) orta eklemden (PIP) daha dışarıda olmamalı
        # ve avuç merkezine yakın kıvrılmış olmalıdır.
        for mcp_idx, pip_idx, tip_idx in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            d_tip_w = float(np.linalg.norm(pts[tip_idx] - wrist))
            d_pip_w = float(np.linalg.norm(pts[pip_idx] - wrist))
            d_mcp_w = float(np.linalg.norm(pts[mcp_idx] - wrist))
            d_tip_p = float(np.linalg.norm(pts[tip_idx] - palm_center))

            if d_tip_w > d_pip_w * 1.05:
                return False
            if d_tip_w > d_mcp_w * 1.28:
                return False
            if d_tip_p > palm_sz * 0.82:
                return False

        # Başparmak yukarı (thumbs-up) pozunu elemek için başparmak ucunun yumruk gövdesine yakınlığını iste
        thumb_tip = pts[4]
        min_thumb_dist = min(
            float(np.linalg.norm(thumb_tip - pts[5])),
            float(np.linalg.norm(thumb_tip - pts[6])),
            float(np.linalg.norm(thumb_tip - pts[9])),
            float(np.linalg.norm(thumb_tip - pts[10])),
            float(np.linalg.norm(thumb_tip - palm_center)),
        )
        return min_thumb_dist <= palm_sz * 0.78

    @staticmethod
    def is_peace_sign(landmarks):
        """
        İşaret ve orta parmağın açık (V / zafer işareti), yüzük ve serçe parmağın ise
        kapalı olduğu hızlı klonlama jestini algılar.
        """
        if not landmarks or len(landmarks) < 21:
            return False

        palm_sz = HandTracker.get_hand_depth_size(landmarks)
        if palm_sz < 20.0:
            return False

        if HandTracker.is_fist(landmarks):
            return False
        is_pinch, _, _, _ = HandTracker.get_pinch(landmarks, adaptive=True, was_pinching=False)
        if is_pinch:
            return False

        pts = np.asarray([(float(p[0]), float(p[1])) for p in landmarks], dtype=np.float32)
        wrist = pts[0]
        palm_center = (pts[0] + pts[5] + pts[9] + pts[13] + pts[17]) * 0.2

        # İşaret (8) ve orta (12) parmaklar belirgin biçimde açık/yukarıda olmalı
        for pip_idx, tip_idx in ((6, 8), (10, 12)):
            if pts[tip_idx][1] >= pts[pip_idx][1]:
                return False
            d_tip_w = float(np.linalg.norm(pts[tip_idx] - wrist))
            d_pip_w = float(np.linalg.norm(pts[pip_idx] - wrist))
            if d_tip_w <= d_pip_w * 1.10:
                return False

        # Yüzük (16) ve serçe (20) parmaklar avuç içine kıvrılmış/kapalı olmalı
        for pip_idx, tip_idx in ((14, 16), (18, 20)):
            d_tip_w = float(np.linalg.norm(pts[tip_idx] - wrist))
            d_pip_w = float(np.linalg.norm(pts[pip_idx] - wrist))
            d_tip_p = float(np.linalg.norm(pts[tip_idx] - palm_center))
            if d_tip_w > d_pip_w * 1.06 or d_tip_p > palm_sz * 0.90:
                return False

        # İki parmak arası hafif V açıklığı olmalı (yapışık/yan dönmüş el hareketlerini eler)
        spread = float(np.linalg.norm(pts[8] - pts[12]))
        return spread >= palm_sz * 0.16
