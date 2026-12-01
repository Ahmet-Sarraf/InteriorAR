"""
Klasik Sayısal Görüntü İşleme (DIP) Modülü
Piksel ve kenar/frekans uzayında temel görüntü işleme hatlarını uygular:
1. Düşük ışık için CIE LAB uzayında CLAHE (Sınırlı Kontrastlı Adaptif Histogram Eşitleme).
2. AR ışık eşleştirmesi için parlaklık (luma) ve renk sıcaklığı tahmini.
3. Mimari çizgi tespiti için Gaussian Bulanıklaştırma + Canny Kenar Algılama + HoughLinesP.
"""

import cv2
import numpy as np


_CLAHE_ENGINE = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))


def enhance_low_light_clahe(frame_bgr, force=False, disable=False, low_light_thresh=98.0):
    """
    Kare karanlıksa veya `force=True` ise CIE LAB uzayının L kanalına CLAHE uygular.
    Dönüş: (işlenmiş_bgr, uygulandı_mı, ortalama_parlaklık).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr, False, 0.0

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_luma = float(np.mean(l_chan))

    if disable or (not force and mean_luma >= float(low_light_thresh)):
        return frame_bgr, False, mean_luma

    l_eq = _CLAHE_ENGINE.apply(l_chan)
    # Çok karanlık ortamlarda sensör gürültüsünü abartmamak için orijinal L kanalıyla harmanla
    l_blend = cv2.addWeighted(l_eq, 0.78, l_chan, 0.22, 0)
    merged = cv2.merge((l_blend, a_chan, b_chan))
    enhanced_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced_bgr, True, mean_luma


def estimate_ambient_lighting(frame_bgr):
    """
    Web kamerası karesinden gerçek oda aydınlatmasının parlaklık ve renk sıcaklığı oranlarını tahmin eder.
    Dönüş: (ortam_kazancı, ortam_renk_tonu_bgr, ortalama_parlaklık).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return 1.0, (1.0, 1.0, 1.0), 128.0

    # Her karede O(1) hızlı kanal istatistiği için görüntüyü küçült
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))

    # Gerçek parlaklık aralığını [35..215] sanal gölgeleme kazancına [0.68..1.22] eşle
    gain = max(0.68, min(1.22, 0.68 + ((mean_luma - 35.0) / 180.0) * 0.54))

    mean_bgr = np.mean(small.astype(np.float32), axis=(0, 1))
    avg_c = max(1.0, float(np.mean(mean_bgr)))
    raw_tint = np.clip(mean_bgr / avg_c, 0.85, 1.15)
    # Mobilya renklerinin seçilebilir kalması için %45 yumuşak renk tonu uygula
    tint = 0.55 + 0.45 * raw_tint
    return float(gain), (float(tint[0]), float(tint[1]), float(tint[2])), mean_luma


def detect_architectural_lines(frame_bgr, max_lines=35):
    """
    Gri Tonlama -> Gaussian Blur -> Canny -> HoughLinesP hattı ile baskın düz mimari çizgileri tespit eder.
    Dönüş: (çizgi_listesi, kenar_yoğunluğu_oranı).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return [], 0.0

    h, w = frame_bgr.shape[:2]
    scale_x, scale_y = w / 640.0, h / 360.0
    small = cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(blurred, 55, 150)
    edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)

    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=48,
        minLineLength=55,
        maxLineGap=14,
    )

    lines = []
    if raw_lines is not None:
        # Çizgi parçalarını uzunluğa göre azalan sırayla sırala
        segments = []
        for x1, y1, x2, y2 in np.asarray(raw_lines).reshape(-1, 4):
            length = float(np.hypot(x2 - x1, y2 - y1))
            segments.append((length, int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)))
        segments.sort(key=lambda s: s[0], reverse=True)
        lines = [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in segments[:max_lines]]

    return lines, edge_ratio


def draw_hough_edge_overlay(frame_bgr, lines):
    """Tespit edilen Canny+Hough mimari doğru parçalarını kare üzerine yarı saydam çizer."""
    if not lines:
        return
    overlay = frame_bgr.copy()
    for x1, y1, x2, y2 in lines:
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 240, 180), 2, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.55, frame_bgr, 0.45, 0, frame_bgr)
