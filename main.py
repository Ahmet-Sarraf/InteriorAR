"""
InteriorAR Studio - Ana Uygulama Giriş Noktası
Web kamerasından el takibini yürütür ve tüm kontrolleri yalnızca el hareketleriyle
StudioController üzerinden güncelleyip 3B stüdyo tuvaline çizer.
"""

import os
import sys
import time
import cv2

# src altındaki modüllerin doğrudan çözümlenebilmesi için proje kökünü yola ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.controller import StudioController
from src.hand_tracker import HandTracker
from src.image_processing import enhance_low_light_clahe


def _print_startup_banner():
    """Konsola el hareketi kontrol özetini yazdırır."""
    print("=" * 76)
    print("  InteriorAR Studio: Sadece El Hareketli 3B İç Mekan Tasarım Stüdyosu")
    print("=" * 76)
    print("Kontroller (Sağ El & Sol El Görev Ayrımı):")
    print("  - SAĞ EL (İşaret/Çimdik)       : İmleç, Mobilya Tutma/Taşıma, Çekmece, Palet ve Üst Butonlar")
    print("  - SOL EL (Basılı Tut + Sürükle): Yukarı/Aşağı -> BÜYÜT/KÜÇÜLT | Sağa/Sola -> 360° DÖNDÜR")
    print("  - Üst Araç Çubuğu              : SİL, BOŞ ODA, GERİ AL, İLERİ AL, KAYDET, YÜKLE, FOTO")
    print("  - Çıkış                        : Q veya ESC")
    print("=" * 76)


def _open_camera():
    """Web kamerasını 1280x720 çözünürlükte açar; kamera yoksa None döner."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def _read_camera_frame(cap):
    ret, raw_frame = cap.read()
    if not ret:
        return None
    raw_frame = cv2.flip(raw_frame, 1)
    if raw_frame.shape[1] != 1280 or raw_frame.shape[0] != 720:
        raw_frame = cv2.resize(raw_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
    return raw_frame


def main():
    """Uygulamanın ana döngüsünü çalıştırır."""
    _print_startup_banner()
    cap = _open_camera()
    if cap is None:
        print("[HATA] Web kamerası açılamadı. Bu uygulama yalnızca kamera ve el hareketleriyle çalışır.")
        return

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ctrl = StudioController(base_dir=base_dir)
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6)

    window_name = "InteriorAR Studio - El Kontrolü"
    cv2.namedWindow(window_name)

    prev_time = time.time()
    fps = 60.0

    try:
        while True:
            raw_frame = _read_camera_frame(cap)
            if raw_frame is None:
                print("[HATA] Kameradan görüntü alınamadı, uygulamadan çıkılıyor.")
                break

            h, w = raw_frame.shape[:2]
            curr_time = time.time()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            base_bg = ctrl.room.get_studio_canvas(w, h)
            display_frame = base_bg.copy()

            proc_frame, ctrl.clahe_applied, _ = enhance_low_light_clahe(raw_frame)
            tracker.process(proc_frame)
            right_hand, left_hand = tracker.get_separated_hands(raw_frame.shape[:2])

            ctrl.process_left_hand(left_hand, tracker, frame_h=h)
            ctrl.process_pointer(right_hand, left_hand, tracker, base_bg, w, h)
            ctrl.render(display_frame, proc_frame, tracker, (right_hand, left_hand), fps)

            cv2.imshow(window_name, display_frame)
            raw_key = cv2.waitKey(1)
            key = -1 if raw_key < 0 else (raw_key & 0xFFFF if raw_key > 0xFFFF else raw_key)
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[INFO] Pencere kapatıldı, uygulamadan çıkılıyor.")
                break
            if key in (ord('q'), ord('Q'), 27):
                print("[INFO] Uygulamadan çıkılıyor.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
