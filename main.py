"""
InteriorAR Studio - Ana Uygulama Giriş Noktası
Kamerayı (veya kamerasız fare/klavye modunu) başlatır, görüntü işleme ile el takibini
yürütür ve her kareyi StudioController üzerinden güncelleyip ekrana çizer.
"""

import os
import sys
import time
import cv2
import numpy as np

# src altındaki modüllerin doğrudan çözümlenebilmesi için proje kökünü yola ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.controller import StudioController
from src.hand_tracker import HandTracker
from src.image_processing import enhance_low_light_clahe


def _print_startup_banner():
    """Konsola temel kontrol ve kısayol özetini yazdırır."""
    print("=" * 78)
    print("  InteriorAR Studio: 3B Stüdyo, 2B Kat Planı & Hazır Oda Şablonları Sistemi")
    print("=" * 78)
    print("Kontroller (Sağ El & Sol El Görev Ayrımı):")
    print("  - SAĞ EL (İşaret/Çimdik): İmleç Hareketi, Mobilya Tutma, Sürükleme ve Bırakma")
    print("  - SOL EL (Basılı Tut + Sürükle): Yukarı/Aşağı -> BÜYÜT/KÜÇÜLT | Sağa/Sola -> 360° DÖNDÜR (Bırakınca Sabitler)")
    print("  - Üst Araç Çubuğu       : Zemin (O), Duvar (U), Boyut (B), Canlı AR (A), 3B/2B Plan, Şablonlar")
    print("  - Klavye Kısayolları    : O/U/B, P/A, [/], 1/2/3/0, Z/Y, S/L/TAB, F/K/M, D/,/., R/+/-/C/H, Q/ESC")
    print("=" * 78)


def _open_camera():
    """Web kamerasını açar; argüman veya donanım yoksa kamerasız fare moduna geçer."""
    use_no_camera = (
        ("--no-camera" in sys.argv)
        or ("--mouse" in sys.argv)
        or (os.environ.get("INTERIORAR_NO_CAMERA") == "1")
    )
    cap = None if use_no_camera else cv2.VideoCapture(0)
    has_camera = (cap is not None) and cap.isOpened()
    if not has_camera:
        if cap is not None:
            cap.release()
            cap = None
        print("[INFO] Kamera kullanılmıyor -> Kamerasız Fare + Klavye Stüdyo Modu başlatılıyor.")
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap, has_camera


def _create_mouse_callback(mouse_state):
    """OpenCV penceresi için sol/sağ tık ve tekerlek olaylarını toplayan geri çağrıyı oluşturur."""
    def on_mouse(event, x, y, flags, param):
        mouse_state["pos"] = (int(x), int(y))
        mouse_state["last_move_time"] = time.time()
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse_state["down"] = True
            mouse_state["clicked"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            mouse_state["down"] = False
            mouse_state["released"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            mouse_state["right_clicked"] = True
        elif event == cv2.EVENT_MOUSEWHEEL:
            raw_delta = (flags >> 16) if abs(flags) >= 65536 else flags
            if raw_delta > 32767:
                raw_delta -= 65536
            if raw_delta > 0:
                mouse_state["wheel_delta"] += 1
            elif raw_delta < 0:
                mouse_state["wheel_delta"] -= 1

    return on_mouse


def main():
    """Uygulamanın ana döngüsünü çalıştırır."""
    _print_startup_banner()
    cap, has_camera = _open_camera()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ctrl = StudioController(base_dir=base_dir, has_camera=has_camera)
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6) if has_camera else None

    mouse_state = {
        "pos": None,
        "down": False,
        "clicked": False,
        "released": False,
        "right_clicked": False,
        "wheel_delta": 0,
        "last_move_time": 0.0,
    }
    window_name = "InteriorAR Studio - Air Mouse"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, _create_mouse_callback(mouse_state))

    blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    prev_time = time.time()
    fps = 60.0

    while True:
        # 1. Kamera görüntüsünü oku veya kamerasız boş tuval kullan
        if ctrl.has_camera and cap is not None:
            ret, raw_frame = cap.read()
            if not ret:
                print("[WARN] Kameradan görüntü alınamadı, fare moduna geçiliyor.")
                ctrl.has_camera = False
                ctrl.ar_camera_mode = False
                ctrl.show_pip_camera = False
                raw_frame = blank_frame
            else:
                raw_frame = cv2.flip(raw_frame, 1)
                if raw_frame.shape[1] != 1280 or raw_frame.shape[0] != 720:
                    raw_frame = cv2.resize(raw_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        else:
            raw_frame = blank_frame
        h, w = raw_frame.shape[:2]

        curr_time = time.time()
        dt = curr_time - prev_time
        prev_time = curr_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # 2. Aktif moda göre arka plan tuvalini seç (Canlı AR / 2B Plan / 3B Stüdyo)
        if ctrl.ar_camera_mode and ctrl.has_camera:
            base_bg = ctrl.room.decorate_ar_camera_frame(raw_frame)
        elif ctrl.top_down_mode:
            base_bg = ctrl.room.get_blueprint_canvas(w, h)
        else:
            base_bg = ctrl.room.get_studio_canvas(w, h)
        display_frame = base_bg.copy()

        # 3. Düşük ışıkta CLAHE uygula ve sağ/sol eli ayrıştır
        if ctrl.has_camera and tracker is not None:
            proc_frame, ctrl.clahe_applied, _ = enhance_low_light_clahe(
                raw_frame, force=(ctrl.clahe_mode == "ON"), disable=(ctrl.clahe_mode == "OFF")
            )
            tracker.process(proc_frame)
            right_hand, left_hand = tracker.get_separated_hands((h, w))
        else:
            proc_frame = raw_frame
            ctrl.clahe_applied = False
            right_hand, left_hand = None, None

        # 4. Etkileşimi işle, sahneyi çiz ve klavye girdilerini denetle
        ctrl.process_left_hand(left_hand, tracker, frame_h=h)
        ctrl.process_pointer(right_hand, left_hand, tracker, mouse_state, base_bg, w, h, curr_time)
        ctrl.render(display_frame, raw_frame, proc_frame, tracker, (right_hand, left_hand), fps)

        cv2.imshow(window_name, display_frame)
        raw_key = cv2.waitKey(1)
        key = -1 if raw_key < 0 else (raw_key & 0xFFFF if raw_key > 0xFFFF else raw_key)
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("[INFO] Pencere kapatıldı, uygulamadan çıkılıyor.")
            break
        if not ctrl.handle_key(key, base_bg, raw_frame, w, h):
            print("[INFO] Uygulamadan çıkılıyor.")
            break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
