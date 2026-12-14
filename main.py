"""
InteriorAR Studio - Ana Uygulama Giriş Noktası
Web kamerasından el takibini yürütür ve tüm kontrolleri yalnızca el hareketleriyle
StudioController üzerinden güncelleyip 3B stüdyo tuvaline çizer.
"""

import os
import sys
import threading
import time
import cv2

# src altındaki modüllerin doğrudan çözümlenebilmesi için proje kökünü yola ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.controller import StudioController
from src.hand_tracker import HandTracker
from src.image_processing import enhance_low_light_clahe
from src.room_selector import RoomSelector


def _print_startup_banner():
    """Konsola el hareketi kontrol özetini yazdırır."""
    print("=" * 76)
    print("  InteriorAR Studio: Sadece El Hareketli 3B İç Mekan Tasarım Stüdyosu")
    print("=" * 76)
    print("Kontroller (Sağ El & Sol El Görev Ayrımı):")
    print("  - AÇILIŞ EKRANI                : Sağ El (Çimdik veya 0.9 sn Bekleme) ile Oda Seçimi")
    print("  - SAĞ EL (İşaret/Çimdik)       : İmleç, Mobilya Tutma/Taşıma, Çekmece, Palet ve Üst Butonlar")
    print("  - SOL EL (Basılı Tut + Sürükle): Yukarı/Aşağı -> BÜYÜT/KÜÇÜLT | Sağa/Sola -> 360° DÖNDÜR")
    print("  - Üst Araç Çubuğu              : SİL, BOŞ ODA, GERİ AL, İLERİ AL, KAYDET, YÜKLE, FOTO")
    print("  - Çıkış                        : Q veya ESC")
    print("=" * 76)


STUDIO_W = 1280
STUDIO_H = 720
VISION_W = 640
VISION_H = 360


def _open_camera():
    """Web kamerasını düşük gecikmeli yüksek FPS modunda açar; kamera yoksa None döner."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    return cap


def _read_camera_frame(cap, target_size=(VISION_W, VISION_H)):
    ret, raw_frame = cap.read()
    if not ret or raw_frame is None:
        return None
    raw_frame = cv2.flip(raw_frame, 1)
    tw, th = target_size
    if raw_frame.shape[1] != tw or raw_frame.shape[0] != th:
        raw_frame = cv2.resize(raw_frame, (tw, th), interpolation=cv2.INTER_LINEAR)
    return raw_frame


class _CameraStream:
    """Ana çizim döngüsünü cap.read() üzerinde bekletmemek için arka planda en güncel kareyi okur."""

    def __init__(self, cap):
        self._cap = cap
        self._lock = threading.Lock()
        self._running = True
        self._frame = _read_camera_frame(cap)
        self._frame_id = 1 if self._frame is not None else 0
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        while self._running:
            frame = _read_camera_frame(self._cap)
            if frame is None:
                with self._lock:
                    self._frame = None
                break
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def get_latest(self):
        with self._lock:
            return self._frame_id, self._frame

    def stop(self):
        self._running = False
        self._thread.join(timeout=0.5)
        self._cap.release()


def main():
    """Uygulamanın ana döngüsünü çalıştırır."""
    _print_startup_banner()
    cap = _open_camera()
    if cap is None:
        print("[HATA] Web kamerası açılamadı. Bu uygulama yalnızca kamera ve el hareketleriyle çalışır.")
        return

    base_dir = os.path.dirname(os.path.abspath(__file__))
    selector = RoomSelector(base_dir=base_dir, w=STUDIO_W, h=STUDIO_H)
    ctrl = None
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.65, min_tracking_confidence=0.55)
    stream = _CameraStream(cap)

    window_name = "InteriorAR Studio - El Kontrolü"
    cv2.namedWindow(window_name)

    prev_time = time.perf_counter()
    fps = 60.0
    last_frame_id = -1
    proc_frame = None
    right_hand, left_hand = None, None

    try:
        while True:
            frame_id, raw_frame = stream.get_latest()
            if raw_frame is None:
                print("[HATA] Kameradan görüntü alınamadı, uygulamadan çıkılıyor.")
                break

            if frame_id == last_frame_id:
                raw_key = cv2.waitKey(1)
                key = -1 if raw_key < 0 else (raw_key & 0xFFFF if raw_key > 0xFFFF else raw_key)
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print("[INFO] Pencere kapatıldı, uygulamadan çıkılıyor.")
                    break
                if key in (ord('q'), ord('Q'), 27):
                    print("[INFO] Uygulamadan çıkılıyor.")
                    break
                time.sleep(0.001)
                continue

            last_frame_id = frame_id
            curr_time = time.perf_counter()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                fps = 0.88 * fps + 0.12 * (1.0 / dt)

            proc_frame, clahe_applied, _ = enhance_low_light_clahe(raw_frame)
            tracker.process(proc_frame)
            right_hand, left_hand = tracker.get_separated_hands((STUDIO_H, STUDIO_W))

            if ctrl is None:
                selector.clahe_applied = clahe_applied
                chosen_room_id = selector.update(right_hand, tracker)
                if chosen_room_id is not None:
                    ctrl = StudioController(base_dir=base_dir, room_id=chosen_room_id)
                    ctrl.was_pinching_prev = selector.was_pinching_prev
                    ctrl._drawer_gesture_lock_until = time.time() + 0.45
                    print(f"[INFO] Seçilen oda: {ctrl.room.current_size['name']}")
                    base_bg = ctrl.room.get_studio_canvas(STUDIO_W, STUDIO_H)
                    display_frame = base_bg.copy()
                    ctrl.clahe_applied = clahe_applied
                    ctrl.render(display_frame, proc_frame, tracker, (right_hand, left_hand), fps)
                else:
                    display_frame = selector.render(proc_frame, tracker, (right_hand, left_hand), fps)
            else:
                base_bg = ctrl.room.get_studio_canvas(STUDIO_W, STUDIO_H)
                display_frame = base_bg.copy()
                ctrl.clahe_applied = clahe_applied
                ctrl.process_left_hand(left_hand, tracker, frame_h=STUDIO_H, frame_w=STUDIO_W)
                ctrl.process_pointer(right_hand, left_hand, tracker, base_bg, STUDIO_W, STUDIO_H)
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
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
