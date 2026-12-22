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
from src.gesture import WaveExitDetector
from src.hand_tracker import HandTracker
from src.home_screen import HomeScreen
from src.image_processing import enhance_low_light_clahe
from src.macos_window import sync_macos_window_view
from src.room_selector import RoomSelector
from src.ui import UIOverlay


def _print_startup_banner():
    """Konsola el hareketi kontrol özetini yazdırır."""
    print("=" * 76)
    print("  InteriorAR Studio: Sadece El Hareketli 3B İç Mekan Tasarım Stüdyosu")
    print("=" * 76)
    print("Kontroller (Sağ El & Sol El Görev Ayrımı):")
    print("  - ANA SAYFA (EV PAKETLERİ)     : Yeni Ev Paketi Oluştur veya Mevcut Pakete Gir (1.8 sn Bekle / Sabit Çimdik)")
    print("  - PAKET İÇİ (6 ODA)            : Oda Seç veya ← GERİ ile Diğer Paketlere Dön")
    print("  - SAĞ EL (İşaret/Çimdik)       : İmleç, Mobilya Tutma/Taşıma, Çekmece, Palet ve Üst Butonlar")
    print("  - ODADAN ÇIKIŞ (OTO-KAYIT)     : Sol alt 'ODADAN ÇIK' üzerinde 2 sn bekle -> Kaydet & Paket Odalarına Dön")
    print("  - SOL EL (Basılı Tut + Sürükle): Yukarı/Aşağı -> BÜYÜT/KÜÇÜLT | Sağa/Sola -> 360° DÖNDÜR")
    print("  - HIZLI KLONLA (V İşareti/KOPYALA): İki parmak (V) 0.8 sn tut veya üstten KOPYALA -> Boyut & yönle klonla")
    print("  - YUMRUK KİLİDİ (2 sn Tut)     : El kontrolünü kilitle (el yoksayılır) / Tekrar 2 sn yumrukla aç")
    print("  - EL SALLAMA (Hoşça Kal)       : Açık elle 2-3 kez yanlara el sallayınca 3 sn geri sayıp otomatik kaydederek kapatır")
    print("  - Tam Ekran / Çıkış            : F (Tam Ekran) | Q veya ESC (Çıkış)")
    print("=" * 76)


# Ana tasarım tuvali çözünürlüğü ve el takibi için küçültülmüş kamera işleme çözünürlüğü
STUDIO_W = 1280
STUDIO_H = 720
VISION_W = 640
VISION_H = 360
_LETTERBOX_BGR = (18, 20, 25)
WAVE_EXIT_DELAY_SECONDS = 3.0


def _present_frame_for_window(display_frame, win_w, win_h):
    """
    Tam ekran veya yeniden boyutlandırılmış pencerenin en-boy oranına göre 16:9 stüdyo tuvalini
    bozmadan/uzatmadan koyu stüdyo kenarlıklarıyla ortalar (macOS 16:10 çentik/üst bozulmasını önler).
    """
    if display_frame is None or win_w < 200 or win_h < 200:
        return display_frame

    fh, fw = display_frame.shape[:2]
    frame_aspect = float(fw) / max(1.0, float(fh))
    win_aspect = float(win_w) / max(1.0, float(win_h))
    if not (0.4 <= win_aspect <= 3.5) or abs(win_aspect - frame_aspect) <= 0.015:
        return display_frame

    if win_aspect < frame_aspect:
        # 16:10 MacBook gibi daha dikey ekranlarda üst/alt stüdyo kenarlığı ekle (üst çentik/menü alanını korur)
        out_h = max(fh, int(round(float(fw) / win_aspect)))
        pad_total = out_h - fh
        pad_top = pad_total // 2
        pad_bot = pad_total - pad_top
        return cv2.copyMakeBorder(
            display_frame, pad_top, pad_bot, 0, 0, cv2.BORDER_CONSTANT, value=_LETTERBOX_BGR
        )

    # 21:9 ultra geniş ekranlarda sol/sağ stüdyo kenarlığı ekle
    out_w = max(fw, int(round(float(fh) * win_aspect)))
    pad_total = out_w - fw
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return cv2.copyMakeBorder(
        display_frame, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=_LETTERBOX_BGR
    )


def _get_window_rect_safe(window_name):
    """Pencerenin güncel (genişlik, yükseklik) değerlerini döner; macOS'ta koyu tam ekran ve imageView hizasını da senkronize eder."""
    mac_size = sync_macos_window_view(window_name, bg_bgr=_LETTERBOX_BGR)
    if mac_size is not None:
        return mac_size
    try:
        _, _, w, h = cv2.getWindowImageRect(window_name)
        return int(w), int(h)
    except cv2.error:
        return STUDIO_W, STUDIO_H


def _toggle_fullscreen(window_name):
    """Pencereyi tam ekran ve normal pencere modu arasında güvenli biçimde geçirir."""
    try:
        curr = cv2.getWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN)
        target = cv2.WINDOW_NORMAL if curr == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, target)
        if target == cv2.WINDOW_NORMAL:
            cv2.resizeWindow(window_name, STUDIO_W, STUDIO_H)
    except cv2.error:
        pass


def _open_camera():
    """Web kamerasını düşük gecikmeli yüksek FPS modunda açar; kamera yoksa None döner."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        return None
    # Kuyruk birikmesini önleyip anlık görüntü almak için tampon boyutunu 1 karede tut
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    return cap


def _read_camera_frame(cap, target_size=(VISION_W, VISION_H)):
    """Kameradan tek kare okur, kullanıcıya doğal gelmesi için yatay aynalar ve hedef boyuta ölçekler."""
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
        """İlk kareyi senkron okur ve sürekli yakalama iş parçacığını (daemon) başlatır."""
        self._cap = cap
        self._lock = threading.Lock()
        self._running = True
        self._frame = _read_camera_frame(cap)
        self._frame_id = 1 if self._frame is not None else 0
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        """Kamera açık olduğu sürece en yeni kareyi kilit altında günceller ve sayaç artırır."""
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
        """En son yakalanan karenin sıra numarasını ve görüntüsünü iş parçacığı güvenli biçimde döner."""
        with self._lock:
            return self._frame_id, self._frame

    def stop(self):
        """Arka plan okuma döngüsünü durdurur ve kamera kaynağını serbest bırakır."""
        self._running = False
        self._thread.join(timeout=0.5)
        self._cap.release()


def main():
    """Uygulamanın ana kamera, el takibi ve 3 aşamalı ekran durum makinesi döngüsünü çalıştırır."""
    _print_startup_banner()
    cap = _open_camera()
    if cap is None:
        print("[HATA] Web kamerası açılamadı. Bu uygulama yalnızca kamera ve el hareketleriyle çalışır.")
        return

    # Ekran durum nesneleri: HomeScreen -> RoomSelector -> StudioController sırasıyla yönetilir
    base_dir = os.path.dirname(os.path.abspath(__file__))
    home_screen = HomeScreen(base_dir=base_dir, w=STUDIO_W, h=STUDIO_H)
    active_package = None
    selector = None
    ctrl = None
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.60, min_tracking_confidence=0.45)
    stream = _CameraStream(cap)

    window_name = "InteriorAR Studio - El Kontrolü"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
    cv2.resizeWindow(window_name, STUDIO_W, STUDIO_H)
    sync_macos_window_view(window_name, bg_bgr=_LETTERBOX_BGR)

    prev_time = time.perf_counter()
    fps = 60.0
    last_frame_id = -1
    proc_frame = None
    right_hand, left_hand = None, None
    wave_right = WaveExitDetector()
    wave_left = WaveExitDetector()
    wave_guard_until = time.monotonic() + 1.20
    wave_exit_deadline = None

    try:
        while True:
            frame_id, raw_frame = stream.get_latest()
            if raw_frame is None:
                print("[HATA] Kameradan görüntü alınamadı, uygulamadan çıkılıyor.")
                break

            # Yeni kamera karesi gelmediyse aynı kareyi tekrar işlemeden pencere olaylarını dinle
            if frame_id == last_frame_id:
                if wave_exit_deadline is not None and time.monotonic() >= wave_exit_deadline:
                    print("[INFO] El sallama geri sayımı tamamlandı, uygulamadan çıkılıyor.")
                    break
                raw_key = cv2.waitKey(1)
                key = -1 if raw_key < 0 else (raw_key & 0xFFFF if raw_key > 0xFFFF else raw_key)
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print("[INFO] Pencere kapatıldı, uygulamadan çıkılıyor.")
                    break
                if key in (ord('q'), ord('Q'), 27):
                    print("[INFO] Uygulamadan çıkılıyor.")
                    break
                if key in (ord('f'), ord('F')):
                    _toggle_fullscreen(window_name)
                time.sleep(0.001)
                continue

            # Anlık kare süresinden üstel hareketli ortalama (EMA) ile yumuşatılmış FPS hesapla
            last_frame_id = frame_id
            curr_time = time.perf_counter()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                fps = 0.88 * fps + 0.12 * (1.0 / dt)

            # Karanlık ortamlarda el tespitini güçlendir ve sağ/sol eli tuval koordinatlarına ayır
            proc_frame, clahe_applied, _ = enhance_low_light_clahe(raw_frame)
            tracker.process(proc_frame)
            right_hand, left_hand = tracker.get_separated_hands((STUDIO_H, STUDIO_W))

            # El sallama geri sayımı başlamadıysa aktif ekranı güncelle; geri sayımda etkileşimi dondur
            now_mono = time.monotonic()
            in_wave_countdown = wave_exit_deadline is not None
            eff_right = None if in_wave_countdown else right_hand
            eff_left = None if in_wave_countdown else left_hand

            # Durum 1: Ana Sayfa (Ev Paketleri seçimi veya yeni paket oluşturma)
            if ctrl is None and selector is None:
                home_screen.clahe_applied = clahe_applied
                home_evt = home_screen.update(eff_right, tracker) if not in_wave_countdown else None
                if home_evt is not None and home_evt[0] == "OPEN_PACKAGE":
                    pkg_id = home_evt[1]
                    active_package = home_screen.manager.get_package(pkg_id)
                    pkg_name = active_package["name"] if active_package else pkg_id
                    print(f"[INFO] Ev paketi açıldı: {pkg_name} ({pkg_id})")
                    selector = RoomSelector(
                        base_dir=base_dir,
                        w=STUDIO_W,
                        h=STUDIO_H,
                        package_id=pkg_id,
                        package_name=pkg_name,
                        show_back_button=True,
                    )
                    # Ekran geçişinde basılı kalan çimdik hareketinin yeni ekranda yanlış tıklama yapmasını önle
                    selector.was_pinching_prev = home_screen.was_pinching_prev
                    selector.clahe_applied = clahe_applied
                    display_frame = selector.render(proc_frame, tracker, (right_hand, left_hand), fps)
                else:
                    display_frame = home_screen.render(proc_frame, tracker, (right_hand, left_hand), fps)
            # Durum 2: Seçilen ev paketi içindeki 6 odadan birini seçme ekranı
            elif ctrl is None and selector is not None:
                selector.clahe_applied = clahe_applied
                sel_result = selector.update(eff_right, tracker) if not in_wave_countdown else None
                if sel_result == RoomSelector.BACK_ACTION:
                    was_pinch = selector.was_pinching_prev
                    selector = None
                    active_package = None
                    home_screen.refresh(reset_guard=True)
                    home_screen.was_pinching_prev = was_pinch
                    home_screen.clahe_applied = clahe_applied
                    print("[INFO] Ev paketleri ana sayfasına dönüldü.")
                    display_frame = home_screen.render(proc_frame, tracker, (right_hand, left_hand), fps)
                elif sel_result is not None:
                    pkg_id = active_package["id"] if active_package else None
                    pkg_name = active_package["name"] if active_package else None
                    ctrl = StudioController(
                        base_dir=base_dir,
                        room_id=sel_result,
                        package_id=pkg_id,
                        package_name=pkg_name,
                        auto_load=True,
                    )
                    ctrl.was_pinching_prev = selector.was_pinching_prev
                    # Oda açılır açılmaz el hareketiyle çekmecenin istemeden açılmasını kısa süre kilitle
                    ctrl._drawer_gesture_lock_until = time.time() + 0.45
                    print(f"[INFO] Seçilen oda: {pkg_name} -> {ctrl.room.current_size['name']}")
                    base_bg = ctrl.room.get_studio_canvas(STUDIO_W, STUDIO_H)
                    display_frame = base_bg.copy()
                    ctrl.clahe_applied = clahe_applied
                    ctrl.render(display_frame, proc_frame, tracker, (right_hand, left_hand), fps)
                else:
                    display_frame = selector.render(proc_frame, tracker, (right_hand, left_hand), fps)
            # Durum 3: Aktif 3B oda tasarım stüdyosu (sol el dönüşüm, sağ el imleç ve yerleştirme)
            else:
                base_bg = ctrl.room.get_studio_canvas(STUDIO_W, STUDIO_H)
                display_frame = base_bg.copy()
                ctrl.clahe_applied = clahe_applied
                if not in_wave_countdown:
                    ctrl.process_fist_lock(eff_right, eff_left, tracker, frame_h=STUDIO_H)
                    ctrl.process_left_hand(eff_left, tracker, frame_h=STUDIO_H, frame_w=STUDIO_W)
                    ctrl.process_pointer(eff_right, eff_left, tracker, base_bg, STUDIO_W, STUDIO_H)
                if ctrl.exit_requested:
                    was_pinch = ctrl.was_pinching_prev
                    exited_room = ctrl.room.preset["title"]
                    ctrl = None
                    print(f"[INFO] Odadan çıkıldı ve otomatik kaydedildi: {exited_room}")
                    selector.refresh_saved_badges(reset_guard=True)
                    selector.was_pinching_prev = was_pinch
                    selector.clahe_applied = clahe_applied
                    display_frame = selector.render(proc_frame, tracker, (right_hand, left_hand), fps)
                else:
                    ctrl.render(display_frame, proc_frame, tracker, (right_hand, left_hand), fps)

            # El sallama ile 3 sn geri sayımlı çıkış kontrolü
            if wave_exit_deadline is None:
                allow_wave = now_mono >= wave_guard_until and (
                    ctrl is None
                    or (
                        not ctrl.is_input_locked
                        and not ctrl.fist_hold_active
                        and ctrl.held_item is None
                        and not ctrl.is_scaling_mode
                    )
                )
                if allow_wave:
                    w_prog_r, w_trig_r = wave_right.update(right_hand, tracker, now=now_mono)
                    w_prog_l, w_trig_l = wave_left.update(left_hand, tracker, now=now_mono)
                    wave_progress = max(w_prog_r, w_prog_l)
                    if w_trig_r or w_trig_l:
                        wave_exit_deadline = now_mono + WAVE_EXIT_DELAY_SECONDS
                        print(f"[INFO] El sallama algılandı, uygulama {WAVE_EXIT_DELAY_SECONDS:.0f} saniye sonra kapanacak.")
                else:
                    wave_right.reset()
                    wave_left.reset()
                    wave_progress = 0.0
            else:
                wave_progress = 1.0

            win_w, win_h = _get_window_rect_safe(window_name)
            if wave_exit_deadline is not None:
                rem_s = max(0.0, wave_exit_deadline - now_mono)
                UIOverlay.draw_wave_exit_overlay(
                    display_frame,
                    progress=1.0,
                    exiting=True,
                    countdown_s=rem_s,
                    total_s=WAVE_EXIT_DELAY_SECONDS,
                )
                cv2.imshow(window_name, _present_frame_for_window(display_frame, win_w, win_h))
                sync_macos_window_view(window_name, bg_bgr=_LETTERBOX_BGR)
                if rem_s <= 0.0:
                    print("[INFO] El sallama geri sayımı tamamlandı, uygulamadan çıkılıyor.")
                    break
            else:
                if wave_progress > 0.0:
                    UIOverlay.draw_wave_exit_overlay(display_frame, progress=wave_progress, exiting=False)
                cv2.imshow(window_name, _present_frame_for_window(display_frame, win_w, win_h))
                sync_macos_window_view(window_name, bg_bgr=_LETTERBOX_BGR)
            raw_key = cv2.waitKey(1)
            key = -1 if raw_key < 0 else (raw_key & 0xFFFF if raw_key > 0xFFFF else raw_key)
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[INFO] Pencere kapatıldı, uygulamadan çıkılıyor.")
                break
            if key in (ord('q'), ord('Q'), 27):
                print("[INFO] Uygulamadan çıkılıyor.")
                break
            if key in (ord('f'), ord('F')):
                _toggle_fullscreen(window_name)
    finally:
        # Uygulama Q/ESC veya pencere kapatma ile sonlanırsa aktif oda tasarımını kaybetmeden kaydet
        if ctrl is not None and not ctrl.exit_requested:
            ctrl.save_and_exit_room()
            print(f"[INFO] Çıkışta otomatik kaydedildi: {ctrl.room.preset['title']}")
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
