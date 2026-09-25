"""
InteriorAR - Main Application
Touchless Spatial AR Interior Design Assistant with Air Mouse System
Pair-programmed by Antigravity
"""

import sys
import os
import time
import cv2
import numpy as np

# Ensure src modules are resolvable
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.hand_tracker import HandTracker
from src.gesture import DwellTimer
from src.furniture import FurnitureItem
from src.ui import UIOverlay
from src.cursor import AirCursor


def main():
    print("=" * 65)
    print("  InteriorAR Studio: Air Mouse & Spatial Design Assistant")
    print("=" * 65)
    print("Kontroller (Hava Faresi):")
    print("  - Isaret Parmagi        : Mouse Imlecini hareket ettirir")
    print("  - 1. Cimdik (Tek Tik)   : Esyayi TUTAR (Parmaklari acip rahat tasiyabilirsiniz)")
    print("  - 2. Cimdik (Tek Tik)   : Esyayi odaya BIRAKIR / SABITLER")
    print("  - 1.8 sn Uzerinde Bekle : Renk & Dondurme Menusunu acar")
    print("  - 0.8 sn Butonda Bekle  : Rengi secer / dondurur")
    print("Klavye Kisayollari:")
    print("  - TAB                   : Sonraki Mobilyaya Gec")
    print("  - B                     : Studio Tuvali / Canli Kamera Gecisi")
    print("  - V                     : Kose Kamera Onizlemesini Ac / Kapat")
    print("  - R                     : 45 derece dondur")
    print("  - + / -                 : Buyut / Kucult")
    print("  - Q / ESC               : Cikis")
    print("=" * 65)

    # Initialize Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera acilamadi. Lutfen izinleri kontrol edin.")
        return

    # Request 1280x720 HD stream
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Load 3D Furniture Items from assets
    models_dir = os.path.join(os.path.dirname(__file__), "assets", "models")
    furniture_catalog = [
        FurnitureItem("Modern Berjer",    os.path.join(models_dir, "chairModernCushion.obj"), initial_pos=(640, 440), initial_scale=260.0),
        FurnitureItem("Ayakli Lambader", os.path.join(models_dir, "lampRoundFloor.obj"),      initial_pos=(640, 440), initial_scale=290.0),
        FurnitureItem("Yemek Masasi",    os.path.join(models_dir, "table.obj"),               initial_pos=(640, 440), initial_scale=250.0),
        FurnitureItem("Tasarim Kanepe",  os.path.join(models_dir, "loungeDesignSofa.obj"),   initial_pos=(640, 440), initial_scale=250.0),
        FurnitureItem("Cam Sehpa",       os.path.join(models_dir, "tableCoffeeGlass.obj"),    initial_pos=(640, 440), initial_scale=250.0),
        FurnitureItem("Saksi Bitkisi",   os.path.join(models_dir, "pottedPlant.obj"),         initial_pos=(640, 440), initial_scale=270.0),
    ]
    active_idx = 0

    # Hand Tracking, Gesture & Cursor Engines
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6)
    cursor = AirCursor(smoothing_factor=0.35)
    item_dwell_timer = DwellTimer(target_time=1.8, max_drift_px=45)
    menu_dwell_timer = DwellTimer(target_time=0.8, max_drift_px=32)

    # State variables
    held_item = None
    offset_x = 0
    offset_y = 0
    was_pinching_prev = False

    menu_open = False
    active_menu_buttons = []

    show_studio_canvas = True  # Clean studio background by default
    show_pip_camera = True     # Small corner preview

    status_message = "Hos Geldiniz! Elinizi kameraya gostererek mouse imlecini yonetin."
    status_type = "INFO"
    status_timer = time.time()

    prev_time = time.time()
    fps = 60.0
    prev_two_hand_dist = None

    # Pre-generate base studio canvas for maximum performance
    studio_base = UIOverlay.create_studio_canvas(1280, 720)

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("[WARN] Kameradan goruntu alinamadi.")
            break

        # Mirror horizontally for natural webcam interaction
        raw_frame = cv2.flip(raw_frame, 1)
        h, w = raw_frame.shape[:2]

        # Calculate FPS
        curr_time = time.time()
        dt = curr_time - prev_time
        prev_time = curr_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # Decide background: Clean Studio Canvas or Live Camera
        if show_studio_canvas:
            display_frame = studio_base.copy()
        else:
            display_frame = raw_frame.copy()

        # Process hands in background
        tracker.process(raw_frame)
        hands = tracker.get_hand_landmarks((h, w))

        active_item = furniture_catalog[active_idx]
        current_mode = "IMLEC SERBEST (Eli Bekliyor)"
        cursor_state = "DEFAULT"
        dwell_progress = 0.0
        cursor_pos = None

        if len(hands) > 0:
            primary_hand = hands[0]
            # Use Index fingertip (landmark 8) as pointer
            raw_finger_tip = (primary_hand[8][0], primary_hand[8][1])
            cursor_pos = cursor.update(raw_finger_tip)

            # Check pinch state
            is_pinching, px, py, pinch_dist = tracker.get_pinch(primary_hand, threshold_px=40)

            # Single-click edge detection (trigger only on first frame of pinch)
            pinch_clicked = is_pinching and not was_pinching_prev
            was_pinching_prev = is_pinching

            # Two-hand scaling gesture
            if len(hands) >= 2 and held_item is None:
                hand1_pinch, h1_x, h1_y, _ = tracker.get_pinch(hands[0], threshold_px=42)
                hand2_pinch, h2_x, h2_y, _ = tracker.get_pinch(hands[1], threshold_px=42)

                if hand1_pinch and hand2_pinch:
                    current_mode = "IKI EL ILE OLCUKLENDIRME"
                    curr_two_hand_dist = np.linalg.norm(np.array([h1_x, h1_y]) - np.array([h2_x, h2_y]))
                    if prev_two_hand_dist is not None:
                        delta_scale = (curr_two_hand_dist - prev_two_hand_dist) * 0.8
                        active_item.update_transform(delta_scale=delta_scale)
                    prev_two_hand_dist = curr_two_hand_dist
                else:
                    prev_two_hand_dist = None
            else:
                prev_two_hand_dist = None

            # AIR MOUSE: STICKY PICK & PLACE (Click to Grab -> Move Freely -> Click to Place)
            if pinch_clicked and prev_two_hand_dist is None:
                if held_item is None:
                    # Check if clicking on the active furniture item
                    if active_item.contains_point(cursor_pos):
                        held_item = active_item
                        offset_x = active_item.pos[0] - cursor_pos[0]
                        offset_y = active_item.pos[1] - cursor_pos[1]
                        status_message = f"TUTULUYOR: {active_item.name} - Rahatca tasiyin, birakmak icin tekrar cimdik yapin."
                        status_type = "HOLDING"
                        status_timer = time.time()
                        menu_open = False
                        item_dwell_timer.reset()
                else:
                    # Second pinch: Place item!
                    status_message = f"YERLESTIRILDI: {held_item.name} odaya sabitlendi."
                    status_type = "SUCCESS"
                    status_timer = time.time()
                    held_item = None

            # Update item position while held (user hand is free, no continuous pinch needed!)
            if held_item is not None:
                held_item.pos[0] = cursor_pos[0] + offset_x
                held_item.pos[1] = cursor_pos[1] + offset_y
                current_mode = f"TASIYOR: {held_item.name}"
                cursor_state = "HOLDING"
                item_dwell_timer.reset()

            # Hover & Dwell-Time Interaction (when NOT holding an item)
            elif not is_pinching:
                if menu_open:
                    current_mode = "AYAR MENUSU"
                    # Check if hovering over any color/action button
                    hovered_btn = None
                    for btn in active_menu_buttons:
                        bx1, by1, bx2, by2 = btn["bbox"]
                        if bx1 <= cursor_pos[0] <= bx2 and by1 <= cursor_pos[1] <= by2:
                            hovered_btn = btn
                            break

                    if hovered_btn:
                        cursor_state = "DWELL"
                        btn_prog, btn_trig = menu_dwell_timer.update(cursor_pos, hovered_btn["name"])
                        dwell_progress = btn_prog

                        if btn_trig:
                            action = hovered_btn.get("action")
                            if action == "rotate":
                                active_item.update_transform(delta_rot=45)
                                status_message = f"{active_item.name} 45 derece donduruldu."
                            elif action == "close":
                                menu_open = False
                                status_message = "Ayar menusu kapatildi."
                            else:
                                active_item.custom_color = hovered_btn["bgr"]
                                status_message = f"Renk guncellendi: {hovered_btn['name']}"
                            status_type = "INFO"
                            status_timer = time.time()
                            menu_dwell_timer.reset()
                    else:
                        menu_dwell_timer.reset()
                        cursor_state = "HOVER"

                else:
                    # Hovering on furniture to open menu
                    if active_item.contains_point(cursor_pos):
                        cursor_state = "DWELL"
                        current_mode = "ESYA UZERINDE BEKLEME"
                        prog, triggered = item_dwell_timer.update(cursor_pos, active_item.name)
                        dwell_progress = prog

                        if triggered:
                            menu_open = True
                            status_message = "Ayar Menusu Acildi: Renk veya Dondurme butonuna odaklanin."
                            status_type = "INFO"
                            status_timer = time.time()
                            item_dwell_timer.reset()
                    else:
                        item_dwell_timer.reset()
                        cursor_state = "DEFAULT"
                        current_mode = "IMLEC AKTIF"

            elif is_pinching and held_item is None:
                cursor_state = "GRAB"

        else:
            was_pinching_prev = False
            item_dwell_timer.reset()
            menu_dwell_timer.reset()
            prev_two_hand_dist = None

        # Reset temporary success messages after 3.5 seconds
        if status_type == "SUCCESS" and time.time() - status_timer > 3.5:
            status_message = "Mobilya yerinde. Tutmak icin uzerine gelip cimdik yapin."
            status_type = "INFO"

        # 1. Render 3D Furniture on the display frame
        active_item.is_grabbed = (held_item is not None)
        active_item.render(display_frame)

        # 2. Render Palette Menu if open
        if menu_open:
            active_menu_buttons = UIOverlay.draw_palette_menu(display_frame, active_item.pos)

        # 3. Render Top Glassmorphism HUD
        UIOverlay.draw_hud(display_frame, fps, current_mode)

        # 4. Render Bottom Prominent Status Banner
        UIOverlay.draw_status_banner(display_frame, status_message, status_type=status_type)

        # 5. Render PIP Camera in Corner (if enabled)
        if show_pip_camera:
            # Draw skeletal lines on raw_frame for PIP preview
            pip_view = raw_frame.copy()
            tracker.draw_landmarks(pip_view)
            UIOverlay.draw_pip_camera(display_frame, pip_view, pos=(w - 200, 60), size=(180, 115))

        # 6. Render Dynamic Morphing Air Mouse Cursor ON TOP of everything
        if cursor_pos is not None:
            holding_name = held_item.name if held_item is not None else None
            cursor.draw(display_frame, state=cursor_state, progress=dwell_progress, holding_item_name=holding_name)

        # Display window
        cv2.imshow("InteriorAR Studio - Air Mouse", display_frame)

        # Keyboard event handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # Q or ESC
            print("[INFO] Uygulamadan cikiliyor.")
            break
        elif key == 9:  # TAB: cycle next furniture
            active_idx = (active_idx + 1) % len(furniture_catalog)
            furniture_catalog[active_idx].pos = active_item.pos.copy()
            furniture_catalog[active_idx].scale = active_item.scale
            furniture_catalog[active_idx].rotation_y = active_item.rotation_y
            status_message = f"Secili Mobilya Degisti: {furniture_catalog[active_idx].name}"
            status_type = "INFO"
            status_timer = time.time()
            if held_item is not None:
                held_item = furniture_catalog[active_idx]
            print(f"[INFO] Secilen mobilya: {furniture_catalog[active_idx].name}")
        elif key == ord('b') or key == ord('B'):
            # Toggle between clean studio canvas and live camera feed
            show_studio_canvas = not show_studio_canvas
            mode_name = "Studio Tuvali" if show_studio_canvas else "Canli Kamera"
            status_message = f"Arka Plan Degistirildi: {mode_name}"
            status_type = "INFO"
            status_timer = time.time()
        elif key == ord('v') or key == ord('V'):
            # Toggle corner PIP camera preview
            show_pip_camera = not show_pip_camera
        elif key == ord('r') or key == ord('R'):
            active_item.update_transform(delta_rot=45)
        elif key == ord('+') or key == ord('='):
            active_item.update_transform(delta_scale=20)
        elif key == ord('-') or key == ord('_'):
            active_item.update_transform(delta_scale=-20)
        elif key == ord('c') or key == ord('C'):
            color_choices = [p["bgr"] for p in UIOverlay.PALETTE if "action" not in p]
            if active_item.custom_color in color_choices:
                curr_c_idx = color_choices.index(active_item.custom_color)
                active_item.custom_color = color_choices[(curr_c_idx + 1) % len(color_choices)]
            else:
                active_item.custom_color = color_choices[0]
        elif key == ord('m') or key == ord('M'):
            menu_open = not menu_open

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
