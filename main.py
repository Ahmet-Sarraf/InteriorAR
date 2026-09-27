"""
InteriorAR Studio - Main Application
Touchless Spatial AR Interior Design with Air Mouse, Slide-Up Catalog Drawer,
Multi-Item Staging, Trash Zone, and Robust Sensitivity Cooldown Controls.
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
from src.drawer import FurnitureDrawer
from src.trash import TrashCan


def main():
    print("=" * 70)
    print("  InteriorAR Studio: Kararli & Hassasiyeti Optimize Edilmis Sistem")
    print("=" * 70)
    print("Kontroller (Hava Faresi & Jestler):")
    print("  - Isaret Parmagi        : Mouse Imlecini yumusakca hareket ettirir")
    print("  - Duz El Yukari         : Mobilya Cekmecesini acar (D tusu da acar)")
    print("  - Cekmecede 1.8 sn Dur  : Mobilyayi sahneye alir (Kazara alma engellendi)")
    print("  - Sahneye 2. Cimdik     : Mobilyayi odaya BIRAKIR / SABITLER")
    print("  - 2 Saniye Koruma       : Birakilan mobilya 2 saniye boyunca kazara tutulamaz")
    print("  - Cop Kutusuna Birakma  : Mobilyayi cop kutusuna goturup birakinca siler")
    print("  - 1.8 sn Uzerinde Bekle : O mobilyanin Renk & Dondurme Menusunu acar")
    print("  - 0.8 sn Butonda Bekle  : Rengi secer / 45 derece dondurur")
    print("Klavye Kisayollari:")
    print("  - D                     : Mobilya Cekmecesini Ac / Kapat")
    print("  - B                     : Studio Tuvali / Canli Kamera Gecisi")
    print("  - V                     : Kose Kamera Onizlemesini Ac / Kapat")
    print("  - R                     : Secili mobilyayi 45 derece dondur")
    print("  - + / -                 : Secili mobilyayi buyut / kucult")
    print("  - C                     : Renkleri sirayla degistir")
    print("  - Q / ESC               : Cikis")
    print("=" * 70)

    # Initialize Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera acilamadi. Lutfen izinleri kontrol edin.")
        return

    # Request 1280x720 HD stream
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Assets and System Engines
    assets_dir = os.path.join(os.path.dirname(__file__), "assets")
    models_dir = os.path.join(assets_dir, "models")

    # Multi-Item Scene: starts with 1 default Modern Armchair
    scene_items = [
        FurnitureItem("Modern Berjer", os.path.join(models_dir, "chairModernCushion.obj"), initial_pos=(640, 420), initial_scale=260.0)
    ]
    active_menu_item = scene_items[0]

    # Hand Tracking, Air Mouse, Drawer, Trash, and Dwell-Time Engines
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6)
    cursor = AirCursor(smoothing_factor=0.35)
    drawer = FurnitureDrawer(assets_dir=assets_dir, screen_w=1280, screen_h=720)
    trash_can = TrashCan(center=(85, 270), radius=38)

    item_dwell_timer = DwellTimer(target_time=1.8, max_drift_px=45)
    card_dwell_timer = DwellTimer(target_time=2.0, max_drift_px=36)
    menu_dwell_timer = DwellTimer(target_time=0.8, max_drift_px=32)

    # State & Cooldown variables
    held_item = None
    offset_x = 0
    offset_y = 0
    grabbed_via_pinch = False

    # Pinch debounce & stability filter
    pinch_frame_count = 0
    was_pinching_prev = False

    # 2.0s Cooldown protection map: {item: drop_timestamp}
    dropped_cooldowns = {}
    grabbed_at_time = 0.0

    menu_open = False
    active_menu_buttons = []

    show_studio_canvas = True  # Clean studio background by default
    show_pip_camera = True     # Small corner preview

    status_message = "Hos Geldiniz! Duz elinizi yukari kaydirarak mobilya cekmecesini acin."
    status_type = "INFO"
    status_timer = time.time()

    prev_time = time.time()
    fps = 60.0

    # Multi-hand tracking persistence & two-hand scaling variables
    prev_two_hand_dist = None
    prev_primary_tip = None
    is_scaling_mode = False
    scaling_cooldown_until = 0.0
    scaling_line_pts = None

    # Pre-generate base studio canvas for maximum performance
    studio_base = UIOverlay.create_studio_canvas(1280, 720)

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("[WARN] Kameradan goruntu alinamadi.")
            break

        # Mirror horizontally for natural interaction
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

        current_mode = "IMLEC SERBEST"
        cursor_state = "DEFAULT"
        dwell_progress = 0.0
        cursor_pos = None

        if len(hands) > 0:
            if len(hands) == 1:
                primary_hand = hands[0]
                secondary_hand = None
                prev_primary_tip = (primary_hand[8][0], primary_hand[8][1])
            else:
                # 2 or more hands detected: maintain continuity of primary cursor hand
                if prev_primary_tip is not None:
                    d0 = (hands[0][8][0] - prev_primary_tip[0])**2 + (hands[0][8][1] - prev_primary_tip[1])**2
                    d1 = (hands[1][8][0] - prev_primary_tip[0])**2 + (hands[1][8][1] - prev_primary_tip[1])**2
                    if d0 <= d1:
                        primary_hand = hands[0]
                        secondary_hand = hands[1]
                    else:
                        primary_hand = hands[1]
                        secondary_hand = hands[0]
                else:
                    primary_hand = hands[0]
                    secondary_hand = hands[1]
                prev_primary_tip = (primary_hand[8][0], primary_hand[8][1])

            fingers = tracker.get_fingers_up(primary_hand)

            # Use Index fingertip (landmark 8) of primary hand as pointer
            raw_finger_tip = (primary_hand[8][0], primary_hand[8][1])
            cursor_pos = cursor.update(raw_finger_tip)

            # Adaptive pinch check on primary hand (comfort threshold: 42px)
            is_pinching, px, py, pinch_dist = tracker.get_pinch(primary_hand, threshold_px=42)
            pinch_clicked = is_pinching and not was_pinching_prev
            pinch_released = not is_pinching and was_pinching_prev
            was_pinching_prev = is_pinching

            # Two-hand scaling gesture (when holding an item)
            target_scale_item = held_item if held_item is not None else None
            scaling_line_pts = None

            if len(hands) >= 2 and target_scale_item is not None and secondary_hand is not None:
                hand1_pinch, h1_x, h1_y, _ = tracker.get_pinch(primary_hand, threshold_px=45)
                hand2_pinch, h2_x, h2_y, _ = tracker.get_pinch(secondary_hand, threshold_px=45)

                if hand1_pinch and hand2_pinch:
                    is_scaling_mode = True
                    current_mode = "IKI EL ILE OLCUKLENDIRME"
                    cursor_state = "HOLDING"
                    scaling_line_pts = ((h1_x, h1_y), (h2_x, h2_y))

                    curr_two_hand_dist = float(np.hypot(h1_x - h2_x, h1_y - h2_y))
                    if prev_two_hand_dist is not None:
                        delta_dist = curr_two_hand_dist - prev_two_hand_dist
                        # Clamp delta to prevent sudden spikes
                        delta_dist = max(-25.0, min(25.0, delta_dist))
                        delta_scale = delta_dist * 0.65
                        target_scale_item.update_transform(delta_scale=delta_scale)
                    prev_two_hand_dist = curr_two_hand_dist
                else:
                    if is_scaling_mode:
                        # Exiting scaling mode: set grace cooldown and re-sync cursor offset
                        is_scaling_mode = False
                        prev_two_hand_dist = None
                        scaling_cooldown_until = time.time() + 0.6
                        if cursor_pos is not None:
                            offset_x = target_scale_item.pos[0] - cursor_pos[0]
                            offset_y = target_scale_item.pos[1] - cursor_pos[1]
                        status_message = f"OLCEK AYARLANDI: {target_scale_item.name}"
                        status_type = "SUCCESS"
                        status_timer = time.time()
                    prev_two_hand_dist = None
            else:
                if is_scaling_mode:
                    is_scaling_mode = False
                    prev_two_hand_dist = None
                    scaling_cooldown_until = time.time() + 0.6
                    if target_scale_item is not None and cursor_pos is not None:
                        offset_x = target_scale_item.pos[0] - cursor_pos[0]
                        offset_y = target_scale_item.pos[1] - cursor_pos[1]
                prev_two_hand_dist = None

            is_scaling_active_or_cooldown = is_scaling_mode or (time.time() < scaling_cooldown_until)

            # Drag-and-Drop Release: if user held pinch continuously while dragging (>= 0.35s) and opens fingers
            # (Suppressed during or immediately after two-hand scaling)
            if pinch_released and held_item is not None and not is_scaling_active_or_cooldown:
                if grabbed_via_pinch and (time.time() - grabbed_at_time >= 0.35):
                    if trash_can.contains_point(cursor_pos):
                        deleted_name = held_item.name
                        if held_item in scene_items:
                            scene_items.remove(held_item)
                        status_message = f"SILINDI: {deleted_name} cop kutusuna atildi."
                        status_type = "SUCCESS"
                        status_timer = time.time()
                    else:
                        dropped_cooldowns[held_item] = time.time()
                        status_message = f"YERLESTIRILDI: {held_item.name} odaya sabitlendi."
                        status_type = "SUCCESS"
                        status_timer = time.time()
                    held_item = None
                    grabbed_via_pinch = False
                else:
                    # Released fingers quickly -> user prefers sticky mode with relaxed hand
                    grabbed_via_pinch = False

            # 1. Check Drawer Open/Close Gesture (Flat Hand swipe up/down)
            # Only trigger when strictly 1 hand is present (prevents false gestures during two-hand scaling)
            if len(hands) == 1:
                drawer.update_gesture(primary_hand, fingers)

            # 2. Update Drawer Horizontal Scroll (if cursor near edges)
            drawer.update_scroll(cursor_pos)

            # 3. DRAWER CARD DWELL-TIME SELECTION (2.0s Hover required to spawn - NO ACCIDENTAL GRABS)
            if drawer.is_open and held_item is None:
                hovered_card = drawer.get_hovered_card(cursor_pos)
                if hovered_card:
                    cursor_state = "DWELL"
                    c_prog, c_trig = card_dwell_timer.update(cursor_pos, hovered_card["name"])
                    dwell_progress = c_prog
                    current_mode = f"MOBILYA SECILIYOR (%{int(c_prog * 100)})"

                    # Spawn item when 2.0s dwell hover completes
                    if c_trig:
                        new_item = FurnitureItem(
                            hovered_card["name"],
                            hovered_card["obj_path"],
                            initial_pos=cursor_pos,
                            initial_scale=hovered_card["scale"]
                        )
                        scene_items.append(new_item)
                        held_item = new_item
                        grabbed_at_time = time.time()
                        grabbed_via_pinch = False
                        offset_x = 0
                        offset_y = 0
                        card_dwell_timer.reset()
                        drawer.close()
                        menu_open = False
                        active_menu_item = new_item
                        status_message = f"ALINDI: {new_item.name} - Birakmak icin cimdik yapin (veya SPACE)."
                        status_type = "HOLDING"
                        status_timer = time.time()
                else:
                    card_dwell_timer.reset()

            # 4. INTERACTION & PINCH LOGIC
            if pinch_clicked and not is_scaling_active_or_cooldown:

                # A) Click on Drawer Tab
                if drawer.check_tab_click(cursor_pos):
                    drawer.toggle()
                    status_message = "Cekmece Acildi" if drawer.is_open else "Cekmece Kapatildi"
                    status_type = "INFO"
                    status_timer = time.time()

                # B) Click on Category Chip inside Drawer
                elif drawer.is_open:
                    clicked_cat = drawer.check_category_click(cursor_pos)
                    if clicked_cat:
                        drawer.set_category(clicked_cat)
                        status_message = f"Kategori Degisti: {clicked_cat} ({len(drawer.filtered_items)} Aset)"
                        status_type = "INFO"
                        status_timer = time.time()

                # C) User is HOLDING an item and pinches again -> DROP or TRASH
                elif held_item is not None:
                    # Check if dropped onto Trash Can
                    if trash_can.contains_point(cursor_pos):
                        deleted_name = held_item.name
                        if held_item in scene_items:
                            scene_items.remove(held_item)
                        status_message = f"SILINDI: {deleted_name} cop kutusuna atildi."
                        status_type = "SUCCESS"
                        status_timer = time.time()
                    else:
                        # Dropped onto room canvas -> PLACE ITEM
                        dropped_cooldowns[held_item] = time.time()
                        status_message = f"YERLESTIRILDI: {held_item.name} odaya sabitlendi."
                        status_type = "SUCCESS"
                        status_timer = time.time()
                    held_item = None
                    grabbed_via_pinch = False

                # D) Interaction in the Room Scene (when not holding an item and drawer closed)
                elif held_item is None and not drawer.is_open:
                    clicked_item = None
                    for it in reversed(scene_items):
                        if it.contains_point(cursor_pos):
                            clicked_item = it
                            break

                    if clicked_item:
                        # Check 2.0s Cooldown Protection after drop
                        if clicked_item in dropped_cooldowns:
                            elapsed_drop = time.time() - dropped_cooldowns[clicked_item]
                            if elapsed_drop < 2.0:
                                rem = round(2.0 - elapsed_drop, 1)
                                status_message = f"KORUMA: {clicked_item.name} henuz birakildi ({rem}s bekleyin)"
                                status_type = "WARNING"
                                status_timer = time.time()
                                clicked_item = None

                        if clicked_item:
                            held_item = clicked_item
                            grabbed_at_time = time.time()
                            grabbed_via_pinch = True
                            offset_x = clicked_item.pos[0] - cursor_pos[0]
                            offset_y = clicked_item.pos[1] - cursor_pos[1]
                            status_message = f"TUTULUYOR: {clicked_item.name} - Birakmak icin cimdik yapin (veya elinizi acin / SPACE)."
                            status_type = "HOLDING"
                            status_timer = time.time()
                            menu_open = False
                            active_menu_item = clicked_item
                            item_dwell_timer.reset()

            # 5. UPDATE HELD ITEM POSITION (Smoothly follows cursor, relaxed hand)
            # Freeze translation during two-hand scaling so furniture resizes in place without jumping!
            if held_item is not None:
                if not is_scaling_mode:
                    held_item.pos[0] = cursor_pos[0] + offset_x
                    held_item.pos[1] = cursor_pos[1] + offset_y
                    current_mode = f"TASIYOR: {held_item.name}"
                else:
                    current_mode = f"IKI EL ILE OLCUKLENDIRME ({held_item.name})"
                cursor_state = "HOLDING"
                item_dwell_timer.reset()

            # 6. HOVER & DWELL-TIME MENU INTERACTION (when not holding an item and drawer closed)
            elif not is_pinching and not drawer.is_open:
                if menu_open and active_menu_item:
                    current_mode = f"AYAR MENUSU ({active_menu_item.name})"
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
                                active_menu_item.update_transform(delta_rot=45)
                                status_message = f"{active_menu_item.name} 45 derece donduruldu."
                            elif action == "close":
                                menu_open = False
                                status_message = "Ayar menusu kapatildi."
                            else:
                                active_menu_item.custom_color = hovered_btn["bgr"]
                                status_message = f"Renk guncellendi: {hovered_btn['name']}"
                            status_type = "INFO"
                            status_timer = time.time()
                            menu_dwell_timer.reset()
                    else:
                        menu_dwell_timer.reset()
                        cursor_state = "HOVER"

                else:
                    # Check if hovering over any placed furniture item to trigger menu
                    hovered_scene_item = None
                    for it in reversed(scene_items):
                        if it.contains_point(cursor_pos):
                            hovered_scene_item = it
                            break

                    if hovered_scene_item:
                        cursor_state = "DWELL"
                        current_mode = f"ESYA UZERINDE BEKLEME ({hovered_scene_item.name})"
                        prog, triggered = item_dwell_timer.update(cursor_pos, hovered_scene_item.name)
                        dwell_progress = prog

                        if triggered:
                            menu_open = True
                            active_menu_item = hovered_scene_item
                            status_message = f"Ayar Menusu: {hovered_scene_item.name} rengini veya dondurmesini secin."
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
            prev_primary_tip = None
            is_scaling_mode = False
            prev_two_hand_dist = None
            scaling_line_pts = None
            was_pinching_prev = False
            pinch_frame_count = 0
            item_dwell_timer.reset()
            card_dwell_timer.reset()
            menu_dwell_timer.reset()

        # Reset temporary success/warning messages after 3.5 seconds
        if status_type in ["SUCCESS", "WARNING"] and time.time() - status_timer > 3.5:
            status_message = "Mobilya yerinde. Cekmeceden yeni mobilya ekleyebilir veya olandan tutabilirsiniz."
            status_type = "INFO"

        # -------------------------------------------------------------
        # RENDERING PIPELINE (Bottom to Top)
        # -------------------------------------------------------------

        # 1. Render all placed 3D Furniture Items in the scene (sorted by depth)
        sorted_scene = sorted(scene_items, key=lambda it: it.pos[1])
        for it in sorted_scene:
            it.is_grabbed = (held_item == it)
            it.render(display_frame)

        # 2. Render Customization Menu if open (above active_menu_item)
        if menu_open and active_menu_item and active_menu_item in scene_items:
            active_menu_buttons = UIOverlay.draw_palette_menu(display_frame, active_menu_item.pos)

        # 3. Render Trash Can (Delete Zone at bottom-left)
        is_trash_hovered = trash_can.contains_point(cursor_pos) if (held_item is not None) else False
        trash_can.draw(display_frame, is_holding=(held_item is not None), is_hovered=is_trash_hovered)

        # 4. Render Slide-up Furniture Drawer
        drawer.draw(display_frame, cursor_pos=cursor_pos)

        # 4.5. Render AR Two-Hand Scaling Guideline (if active)
        if scaling_line_pts is not None and held_item is not None:
            pt1, pt2 = scaling_line_pts
            UIOverlay.draw_two_hand_scaler(display_frame, pt1, pt2, held_item.scale)

        # 5. Render Top Glassmorphism HUD
        UIOverlay.draw_hud(display_frame, fps, current_mode)

        # 6. Render Top-Docked Status Banner (Under HUD, always clearly visible)
        UIOverlay.draw_status_banner(display_frame, status_message, status_type=status_type)

        # 7. Render PIP Camera Monitor in Corner (if enabled)
        if show_pip_camera:
            pip_view = raw_frame.copy()
            tracker.draw_landmarks(pip_view)
            UIOverlay.draw_pip_camera(display_frame, pip_view, pos=(w - 200, 60), size=(180, 115))

        # 8. Render Dynamic Morphing Air Mouse Cursor ON TOP of everything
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
        elif key == ord('d') or key == ord('D'):
            drawer.toggle()
        elif key == ord('b') or key == ord('B'):
            show_studio_canvas = not show_studio_canvas
            mode_name = "Studio Tuvali" if show_studio_canvas else "Canli Kamera"
            status_message = f"Arka Plan Degistirildi: {mode_name}"
            status_type = "INFO"
            status_timer = time.time()
        elif key == ord('v') or key == ord('V'):
            show_pip_camera = not show_pip_camera
        elif key == ord('r') or key == ord('R'):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                target_it.update_transform(delta_rot=45)
        elif key == ord('+') or key == ord('='):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                target_it.update_transform(delta_scale=20)
        elif key == ord('-') or key == ord('_'):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                target_it.update_transform(delta_scale=-20)
        elif key == ord('c') or key == ord('C'):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                color_choices = [p["bgr"] for p in UIOverlay.PALETTE if "action" not in p]
                if target_it.custom_color in color_choices:
                    curr_c_idx = color_choices.index(target_it.custom_color)
                    target_it.custom_color = color_choices[(curr_c_idx + 1) % len(color_choices)]
                else:
                    target_it.custom_color = color_choices[0]
        elif key == 32:  # SPACE key to DROP / PLACE item
            if held_item is not None:
                if trash_can.contains_point(cursor_pos):
                    deleted_name = held_item.name
                    if held_item in scene_items:
                        scene_items.remove(held_item)
                    status_message = f"SILINDI: {deleted_name} cop kutusuna atildi."
                    status_type = "SUCCESS"
                    status_timer = time.time()
                else:
                    dropped_cooldowns[held_item] = time.time()
                    status_message = f"YERLESTIRILDI: {held_item.name} odaya sabitlendi."
                    status_type = "SUCCESS"
                    status_timer = time.time()
                held_item = None
                grabbed_via_pinch = False
        elif key == 8 or key == 127:  # Backspace or Delete
            if held_item and held_item in scene_items:
                scene_items.remove(held_item)
                held_item = None
                grabbed_via_pinch = False
                status_message = "Mobilya silindi."
                status_type = "SUCCESS"
                status_timer = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
