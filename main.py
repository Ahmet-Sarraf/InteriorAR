"""
InteriorAR Studio - Main Application
Touchless Spatial AR Interior Design with Air Mouse, Slide-Up Catalog Drawer,
Two-Hand 360° Steering Rotation & Scaling, Top-Down 2D Floor Plan Mode,
Ready-Made Room Templates (Salon, Ofis, Yatak Odasi), Undo History, Save/Load & Snapshot Export.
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
from src.templates import RoomTemplates, SceneHistory
from src.room import VirtualRoom


def compute_smart_alignment(raw_x, raw_y, held_item, scene_items, w, h, top_down_mode=False):
    """
    Computes magnetic snapping and alignment laser guides against other scene items
    and the room center axes.
    """
    snap_thresh = 10.0
    snapped_x = float(raw_x)
    snapped_y = float(raw_y)
    guides = []

    # 1. Check alignment with other placed furniture items
    best_dx = snap_thresh + 1.0
    best_dy = snap_thresh + 1.0
    snap_target_x = None
    snap_target_y = None

    for other in scene_items:
        if other is held_item:
            continue
        ox, oy = float(other.pos[0]), float(other.pos[1])
        dx = abs(raw_x - ox)
        dy = abs(raw_y - oy)

        if dx <= snap_thresh and dx < best_dx:
            best_dx = dx
            snapped_x = ox
            snap_target_x = (ox, oy, False)

        if dy <= snap_thresh and dy < best_dy:
            best_dy = dy
            snapped_y = oy
            snap_target_y = (ox, oy, False)

    # 2. Check alignment with room center crosshair if not already snapped to an item
    center_x = float(w // 2)
    center_y = float((152 + (h - 55)) // 2) if top_down_mode else float(int(h * 0.68))

    if snap_target_x is None and abs(raw_x - center_x) <= snap_thresh:
        snapped_x = center_x
        snap_target_x = (center_x, center_y, True)

    if snap_target_y is None and abs(raw_y - center_y) <= snap_thresh:
        snapped_y = center_y
        snap_target_y = (center_x, center_y, True)

    if snap_target_x is not None:
        tx, ty, is_c = snap_target_x
        guides.append({
            "type": "vertical",
            "coord": tx,
            "from": (tx, ty),
            "to": (snapped_x, snapped_y),
            "is_center": is_c,
            "label": "MERKEZ X" if is_c else "HIZALI X"
        })

    if snap_target_y is not None:
        tx, ty, is_c = snap_target_y
        guides.append({
            "type": "horizontal",
            "coord": ty,
            "from": (tx, ty),
            "to": (snapped_x, snapped_y),
            "is_center": is_c,
            "label": "MERKEZ Y" if is_c else "HIZALI Y"
        })

    return snapped_x, snapped_y, guides


def sort_scene_for_depth(scene_items):
    """
    Sorts scene items from back-to-front so floor rugs always render underneath
    furniture and front items render over back items.
    """
    return sorted(scene_items, key=lambda it: (0 if it.is_floor_item else 1, float(it.pos[1])))


def main():
    print("=" * 76)
    print("  InteriorAR Studio: 3B Studio, 2B Kat Plani & Hazir Oda Sablonlari Sistemi")
    print("=" * 76)
    print("Kontroller (Hava Faresi & Jestler):")
    print("  - Isaret Parmagi        : Mouse Imlecini yumusakca hareket ettirir")
    print("  - Ust Arac Cubugu       : Zemin (O), Duvar (U), Boyut (B), 3B/2B Plan, Sablonlar, Kaydet/Yukle")
    print("  - Duz El Yukari         : Mobilya Cekmecesini acar (D tusu da acar)")
    print("  - Cekmecede 2.0 sn Dur  : Mobilyayi sahneye alir (Kazara alma engellendi)")
    print("  - Iki El Cimdik + Cevir : Mobilyayi hem OLCEKLENDIRIR hem 360 DONDURUR!")
    print("  - Sahneye 2. Cimdik     : Mobilyayi odaya BIRAKIR / SABITLER")
    print("  - Cop Kutusuna Birakma  : Mobilyayi cop kutusuna goturup birakinca siler")
    print("  - 1.8 sn Uzerinde Bekle : Renk, Dondurme ve Kopyalama Menusunu acar")
    print("Klavye Kisayollari:")
    print("  - O                     : Sanal Zemin Malzemesi (Acik Mese, Koyu Ceviz, Mermer, Beton, Izgara)")
    print("  - U                     : Sanal Duvar Rengi (Fildisi, Adacayi Yesili, Iskandinav Gri, Gece Mavisi)")
    print("  - B                     : Sanal Oda Boyutu (Standart Salon, Genis Mekan, Kompakt Oda)")
    print("  - P                     : 3B Studio <-> 2B Kusbakisi Kat Plani Gecisi")
    print("  - 1 / 2 / 3             : Hazir Sablon Yukle (1: Salon, 2: Ofis, 3: Yatak Odasi)")
    print("  - 0                     : Bos Oda (Sahneyi Temizle)")
    print("  - Z                     : Geri Al (Undo)")
    print("  - S / L                 : Tasarimi Kaydet (S) / Kayitli Odayi Yukle (L)")
    print("  - F                     : Temiz Render Fotograf Ciktisi Al (snapshots/)")
    print("  - K                     : Secili/Tutulan Mobilyayi Kopyala (Cogalt)")
    print("  - D                     : Mobilya Cekmecesini Ac / Kapat")
    print("  - V                     : Kose Kamera Onizlemesini Ac / Kapat")
    print("  - R / + / - / C         : 45 Dondur / Buyut / Kucult / Renk Degistir")
    print("  - Q / ESC               : Cikis")
    print("=" * 76)

    # Initialize Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera acilamadi. Lutfen izinleri kontrol edin.")
        return

    # Request 1280x720 HD stream
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Assets and System Engines
    base_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.join(base_dir, "assets")
    models_dir = os.path.join(assets_dir, "models")

    history = SceneHistory(base_dir=base_dir, max_steps=25)

    # Start with a default Modern Armchair (or press 1/2/3 for full room templates)
    scene_items = [
        FurnitureItem("Modern Berjer", os.path.join(models_dir, "chairModernCushion.obj"), initial_pos=(640, 440), initial_scale=135.0)
    ]
    active_menu_item = scene_items[0]
    active_preset = None

    # Hand Tracking, Air Mouse, Drawer, Trash, and Dwell-Time Engines
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6)
    cursor = AirCursor(smoothing_factor=0.35)
    drawer = FurnitureDrawer(assets_dir=assets_dir, screen_w=1280, screen_h=720)
    trash_can = TrashCan(center=(85, 270), radius=38)

    item_dwell_timer = DwellTimer(target_time=1.8, max_drift_px=45)
    card_dwell_timer = DwellTimer(target_time=2.0, max_drift_px=36)
    menu_dwell_timer = DwellTimer(target_time=0.8, max_drift_px=32)
    toolbar_dwell_timer = DwellTimer(target_time=0.85, max_drift_px=30)

    # State & Cooldown variables
    held_item = None
    offset_x = 0.0
    offset_y = 0.0
    grabbed_via_pinch = False

    # Pinch debounce & stability filter
    was_pinching_prev = False

    # 2.0s Cooldown protection map: {item: drop_timestamp}
    dropped_cooldowns = {}
    grabbed_at_time = 0.0

    menu_open = False
    active_menu_buttons = []
    active_guides = []
    toolbar_buttons = []
    hovered_toolbar_btn = None

    room = VirtualRoom()
    top_down_mode = False      # False = 3D Isometric Studio, True = 2D Top-Down Floor Plan
    show_pip_camera = True     # Small corner preview

    status_message = "Hos Geldiniz! ZEMIN (O), DUVAR (U) ve BOYUT (B) ile sanal mekaninizi ozellestirebilirsiniz."
    status_type = "INFO"
    status_timer = time.time()

    prev_time = time.time()
    fps = 60.0

    # Multi-hand tracking persistence & two-hand scaling + 360 steering rotation variables
    prev_two_hand_dist = None
    prev_two_hand_angle = None
    prev_primary_tip = None
    is_scaling_mode = False
    scaling_cooldown_until = 0.0
    scaling_line_pts = None

    def trigger_toolbar_action(action_id, current_bg_canvas):
        nonlocal scene_items, held_item, active_menu_item, menu_open, top_down_mode
        nonlocal active_preset, status_message, status_type, status_timer, grabbed_via_pinch

        if action_id == "view_toggle":
            top_down_mode = not top_down_mode
            mode_lbl = "2B Kusbakisi Kat Plani" if top_down_mode else "3B Izometrik Studio"
            status_message = f"GORUNUM DEGISTI: {mode_lbl}"
            status_type = "INFO"
            status_timer = time.time()

        elif action_id == "room_floor":
            history.push_undo(scene_items, room=room)
            fl = room.cycle_floor()
            status_message = f"ZEMIN DEGISTI: {fl['name']}"
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id == "room_wall":
            history.push_undo(scene_items, room=room)
            wl = room.cycle_wall()
            status_message = f"DUVAR DEGISTI: {wl['name']}"
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id == "room_size":
            history.push_undo(scene_items, room=room)
            sz = room.cycle_size()
            status_message = f"ODA BOYUTU: {sz['name']}"
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id in ("preset_salon", "preset_ofis", "preset_yatak"):
            preset_key = action_id.replace("preset_", "")
            history.push_undo(scene_items, room=room)
            new_items, title = RoomTemplates.load_preset(preset_key, models_dir, top_down_mode=top_down_mode)
            if new_items:
                scene_items = new_items
                held_item = None
                grabbed_via_pinch = False
                menu_open = False
                active_menu_item = scene_items[-1]
                active_preset = preset_key
                status_message = f"SABLON YUKLENDI: {title} ({len(scene_items)} esya hazir!)"
                status_type = "SUCCESS"
                status_timer = time.time()

        elif action_id == "clear_room":
            if scene_items:
                history.push_undo(scene_items, room=room)
                scene_items = []
                held_item = None
                grabbed_via_pinch = False
                menu_open = False
                active_menu_item = None
                active_preset = None
                status_message = "BOS ODA: Sahnedeki tum esyalar temizlendi (Z ile geri alabilirsiniz)."
                status_type = "INFO"
                status_timer = time.time()

        elif action_id == "undo":
            restored = history.pop_undo(models_dir, top_down_mode=top_down_mode, room=room)
            if restored is not None:
                scene_items = restored
                held_item = None
                grabbed_via_pinch = False
                menu_open = False
                active_menu_item = scene_items[-1] if scene_items else None
                status_message = f"GERI ALINDI: Onceki sahne durumuna donuldu ({len(scene_items)} esya)."
                status_type = "SUCCESS"
                status_timer = time.time()
            else:
                status_message = "GERI AL: Geri alinacak islem bulunamadi."
                status_type = "WARNING"
                status_timer = time.time()

        elif action_id == "save":
            save_path = history.save_to_disk(scene_items, room=room)
            rel_path = os.path.relpath(save_path, base_dir)
            status_message = f"KAYDEDILDI: Oda tasarimi '{rel_path}' dosyasina kaydedildi ({len(scene_items)} esya)."
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id == "load":
            loaded = history.load_from_disk(models_dir, top_down_mode=top_down_mode, room=room)
            if loaded is not None:
                history.push_undo(scene_items, room=room)
                scene_items = loaded
                held_item = None
                grabbed_via_pinch = False
                menu_open = False
                active_menu_item = scene_items[-1] if scene_items else None
                active_preset = None
                status_message = f"YUKLENDI: Kayitli oda tasarimi sahneye yuklendi ({len(scene_items)} esya)."
                status_type = "SUCCESS"
                status_timer = time.time()
            else:
                status_message = "UYARI: Henuz kaydedilmis bir oda bulunamadi (Once S ile kaydedin)."
                status_type = "WARNING"
                status_timer = time.time()

        elif action_id == "snapshot":
            snap_name = history.export_snapshot(current_bg_canvas, scene_items, top_down_mode=top_down_mode)
            status_message = f"FOTOGRAF CEKILDI: 'snapshots/{snap_name}' kaydedildi!"
            status_type = "SUCCESS"
            status_timer = time.time()

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("[WARN] Kameradan goruntu alinamadi.")
            break

        # Mirror horizontally for natural interaction
        raw_frame = cv2.flip(raw_frame, 1)
        if raw_frame.shape[1] != 1280 or raw_frame.shape[0] != 720:
            raw_frame = cv2.resize(raw_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        h, w = raw_frame.shape[:2]

        # Calculate FPS
        curr_time = time.time()
        dt = curr_time - prev_time
        prev_time = curr_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # Decide background: Virtual Room 3D Isometric Studio or 2D CAD Blueprint
        base_bg = room.get_blueprint_canvas(w, h) if top_down_mode else room.get_studio_canvas(w, h)
        display_frame = base_bg.copy()

        # Process hands in background
        tracker.process(raw_frame)
        hands = tracker.get_hand_landmarks((h, w))

        current_mode = "2B KAT PLANI" if top_down_mode else "3B STUDIO"
        cursor_state = "DEFAULT"
        dwell_progress = 0.0
        cursor_pos = None
        active_guides = []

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

            # Two-hand simultaneous scaling & 360° steering rotation gesture (when holding an item)
            target_scale_item = held_item if held_item is not None else None
            scaling_line_pts = None

            if len(hands) >= 2 and target_scale_item is not None and secondary_hand is not None:
                hand1_pinch, h1_x, h1_y, _ = tracker.get_pinch(primary_hand, threshold_px=45)
                hand2_pinch, h2_x, h2_y, _ = tracker.get_pinch(secondary_hand, threshold_px=45)

                if hand1_pinch and hand2_pinch:
                    is_scaling_mode = True
                    current_mode = "IKI EL: OLCEK & 360 DONDURME"
                    cursor_state = "HOLDING"
                    scaling_line_pts = ((h1_x, h1_y), (h2_x, h2_y))

                    curr_two_hand_dist = float(np.hypot(h1_x - h2_x, h1_y - h2_y))
                    curr_two_hand_angle = float(np.degrees(np.arctan2(h2_y - h1_y, h2_x - h1_x)))

                    delta_scale = 0.0
                    delta_rot = 0.0

                    if prev_two_hand_dist is not None:
                        delta_dist = curr_two_hand_dist - prev_two_hand_dist
                        delta_dist = max(-25.0, min(25.0, delta_dist))
                        if abs(delta_dist) > 0.8:
                            delta_scale = delta_dist * 0.65

                    if prev_two_hand_angle is not None:
                        # Shortest signed angle difference in [-180, 180]
                        raw_da = (curr_two_hand_angle - prev_two_hand_angle + 180.0) % 360.0 - 180.0
                        raw_da = max(-15.0, min(15.0, raw_da))
                        if abs(raw_da) > 0.35:
                            delta_rot = raw_da * 1.35

                    if delta_scale != 0.0 or delta_rot != 0.0:
                        target_scale_item.update_transform(delta_scale=delta_scale, delta_rot=delta_rot)

                    prev_two_hand_dist = curr_two_hand_dist
                    prev_two_hand_angle = curr_two_hand_angle
                else:
                    if is_scaling_mode:
                        # Exiting scaling/steering mode: set grace cooldown and re-sync cursor offset
                        is_scaling_mode = False
                        prev_two_hand_dist = None
                        prev_two_hand_angle = None
                        scaling_cooldown_until = time.time() + 0.6
                        if cursor_pos is not None:
                            offset_x = target_scale_item.pos[0] - cursor_pos[0]
                            offset_y = target_scale_item.pos[1] - cursor_pos[1]
                        deg_now = int(target_scale_item.rotation_y) % 360
                        status_message = f"OLCEK & ACI AYARLANDI: {target_scale_item.name} ({deg_now} derece)"
                        status_type = "SUCCESS"
                        status_timer = time.time()
                    prev_two_hand_dist = None
                    prev_two_hand_angle = None
            else:
                if is_scaling_mode:
                    is_scaling_mode = False
                    prev_two_hand_dist = None
                    prev_two_hand_angle = None
                    scaling_cooldown_until = time.time() + 0.6
                    if target_scale_item is not None and cursor_pos is not None:
                        offset_x = target_scale_item.pos[0] - cursor_pos[0]
                        offset_y = target_scale_item.pos[1] - cursor_pos[1]
                prev_two_hand_dist = None
                prev_two_hand_angle = None

            is_scaling_active_or_cooldown = is_scaling_mode or (time.time() < scaling_cooldown_until)

            # Check if cursor is hovering over any button in the Top Toolbar
            hovered_toolbar_btn = None
            if not drawer.is_open and cursor_pos is not None:
                for tb in toolbar_buttons:
                    bx1, by1, bx2, by2 = tb["bbox"]
                    if bx1 <= cursor_pos[0] <= bx2 and by1 <= cursor_pos[1] <= by2:
                        hovered_toolbar_btn = tb
                        break

            if hovered_toolbar_btn is not None and held_item is None and not is_pinching:
                cursor_state = "DWELL"
                t_prog, t_trig = toolbar_dwell_timer.update(cursor_pos, hovered_toolbar_btn["id"])
                dwell_progress = t_prog
                if t_trig:
                    trigger_toolbar_action(hovered_toolbar_btn["id"], base_bg)
                    toolbar_dwell_timer.reset()
            else:
                toolbar_dwell_timer.reset()

            # Drag-and-Drop Release: if user held pinch continuously while dragging (>= 0.35s) and opens fingers
            # (Suppressed during or immediately after two-hand scaling)
            if pinch_released and held_item is not None and not is_scaling_active_or_cooldown:
                if grabbed_via_pinch and (time.time() - grabbed_at_time >= 0.35):
                    if trash_can.contains_point(cursor_pos):
                        deleted_name = held_item.name
                        if held_item in scene_items:
                            scene_items.remove(held_item)
                        if active_menu_item == held_item:
                            active_menu_item = None
                            menu_open = False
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
            # Only trigger when strictly 1 hand is present and user is NOT holding an item
            if len(hands) == 1 and held_item is None:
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
                        history.push_undo(scene_items)
                        new_item = FurnitureItem(
                            hovered_card["name"],
                            hovered_card["obj_path"],
                            initial_pos=cursor_pos,
                            initial_scale=hovered_card["scale"]
                        )
                        new_item.rotation_x = 89.0 if top_down_mode else 16.0
                        scene_items.append(new_item)
                        held_item = new_item
                        grabbed_at_time = time.time()
                        grabbed_via_pinch = False
                        offset_x = 0.0
                        offset_y = 0.0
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

                # A0) Click on any Top Toolbar Button
                if hovered_toolbar_btn is not None and held_item is None:
                    trigger_toolbar_action(hovered_toolbar_btn["id"], base_bg)
                    toolbar_dwell_timer.reset()

                # A) Click on Drawer Tab
                elif drawer.check_tab_click(cursor_pos):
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
                        if active_menu_item == held_item:
                            active_menu_item = None
                            menu_open = False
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
                    # Pick in reverse depth order so furniture on top of a rug is picked before the rug!
                    for it in reversed(sort_scene_for_depth(scene_items)):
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
                            history.push_undo(scene_items)
                            held_item = clicked_item
                            grabbed_at_time = time.time()
                            grabbed_via_pinch = True
                            offset_x = clicked_item.pos[0] - cursor_pos[0]
                            offset_y = clicked_item.pos[1] - cursor_pos[1]
                            status_message = f"TUTULUYOR: {clicked_item.name} - Iki el cimdikle 360 dondurup olceklendirebilirsiniz."
                            status_type = "HOLDING"
                            status_timer = time.time()
                            menu_open = False
                            active_menu_item = clicked_item
                            item_dwell_timer.reset()

            # 5. UPDATE HELD ITEM POSITION + SMART MAGNETIC ALIGNMENT GUIDES
            # Freeze translation during two-hand scaling/steering so furniture resizes & rotates in place!
            if held_item is not None:
                if not is_scaling_mode:
                    raw_x = cursor_pos[0] + offset_x
                    raw_y = cursor_pos[1] + offset_y
                    snapped_x, snapped_y, active_guides = compute_smart_alignment(
                        raw_x, raw_y, held_item, scene_items, w, h, top_down_mode=top_down_mode
                    )
                    held_item.pos[0] = snapped_x
                    held_item.pos[1] = snapped_y
                    current_mode = f"TASIYOR: {held_item.name}"
                else:
                    current_mode = f"IKI EL OLCEK & 360 DONDURME ({held_item.name})"
                cursor_state = "HOLDING"
                item_dwell_timer.reset()

            # 6. HOVER & DWELL-TIME MENU INTERACTION (when not holding an item, drawer closed, not on toolbar)
            elif not is_pinching and not drawer.is_open and hovered_toolbar_btn is None:
                if menu_open and active_menu_item and active_menu_item in scene_items:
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
                                history.push_undo(scene_items)
                                active_menu_item.update_transform(delta_rot=45)
                                status_message = f"{active_menu_item.name} 45 derece donduruldu."
                                status_type = "INFO"
                            elif action == "duplicate":
                                history.push_undo(scene_items)
                                cloned = active_menu_item.clone(offset=(30, 20))
                                cloned.pos[0] = float(cursor_pos[0])
                                cloned.pos[1] = float(cursor_pos[1])
                                scene_items.append(cloned)
                                held_item = cloned
                                active_menu_item = cloned
                                grabbed_at_time = time.time()
                                grabbed_via_pinch = False
                                offset_x = 0.0
                                offset_y = 0.0
                                menu_open = False
                                status_message = f"KOPYALANDI: {cloned.name} cogaltildi - Istediginiz yere birakin."
                                status_type = "HOLDING"
                            elif action == "close":
                                menu_open = False
                                status_message = "Ayar menusu kapatildi."
                                status_type = "INFO"
                            else:
                                history.push_undo(scene_items)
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
                    for it in reversed(sort_scene_for_depth(scene_items)):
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
                            status_message = f"Ayar Menusu: {hovered_scene_item.name} (Renk, 45 deg Dondur, +Kopyala)"
                            status_type = "INFO"
                            status_timer = time.time()
                            item_dwell_timer.reset()
                    else:
                        item_dwell_timer.reset()
                        cursor_state = "DEFAULT"
                        current_mode = "2B KAT PLANI AKTIF" if top_down_mode else "3B STUDIO AKTIF"

            elif is_pinching and held_item is None:
                cursor_state = "GRAB"

        else:
            prev_primary_tip = None
            is_scaling_mode = False
            prev_two_hand_dist = None
            prev_two_hand_angle = None
            scaling_line_pts = None
            was_pinching_prev = False
            item_dwell_timer.reset()
            card_dwell_timer.reset()
            menu_dwell_timer.reset()
            toolbar_dwell_timer.reset()

        # Reset temporary success/warning messages after 3.5 seconds
        if status_type in ["SUCCESS", "WARNING"] and time.time() - status_timer > 3.5:
            status_message = "Mekan: [O] Zemin [U] Duvar [B] Boyut | [P] 2B Plan | [1-3] Sablon | [S] Kaydet [L] Yukle [Z] Geri"
            status_type = "INFO"

        # -------------------------------------------------------------
        # RENDERING PIPELINE (Bottom to Top)
        # -------------------------------------------------------------

        # 0. Render Smart Alignment Laser Guides on floor
        if active_guides:
            UIOverlay.draw_alignment_guides(display_frame, active_guides)

        # 1. Render all placed 3D Furniture Items in the scene (rugs first, then sorted by depth)
        sorted_scene = sort_scene_for_depth(scene_items)
        for it in sorted_scene:
            it.is_grabbed = (held_item == it)
            it.render(display_frame, top_down_mode=top_down_mode)

        # 2. Render Customization Menu if open (above active_menu_item)
        if menu_open and active_menu_item and active_menu_item in scene_items:
            active_menu_buttons = UIOverlay.draw_palette_menu(display_frame, active_menu_item.pos)

        # 3. Render Trash Can (Delete Zone at middle-left)
        is_trash_hovered = trash_can.contains_point(cursor_pos) if (held_item is not None) else False
        trash_can.draw(display_frame, is_holding=(held_item is not None), is_hovered=is_trash_hovered)

        # 4. Render Slide-up Furniture Drawer
        drawer.draw(display_frame, cursor_pos=cursor_pos)

        # 4.5. Render AR Two-Hand Scaling & 360° Steering Compass HUD (if active)
        if scaling_line_pts is not None and held_item is not None:
            pt1, pt2 = scaling_line_pts
            UIOverlay.draw_two_hand_scaler(display_frame, pt1, pt2, held_item.scale, rot_y=held_item.rotation_y)

        # 5. Render Top Glassmorphism HUD
        UIOverlay.draw_hud(display_frame, fps, current_mode)

        # 6. Render Top-Docked Status Banner & Interactive Top Toolbar
        UIOverlay.draw_status_banner(display_frame, status_message, status_type=status_type)
        toolbar_buttons, hovered_toolbar_btn = UIOverlay.draw_top_toolbar(
            display_frame,
            top_down_mode,
            cursor_pos=cursor_pos,
            active_preset=active_preset,
            can_undo=(len(history.undo_stack) > 0),
            room=room
        )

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
        elif key == ord('1'):
            trigger_toolbar_action("preset_salon", base_bg)
        elif key == ord('2'):
            trigger_toolbar_action("preset_ofis", base_bg)
        elif key == ord('3'):
            trigger_toolbar_action("preset_yatak", base_bg)
        elif key == ord('0'):
            trigger_toolbar_action("clear_room", base_bg)
        elif key == ord('p') or key == ord('P'):
            trigger_toolbar_action("view_toggle", base_bg)
        elif key == ord('o') or key == ord('O'):
            trigger_toolbar_action("room_floor", base_bg)
        elif key == ord('u') or key == ord('U'):
            trigger_toolbar_action("room_wall", base_bg)
        elif key == ord('b') or key == ord('B'):
            trigger_toolbar_action("room_size", base_bg)
        elif key == ord('z') or key == ord('Z'):
            trigger_toolbar_action("undo", base_bg)
        elif key == ord('s') or key == ord('S'):
            trigger_toolbar_action("save", base_bg)
        elif key == ord('l') or key == ord('L'):
            trigger_toolbar_action("load", base_bg)
        elif key == ord('f') or key == ord('F'):
            trigger_toolbar_action("snapshot", base_bg)
        elif key == ord('k') or key == ord('K'):
            target_it = held_item if held_item else active_menu_item
            if target_it and target_it in scene_items:
                history.push_undo(scene_items, room=room)
                cloned = target_it.clone(offset=(45, 25))
                if cursor_pos is not None:
                    cloned.pos[0] = float(cursor_pos[0])
                    cloned.pos[1] = float(cursor_pos[1])
                scene_items.append(cloned)
                held_item = cloned
                active_menu_item = cloned
                grabbed_at_time = time.time()
                grabbed_via_pinch = False
                offset_x = 0.0
                offset_y = 0.0
                menu_open = False
                status_message = f"KOPYALANDI: {cloned.name} cogaltildi - Birakmak icin cimdik yapin (veya SPACE)."
                status_type = "HOLDING"
                status_timer = time.time()
        elif key == ord('d') or key == ord('D'):
            drawer.toggle()
        elif key == ord('v') or key == ord('V'):
            show_pip_camera = not show_pip_camera
        elif key == ord('r') or key == ord('R'):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items)
                target_it.update_transform(delta_rot=45)
        elif key == ord('+') or key == ord('='):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items)
                target_it.update_transform(delta_scale=20)
        elif key == ord('-') or key == ord('_'):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items)
                target_it.update_transform(delta_scale=-20)
        elif key == ord('c') or key == ord('C'):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items)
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
                    if active_menu_item == held_item:
                        active_menu_item = None
                        menu_open = False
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
                history.push_undo(scene_items)
                deleted_name = held_item.name
                scene_items.remove(held_item)
                if active_menu_item == held_item:
                    active_menu_item = None
                    menu_open = False
                held_item = None
                grabbed_via_pinch = False
                status_message = f"SILINDI: {deleted_name} sahneden silindi (Z ile geri alabilirsiniz)."
                status_type = "SUCCESS"
                status_timer = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
