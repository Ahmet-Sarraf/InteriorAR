"""
InteriorAR Studio - Main Application
Touchless Spatial AR Interior Design with Air Mouse (1€ Filter), Slide-Up Paginated Catalog Drawer,
Bimanual 360° Steering Rotation & Vertical Scaling, Bijective 3D <-> 2D Floor Plan Mode,
Auto Wall-Snap & Auto-Rotate, Tabletop Elevation Stacking, Collision Detection,
Ready-Made Room Templates, Undo/Redo History, Multi-Slot Save/Load & Clean Snapshot Export.
Pair-programmed by Antigravity
"""

import sys
import os
import math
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


# The 4 orthogonal room wall orientations in 3D studio space:
# 215° (Back to Left Wall / Parallel to Right Wall)
# 125° (Parallel to Left Wall / Back to Right Wall)
# 305° (Parallel to Left Wall reversed / Facing Right Wall)
#  35° (Facing Left Wall / Parallel to Right Wall reversed)
ROOM_WALL_ANGLES = (35.0, 125.0, 215.0, 305.0)


def get_nearest_wall_angle(curr_angle):
    """
    Finds the closest orthogonal wall-aligned orientation (35°, 125°, 215°, 305°)
    to `curr_angle` so furniture straightens to match the wall in the orientation
    the user intended (horizontal OR vertical), rather than forcing a single angle.
    """
    best_angle = float(curr_angle)
    best_dist = 999.0
    # +0.5 deg forward bias ensures a 45° step (e.g. R key) always advances to the next wall angle
    probe = (float(curr_angle) + 0.5) % 360.0
    for wa in ROOM_WALL_ANGLES:
        diff = ((wa - probe + 180.0) % 360.0) - 180.0
        if abs(diff) < best_dist:
            best_dist = abs(diff)
            best_angle = wa
    return best_angle


def get_item_wall_margins_uv(item, room):
    """
    Computes orientation-aware half-extents (margin_u, margin_v) in normalized room coordinates
    so a horizontal bed can sit flush against the wall with its narrow side, while a vertical
    bed stops when its headboard touches the wall.
    """
    if item is None or room is None or not hasattr(item.model, "dimensions"):
        return 0.05, 0.05
    dx, _, dz = item.model.dimensions
    # Angle relative to the room's 215° coordinate axes
    rel_rad = np.radians(float(item.rotation_y) - 215.0)
    cos_r = abs(float(np.cos(rel_rad)))
    sin_r = abs(float(np.sin(rel_rad)))

    # Model half-extents along room X (u) and room Z (v)
    ext_x_px = 0.42 * item.scale * (dx * cos_r + dz * sin_r)
    ext_z_px = 0.42 * item.scale * (dx * sin_r + dz * cos_r)

    sz = room.current_size
    room_w_px = float(sz["w"]) * float(sz["scale"])
    room_d_px = float(sz["d"]) * float(sz["scale"])

    min_m = 0.015 if item.is_tabletop_item else 0.03
    margin_u = max(min_m, min(0.14, ext_x_px / max(1.0, room_w_px)))
    margin_v = max(min_m, min(0.14, ext_z_px / max(1.0, room_d_px)))
    return margin_u, margin_v


def compute_smart_alignment(
    raw_x, raw_y, held_item, scene_items, w, h, top_down_mode=False, room=None, ar_camera_mode=False
):
    """
    Computes magnetic alignment laser guides against nearby furniture items
    and straightens wall-adjacent furniture to the nearest wall-compatible angle
    (horizontal OR vertical depending on how the user angled it).
    """
    pitch_deg = room.ar_pitch if (ar_camera_mode and room is not None) else 16.0
    ground_off = (
        held_item.get_ground_offset_y(top_down_mode=top_down_mode, pitch_deg=pitch_deg)
        if held_item is not None else 0.0
    )
    margin_u, margin_v = get_item_wall_margins_uv(held_item, room)
    if room is not None:
        raw_x, raw_y = room.clamp_position(
            raw_x, raw_y, top_down_mode=top_down_mode, w=w, h=h,
            ground_offset_y=ground_off, margin_u=margin_u, margin_v=margin_v,
            ar_camera_mode=ar_camera_mode,
        )

    snap_thresh = 6.0
    snapped_x = float(raw_x)
    snapped_y = float(raw_y)
    guides = []

    # 1. Check alignment with nearby non-rug furniture items
    best_dx = snap_thresh + 1.0
    best_dy = snap_thresh + 1.0
    snap_target_x = None
    snap_target_y = None

    for other in scene_items:
        if other is held_item or other.is_floor_item:
            continue
        ox, oy = float(other.pos[0]), float(other.pos[1])
        dist = float(np.hypot(raw_x - ox, raw_y - oy))
        if dist > 280.0:
            continue

        dx = abs(raw_x - ox)
        dy = abs(raw_y - oy)

        if dx <= snap_thresh and dx < best_dx:
            best_dx = dx
            snapped_x = ox
            snap_target_x = (ox, oy, "HİZALI X", False)

        if dy <= snap_thresh and dy < best_dy:
            best_dy = dy
            snapped_y = oy
            snap_target_y = (ox, oy, "HİZALI Y", False)

    # 2. Smart Wall-Adaptive Straightening (all 4 room walls) + Live Metric Laser Ruler
    if room is not None and held_item is not None and not held_item.is_floor_item:
        u, v = room.screen_to_room_uv(
            snapped_x, snapped_y + ground_off, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode
        )
        wall_v_lim = 0.49 - margin_v
        wall_u_lim = 0.49 - margin_u

        near_v_neg = (v <= -wall_v_lim + 0.055)   # +Z window wall
        near_v_pos = (v >= wall_v_lim - 0.055)    # -Z wall
        near_u_pos = (u >= wall_u_lim - 0.055)    # -X door wall
        near_u_neg = (u <= -wall_u_lim + 0.055)   # +X wall

        if (near_v_neg or near_v_pos or near_u_pos or near_u_neg) and not held_item.is_tabletop_item:
            target_rot = get_nearest_wall_angle(held_item.rotation_y)
            rot_diff = ((target_rot - held_item.rotation_y + 180.0) % 360.0) - 180.0
            if abs(rot_diff) <= 2.5:
                held_item.rotation_y = target_rot
            else:
                held_item.rotation_y = (held_item.rotation_y + 0.42 * rot_diff) % 360.0

            # Recompute margins with straightened angle so item sits flush against the wall
            margin_u, margin_v = get_item_wall_margins_uv(held_item, room)
            snapped_x, snapped_y = room.clamp_position(
                snapped_x, snapped_y, top_down_mode=top_down_mode, w=w, h=h,
                ground_offset_y=ground_off, margin_u=margin_u, margin_v=margin_v,
                ar_camera_mode=ar_camera_mode,
            )
            u, v = room.screen_to_room_uv(
                snapped_x, snapped_y + ground_off, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode
            )

            if near_v_neg or near_v_pos:
                orient_lbl = "YATAY" if int(round(target_rot)) in (125, 305) else "DİKEY"
                w_lbl = "PENCERE DUVARI" if near_v_neg else "ÖN DUVAR"
                p1 = room.room_uv_to_screen(-0.44, v, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
                p2 = room.room_uv_to_screen(0.44, v, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
                guides.append({
                    "type": "wall_3d", "from": p1, "to": p2, "is_center": True,
                    "label": f"{w_lbl} ({orient_lbl} HİZALI)"
                })

            if near_u_pos or near_u_neg:
                orient_lbl = "YATAY" if int(round(target_rot)) in (35, 215) else "DİKEY"
                w_lbl = "KAPI DUVARI" if near_u_pos else "YAN DUVAR"
                p1 = room.room_uv_to_screen(u, -0.44, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
                p2 = room.room_uv_to_screen(u, 0.44, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
                guides.append({
                    "type": "wall_3d", "from": p1, "to": p2, "is_center": True,
                    "label": f"{w_lbl} ({orient_lbl} HİZALI)"
                })

        # 2.5 Live Metric Laser Ruler (cm distances to closest wall & closest furniture)
        g_pt = room.room_uv_to_screen(u, v, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
        dists = room.get_nearest_wall_distances_cm(u, v, margin_u=margin_u, margin_v=margin_v)
        # Closest wall on U axis or V axis (only draw when not flush at 0 cm and within 190 cm)
        wall_candidates = [
            (dists["u_neg_cm"], (-0.49, v)),
            (dists["u_pos_cm"], (0.49, v)),
            (dists["v_neg_cm"], (u, -0.49)),
            (dists["v_pos_cm"], (u, 0.49)),
        ]
        min_w_cm, (wu, wv) = min(wall_candidates, key=lambda x: x[0])
        if 4 <= min_w_cm <= 190:
            w_pt = room.room_uv_to_screen(wu, wv, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
            guides.append({
                "type": "ruler", "from": g_pt, "to": w_pt, "is_wall": True,
                "label": f"Duvar: {min_w_cm} cm"
            })

        # Nearest solid furniture clearance in cm
        sz = room.current_size
        best_nb = None
        best_nb_cm = 220
        for other in scene_items:
            if other is held_item or other.is_floor_item or other.is_tabletop_item:
                continue
            o_off = other.get_ground_offset_y(top_down_mode=top_down_mode, pitch_deg=pitch_deg)
            ou, ov = room.screen_to_room_uv(
                other.pos[0], other.pos[1] + o_off, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode
            )
            du_cm = (u - ou) * float(sz["w_m"]) * 100.0
            dv_cm = (v - ov) * float(sz["d_m"]) * 100.0
            dist_cm = int(round(math.hypot(du_cm, dv_cm)))
            if 10 <= dist_cm < best_nb_cm:
                best_nb_cm = dist_cm
                best_nb = room.room_uv_to_screen(ou, ov, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
        if best_nb is not None:
            guides.append({
                "type": "ruler", "from": g_pt, "to": best_nb, "is_wall": False,
                "label": f"{best_nb_cm} cm"
            })

    # 3. Check alignment with room center crosshair if close to center
    center_x, center_y = float(w // 2), float(int(h * 0.68))
    if room is not None:
        center_x, center_y = room.room_uv_to_screen(
            0.0, 0.0, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode
        )

    if snap_target_x is None and abs(snapped_x - center_x) <= snap_thresh and abs(snapped_y - center_y) <= 180.0:
        snapped_x = center_x
        snap_target_x = (center_x, center_y, "MERKEZ X", True)

    if snap_target_y is None and abs(snapped_y - center_y) <= snap_thresh and abs(snapped_x - center_x) <= 180.0:
        snapped_y = center_y
        snap_target_y = (center_x, center_y, "MERKEZ Y", True)

    if snap_target_x is not None:
        tx, ty, lbl, is_c = snap_target_x
        guides.append({
            "type": "vertical",
            "coord": tx,
            "from": (tx, ty),
            "to": (snapped_x, snapped_y),
            "is_center": is_c,
            "label": lbl
        })

    if snap_target_y is not None:
        tx, ty, lbl, is_c = snap_target_y
        guides.append({
            "type": "horizontal",
            "coord": ty,
            "from": (tx, ty),
            "to": (snapped_x, snapped_y),
            "is_center": is_c,
            "label": lbl
        })

    return snapped_x, snapped_y, guides


def update_scene_physics(scene_items):
    """
    Updates tabletop elevation stacking (e.g., laptop/TV/lamp on desk/table/unit)
    and computes floor footprint collision flags between solid furniture pieces.
    """
    surface_providers = [it for it in scene_items if it.is_surface_provider]

    for it in scene_items:
        it.is_colliding = False
        if it.is_tabletop_item:
            best_elev = 0.0
            ix, iy = float(it.pos[0]), float(it.pos[1])
            for surf in surface_providers:
                if surf is it:
                    continue
                sx1, sy1, sx2, sy2 = surf.get_footprint_rect()
                pad = 22.0
                if (sx1 - pad <= ix <= sx2 + pad) and (sy1 - pad <= iy <= sy2 + pad):
                    best_elev = max(best_elev, surf.get_surface_height_px())
            it.elevation_px = best_elev

    # Check solid floor furniture collisions
    for i, a in enumerate(scene_items):
        if a.render_layer != 1:
            continue
        for b in scene_items[i + 1:]:
            if b.render_layer != 1:
                continue
            if a.overlaps_with(b):
                a.is_colliding = True
                b.is_colliding = True


def sort_scene_for_depth(scene_items):
    """
    Sorts scene items by vertical render layer (0=Rug, 1=Furniture, 2=Tabletop/Wall, 3=Ceiling)
    and then back-to-front by screen Y coordinate.
    """
    return sorted(scene_items, key=lambda it: (it.render_layer, float(it.pos[1])))


def main():
    print("=" * 78)
    print("  InteriorAR Studio: 3B Stüdyo, 2B Kat Planı & Hazır Oda Şablonları Sistemi")
    print("=" * 78)
    print("Kontroller (Sağ El & Sol El Görev Ayrımı):")
    print("  - SAĞ EL (İşaret/Çimdik): İmleç Hareketi, Mobilya Tutma, Sürükleme ve Bırakma")
    print("  - SOL EL (Çimdik + Hareket): Yukarı/Aşağı -> BÜYÜT/KÜÇÜLT | Sağa/Sola -> 360° DÖNDÜR")
    print("  - Üst Araç Çubuğu       : Zemin (O), Duvar (U), Boyut (B), Canlı AR (A), 3B/2B Plan, Şablonlar")
    print("  - Sağ Düz El Yukarı     : Mobilya Çekmecesini açar (D tuşu da açar, ,/. sayfa geçer)")
    print("  - Çekmecede 2.0 sn Dur  : Mobilyayı sahneye alır (Kazara alma engellendi)")
    print("  - Çöp Kutusuna Bırakma  : Mobilyayı çöp kutusuna götürüp bırakınca siler")
    print("  - 1.8 sn Üzerinde Bekle : Renk, Döndürme ve Kopyalama Menüsünü açar")
    print("Klavye Kısayolları:")
    print("  - O / U / B             : Zemin Malzemesi (O) / Duvar Rengi (U) / Oda Boyutu (B)")
    print("  - P / A                 : 3B Stüdyo <-> 2B Kat Planı (P) / Canlı AR Kamera Modu (A)")
    print("  - [ / ]                 : Canlı AR Modunda Zemin Eğimini Kalibre Et")
    print("  - 1 / 2 / 3 / 0         : Hazır Şablon Yükle (1: Salon, 2: Ofis, 3: Yatak, 0: Boş Oda)")
    print("  - Z / Y                 : Geri Al - Undo (Z) / İleri Al - Redo (Y)")
    print("  - S / L / TAB           : Kaydet (S) / Yükle (L) / Kayıt Yuvası Değiştir (TAB: Slot 1-3)")
    print("  - F / K                 : Temiz Fotoğraf Çıktısı Al (F) / Mobilyayı Kopyala (K)")
    print("  - D / , / .             : Çekmeceyi Aç-Kapat (D) / Önceki-Sonraki Sayfa (, / .)")
    print("  - V / R / + / - / C     : Kamera Önizleme (V) / 45° Döndür (R) / Boyut (+/-) / Renk (C)")
    print("  - Q / ESC               : Çıkış")
    print("=" * 78)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera açılamadı. Lütfen izinleri kontrol edin.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.join(base_dir, "assets")
    models_dir = os.path.join(assets_dir, "models")

    history = SceneHistory(base_dir=base_dir, max_steps=30)

    scene_items = [
        FurnitureItem("Modern Berjer", os.path.join(models_dir, "chairModernCushion.obj"), initial_pos=(640, 440), initial_scale=135.0)
    ]
    active_menu_item = scene_items[0]
    active_preset = None

    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6)
    cursor = AirCursor(smoothing_factor=0.35)
    drawer = FurnitureDrawer(assets_dir=assets_dir, screen_w=1280, screen_h=720)
    trash_can = TrashCan(center=(640, 164), radius=38)

    item_dwell_timer = DwellTimer(target_time=1.8, max_drift_px=45)
    card_dwell_timer = DwellTimer(target_time=2.0, max_drift_px=36)
    menu_dwell_timer = DwellTimer(target_time=0.8, max_drift_px=32)
    toolbar_dwell_timer = DwellTimer(target_time=0.85, max_drift_px=30)
    ar_cal_dwell_timer = DwellTimer(target_time=0.70, max_drift_px=28)
    trash_dwell_timer = DwellTimer(target_time=0.85, max_drift_px=45)

    held_item = None
    offset_x = 0.0
    offset_y = 0.0
    grabbed_via_pinch = False
    was_pinching_prev = False

    dropped_cooldowns = {}
    grabbed_at_time = 0.0

    menu_open = False
    active_menu_buttons = []
    active_guides = []
    toolbar_buttons = []
    hovered_toolbar_btn = None
    ar_cal_buttons = []
    hovered_ar_btn = None
    hovered_scene_item = None

    room = VirtualRoom()
    top_down_mode = False      # False = 3D Isometric Studio, True = 2D Top-Down Floor Plan
    ar_camera_mode = False     # True = Live Webcam AR Room Background
    show_pip_camera = True     # Small corner preview

    status_message = "Hoş Geldiniz! ZEMİN (O), DUVAR (U), BOYUT (B) veya CANLI AR (A) ile mekanı özelleştirin."
    status_type = "INFO"
    status_timer = time.time()

    prev_time = time.time()
    fps = 60.0

    left_ctrl_pt = None
    prev_left_pt = None
    left_depth_sz = None
    prev_left_depth = None
    was_left_pinching_prev = False
    left_locked_item = None
    left_toggle_time = 0.0
    left_transform_history = []
    is_scaling_mode = False
    scaling_cooldown_until = 0.0
    target_scale_item = None

    def adjust_ar_calibration_preserving_items(d_pitch=0.0, d_cy=0.0, reset=False, w=1280, h=720):
        """Adjusts Live AR floor pitch/height while keeping existing items anchored to their (u, v) floor positions."""
        nonlocal status_message, status_type, status_timer
        old_pitch = room.ar_pitch
        uv_pts = [
            room.screen_to_room_uv(
                it.pos[0], it.pos[1] + it.get_ground_offset_y(top_down_mode=False, pitch_deg=old_pitch),
                top_down_mode=False, w=w, h=h, ar_camera_mode=True
            )
            for it in scene_items
        ]
        if reset:
            room.ar_pitch = 16.0
            room.ar_cy_offset = 0.0
        else:
            room.adjust_ar_calibration(d_pitch=d_pitch, d_cy=d_cy)
        new_pitch = room.ar_pitch
        for it, (u, v) in zip(scene_items, uv_pts):
            nx, ny = room.room_uv_to_screen(u, v, top_down_mode=False, w=w, h=h, ar_camera_mode=True)
            it.pos[0] = float(nx)
            it.pos[1] = float(ny - it.get_ground_offset_y(top_down_mode=False, pitch_deg=new_pitch))
        status_message = f"AR KALİBRASYON: Eğim {int(room.ar_pitch)}° | Yükseklik {int(room.ar_cy_offset)}px"
        status_type = "INFO"
        status_timer = time.time()

    def release_held_item(allow_trash=True, cursor_pt=None):
        """Places or deletes the currently held item, keeping active selection and timers consistent."""
        nonlocal held_item, grabbed_via_pinch, active_menu_item, menu_open
        nonlocal status_message, status_type, status_timer
        if held_item is None:
            return
        if allow_trash and trash_can.contains_point(cursor_pt):
            deleted_name = held_item.name
            if held_item in scene_items:
                scene_items.remove(held_item)
            if active_menu_item == held_item:
                active_menu_item = scene_items[-1] if scene_items else None
                menu_open = False
            status_message = f"SİLİNDİ: {deleted_name} çöp kutusuna atıldı (Z ile geri alabilirsiniz)."
        else:
            dropped_cooldowns[held_item] = time.time()
            status_message = f"YERLEŞTİRİLDİ: {held_item.name} odaya sabitlendi."
        status_type = "SUCCESS"
        status_timer = time.time()
        held_item = None
        grabbed_via_pinch = False
        trash_dwell_timer.reset()

    def apply_palette_button(btn_info, cursor_pt=None):
        """Executes a customization palette button action (color, rotate, duplicate, delete, close)."""
        nonlocal held_item, grabbed_via_pinch, active_menu_item, menu_open
        nonlocal grabbed_at_time, offset_x, offset_y, status_message, status_type, status_timer
        action = btn_info.get("action")
        if action == "rotate":
            history.push_undo(scene_items, room=room)
            active_menu_item.update_transform(delta_rot=45)
            status_message = f"{active_menu_item.name} 45° döndürüldü."
            status_type = "INFO"
        elif action == "duplicate":
            history.push_undo(scene_items, room=room)
            cloned = active_menu_item.clone(offset=(30, 20))
            if cursor_pt is not None:
                cloned.pos[0] = float(cursor_pt[0])
                cloned.pos[1] = float(cursor_pt[1])
            scene_items.append(cloned)
            held_item = cloned
            active_menu_item = cloned
            grabbed_at_time = time.time()
            grabbed_via_pinch = False
            offset_x = 0.0
            offset_y = 0.0
            menu_open = False
            status_message = f"KOPYALANDI: {cloned.name} çoğaltıldı - İstediğiniz yere bırakın."
            status_type = "HOLDING"
        elif action == "toggle_lock":
            history.push_undo(scene_items, room=room)
            active_menu_item.is_locked = not active_menu_item.is_locked
            state_lbl = "KİLİTLENDİ" if active_menu_item.is_locked else "KİLİDİ AÇILDI"
            status_message = f"{active_menu_item.name} {state_lbl}."
            status_type = "SUCCESS"
        elif action == "delete":
            if active_menu_item.is_locked:
                status_message = f"KİLİTLİ: {active_menu_item.name} silinmeden önce kilidini açın."
                status_type = "WARNING"
            else:
                history.push_undo(scene_items, room=room)
                deleted_name = active_menu_item.name
                if active_menu_item in scene_items:
                    scene_items.remove(active_menu_item)
                active_menu_item = scene_items[-1] if scene_items else None
                menu_open = False
                status_message = f"SİLİNDİ: {deleted_name} menüden silindi (Z ile geri alabilirsiniz)."
                status_type = "SUCCESS"
        elif action == "close":
            menu_open = False
            status_message = "Ayar menüsü kapatıldı."
            status_type = "INFO"
        else:
            history.push_undo(scene_items, room=room)
            active_menu_item.custom_color = btn_info["bgr"]
            status_message = f"Renk güncellendi: {btn_info['name']}"
            status_type = "INFO"
        status_timer = time.time()
        menu_dwell_timer.reset()

    def trigger_toolbar_action(action_id, current_bg_canvas):
        nonlocal scene_items, held_item, active_menu_item, menu_open, top_down_mode, ar_camera_mode
        nonlocal active_preset, status_message, status_type, status_timer, grabbed_via_pinch

        if action_id == "view_toggle":
            old_top_down = top_down_mode
            old_ar = ar_camera_mode
            ar_camera_mode = False
            top_down_mode = not top_down_mode
            room.convert_scene_positions(
                scene_items, from_top_down=old_top_down, to_top_down=top_down_mode,
                from_ar=old_ar, to_ar=False
            )
            mode_lbl = "2B Kuşbakışı Kat Planı" if top_down_mode else "3B İzometrik Stüdyo"
            status_message = f"GÖRÜNÜM DEĞİŞTİ: {mode_lbl} (Eşya konumları korundu)"
            status_type = "INFO"
            status_timer = time.time()

        elif action_id == "ar_toggle":
            old_top_down = top_down_mode
            old_ar = ar_camera_mode
            ar_camera_mode = not ar_camera_mode
            if ar_camera_mode:
                top_down_mode = False
                room.convert_scene_positions(
                    scene_items, from_top_down=old_top_down, to_top_down=False,
                    from_ar=old_ar, to_ar=True
                )
                status_message = "CANLI AR KAMERA AKTİF: Gerçek odanıza 3B mobilya yerleştirin ([ / ] ile eğim ayarı)!"
            else:
                room.convert_scene_positions(
                    scene_items, from_top_down=old_top_down, to_top_down=False,
                    from_ar=old_ar, to_ar=False
                )
                status_message = "3B SANAL STÜDYO AKTİF: Sanal mimari mekana dönüldü."
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id == "room_floor":
            history.push_undo(scene_items, room=room)
            fl = room.cycle_floor()
            status_message = f"ZEMİN DEĞİŞTİ: {fl['name']}"
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id == "room_wall":
            history.push_undo(scene_items, room=room)
            wl = room.cycle_wall()
            status_message = f"DUVAR DEĞİŞTİ: {wl['name']}"
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id == "room_size":
            history.push_undo(scene_items, room=room)
            active_pitch = room.ar_pitch if ar_camera_mode else 16.0
            # Preserve normalized room coordinates (u, v) of each item's floor contact point across room size change
            uv_list = [
                room.screen_to_room_uv(
                    it.pos[0],
                    it.pos[1] + it.get_ground_offset_y(top_down_mode=top_down_mode, pitch_deg=active_pitch),
                    top_down_mode=top_down_mode,
                    ar_camera_mode=ar_camera_mode,
                )
                for it in scene_items
            ]
            old_sz = room.current_size
            sz = room.cycle_size()
            ratio = float(sz["scale"]) / float(old_sz["scale"])
            for it, (u, v) in zip(scene_items, uv_list):
                it.scale = max(45.0, min(350.0, it.scale * ratio))
                nx, ny = room.room_uv_to_screen(u, v, top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode)
                it.pos[0] = float(nx)
                it.pos[1] = float(ny - it.get_ground_offset_y(top_down_mode=top_down_mode, pitch_deg=active_pitch))
            status_message = f"ODA BOYUTU: {sz['name']} (Mobilyalar odaya göre ölçeklendi)"
            status_type = "SUCCESS"
            status_timer = time.time()

        elif action_id == "rotate_room":
            history.push_undo(scene_items, room=room)
            old_top_down = top_down_mode
            if top_down_mode:
                top_down_mode = False
            active_pitch = room.ar_pitch if ar_camera_mode else 16.0
            uv_list = [
                room.screen_to_room_uv(
                    it.pos[0],
                    it.pos[1] + it.get_ground_offset_y(top_down_mode=old_top_down, pitch_deg=active_pitch),
                    top_down_mode=old_top_down, ar_camera_mode=ar_camera_mode,
                )
                for it in scene_items
            ]
            new_yaw = room.cycle_view_angle(1)
            for it, (u, v) in zip(scene_items, uv_list):
                nx, ny = room.room_uv_to_screen(u, v, top_down_mode=False, ar_camera_mode=ar_camera_mode)
                it.pos[0] = float(nx)
                it.pos[1] = float(ny - it.get_ground_offset_y(top_down_mode=False, pitch_deg=active_pitch))
            status_message = f"ODA DÖNDÜRÜLDÜ: Köşe {room.view_angle_idx + 1}/4 ({int(new_yaw)}°)"
            status_type = "INFO"
            status_timer = time.time()

        elif action_id == "cycle_slot":
            new_slot = history.cycle_slot()
            status_message = f"KAYIT YUVASI DEĞİŞTİ: Slot {new_slot} aktif (KAYDET/YÜKLE hazır)"
            status_type = "INFO"
            status_timer = time.time()

        elif action_id == "ar_pitch_down":
            adjust_ar_calibration_preserving_items(d_pitch=-2.0)
        elif action_id == "ar_pitch_up":
            adjust_ar_calibration_preserving_items(d_pitch=2.0)
        elif action_id == "ar_height_up":
            adjust_ar_calibration_preserving_items(d_cy=-12.0)
        elif action_id == "ar_height_dn":
            adjust_ar_calibration_preserving_items(d_cy=12.0)
        elif action_id == "ar_reset":
            adjust_ar_calibration_preserving_items(reset=True)

        elif action_id in ("preset_salon", "preset_ofis", "preset_yatak"):
            preset_key = action_id.replace("preset_", "")
            history.push_undo(scene_items, room=room)
            new_items, title = RoomTemplates.load_preset(
                preset_key, models_dir, top_down_mode=top_down_mode, room=room
            )
            if new_items:
                if ar_camera_mode and not top_down_mode:
                    room.convert_scene_positions(
                        new_items, from_top_down=False, to_top_down=False, from_ar=False, to_ar=True
                    )
                scene_items = new_items
                held_item = None
                grabbed_via_pinch = False
                menu_open = False
                active_menu_item = scene_items[-1]
                active_preset = preset_key
                status_message = f"ŞABLON YÜKLENDİ: {title} ({len(scene_items)} eşya hazır!)"
                status_type = "SUCCESS"
                status_timer = time.time()

        elif action_id == "delete_item":
            target_del = held_item if held_item is not None else active_menu_item
            if target_del is not None and target_del in scene_items:
                if target_del.is_locked:
                    status_message = f"KİLİTLİ: {target_del.name} silinmeden önce menüden kilidi açın."
                    status_type = "WARNING"
                    status_timer = time.time()
                else:
                    history.push_undo(scene_items, room=room)
                    deleted_name = target_del.name
                    scene_items.remove(target_del)
                    held_item = None
                    grabbed_via_pinch = False
                    menu_open = False
                    active_menu_item = scene_items[-1] if scene_items else None
                    status_message = f"SİLİNDİ: {deleted_name} sahneden kaldırıldı (Z ile geri alabilirsiniz)."
                    status_type = "SUCCESS"
                    status_timer = time.time()
            else:
                status_message = "SİL: Silinecek seçili bir eşya yok."
                status_type = "WARNING"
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
                status_message = "BOŞ ODA: Sahnedeki tüm eşyalar temizlendi (Z ile geri alabilirsiniz)."
                status_type = "INFO"
                status_timer = time.time()

        elif action_id == "undo":
            restored = history.pop_undo(models_dir, top_down_mode=top_down_mode, room=room, current_items=scene_items)
            if restored is not None:
                scene_items = restored
                held_item = None
                grabbed_via_pinch = False
                menu_open = False
                active_menu_item = scene_items[-1] if scene_items else None
                status_message = f"GERİ ALINDI: Önceki sahne durumuna dönüldü ({len(scene_items)} eşya)."
                status_type = "SUCCESS"
                status_timer = time.time()
            else:
                status_message = "GERİ AL: Geri alınacak işlem bulunamadı."
                status_type = "WARNING"
                status_timer = time.time()

        elif action_id == "redo":
            restored = history.pop_redo(models_dir, top_down_mode=top_down_mode, room=room, current_items=scene_items)
            if restored is not None:
                scene_items = restored
                held_item = None
                grabbed_via_pinch = False
                menu_open = False
                active_menu_item = scene_items[-1] if scene_items else None
                status_message = f"İLERİ ALINDI: Sonraki sahne durumuna geçildi ({len(scene_items)} eşya)."
                status_type = "SUCCESS"
                status_timer = time.time()
            else:
                status_message = "İLERİ AL: İleri alınacak işlem bulunamadı."
                status_type = "WARNING"
                status_timer = time.time()

        elif action_id == "save":
            save_path = history.save_to_disk(scene_items, room=room)
            rel_path = os.path.relpath(save_path, base_dir)
            status_message = f"KAYDEDİLDİ (Slot {history.active_slot}): '{rel_path}' dosyasına kaydedildi ({len(scene_items)} eşya)."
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
                status_message = f"YÜKLENDİ (Slot {history.active_slot}): Kayıtlı oda sahneye yüklendi ({len(scene_items)} eşya)."
                status_type = "SUCCESS"
                status_timer = time.time()
            else:
                status_message = f"UYARI: Slot {history.active_slot} için kayıtlı oda bulunamadı (Önce S ile kaydedin)."
                status_type = "WARNING"
                status_timer = time.time()

        elif action_id == "snapshot":
            snap_name = history.export_snapshot(current_bg_canvas, scene_items, top_down_mode=top_down_mode, room=room)
            status_message = f"FOTOĞRAF ÇEKİLDİ: 'snapshots/{snap_name}' kaydedildi!"
            status_type = "SUCCESS"
            status_timer = time.time()

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("[WARN] Kameradan görüntü alınamadı.")
            break

        raw_frame = cv2.flip(raw_frame, 1)
        if raw_frame.shape[1] != 1280 or raw_frame.shape[0] != 720:
            raw_frame = cv2.resize(raw_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        h, w = raw_frame.shape[:2]

        curr_time = time.time()
        dt = curr_time - prev_time
        prev_time = curr_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        if ar_camera_mode:
            base_bg = room.decorate_ar_camera_frame(raw_frame)
        elif top_down_mode:
            base_bg = room.get_blueprint_canvas(w, h)
        else:
            base_bg = room.get_studio_canvas(w, h)
        display_frame = base_bg.copy()

        tracker.process(raw_frame)
        right_hand, left_hand = tracker.get_separated_hands((h, w))

        current_mode = "CANLI AR KAMERA" if ar_camera_mode else ("2B KAT PLANI" if top_down_mode else "3B STÜDYO")
        cursor_state = "DEFAULT"
        dwell_progress = 0.0
        cursor_pos = None
        active_guides = []
        hovered_scene_item = None
        hovered_ar_btn = None

        def finish_left_hand_scaling(restore_secs=0.20):
            nonlocal is_scaling_mode, left_locked_item, prev_left_pt, prev_left_depth
            nonlocal scaling_cooldown_until, offset_x, offset_y, status_message, status_type, status_timer
            if not is_scaling_mode:
                return
            now_f = time.time()
            if left_locked_item is not None and left_transform_history:
                for hist_t, hist_scale, hist_rot in reversed(left_transform_history):
                    if now_f - hist_t >= restore_secs:
                        left_locked_item.scale = hist_scale
                        left_locked_item.rotation_y = hist_rot
                        break
                # Gentle cardinal wall-angle snap (±6 deg around 35, 125, 215, 305) so manual rotation aligns cleanly
                for cardinal in (35.0, 125.0, 215.0, 305.0):
                    diff = ((left_locked_item.rotation_y - cardinal + 180.0) % 360.0) - 180.0
                    if abs(diff) <= 6.0:
                        left_locked_item.rotation_y = cardinal
                        break
                deg_now = int(left_locked_item.rotation_y) % 360
                pct_now = int((left_locked_item.scale / 135.0) * 100)
                status_message = f"SOL EL SABİTLENDİ: {left_locked_item.name} (Ölçek: %{pct_now}, Yön: {deg_now}°) - Seçim kaldırıldı."
                status_type = "SUCCESS"
                status_timer = now_f

            is_scaling_mode = False
            left_locked_item = None
            prev_left_pt = None
            prev_left_depth = None
            left_transform_history.clear()
            scaling_cooldown_until = now_f + 0.20
            if held_item is not None and cursor.get_pos() is not None:
                cpos = cursor.get_pos()
                offset_x = held_item.pos[0] - cpos[0]
                offset_y = held_item.pos[1] - cpos[1]

        # ---------------------------------------------------------------------
        # SOL EL (LEFT HAND): Sticky Toggle Selection & Control
        # - 1. Çimdik: Mobilyayı seçer ve Boyut/Yön modunu başlatır
        # - El Açıkken Hareket: Yukarı/Aşağı = Boyut, Sağ/Sol = 360° Yön
        # - 2. Çimdik (veya Eli İndirme): Boyut ve Yönü sabitler, seçimi kaldırır!
        # ---------------------------------------------------------------------
        if left_hand is not None and not drawer.is_open:
            left_pinch, lx_raw, ly_raw, _ = tracker.get_pinch(
                left_hand, threshold_px=38, adaptive=True, was_pinching=was_left_pinching_prev
            )
            left_pinch_clicked = left_pinch and not was_left_pinching_prev
            was_left_pinching_prev = left_pinch

            raw_lx, raw_ly = (left_hand[8][0], left_hand[8][1]) if not left_pinch else (lx_raw, ly_raw)
            raw_depth_sz = tracker.get_hand_depth_size(left_hand)

            if left_ctrl_pt is None:
                left_ctrl_pt = (float(raw_lx), float(raw_ly))
            else:
                left_ctrl_pt = (
                    0.45 * float(raw_lx) + 0.55 * left_ctrl_pt[0],
                    0.45 * float(raw_ly) + 0.55 * left_ctrl_pt[1]
                )

            if left_depth_sz is None:
                left_depth_sz = raw_depth_sz
            else:
                left_depth_sz = 0.35 * raw_depth_sz + 0.65 * left_depth_sz

            hovered_left_item = None
            if scene_items:
                lx_i, ly_i = int(left_ctrl_pt[0]), int(left_ctrl_pt[1])
                for it in reversed(sort_scene_for_depth(scene_items)):
                    if it.contains_point((lx_i, ly_i)):
                        hovered_left_item = it
                        break

            now_t = time.time()

            if left_pinch_clicked and (now_t - left_toggle_time > 0.25):
                left_toggle_time = now_t

                if not is_scaling_mode:
                    chosen = (
                        hovered_left_item if hovered_left_item is not None
                        else (held_item if held_item is not None else active_menu_item)
                    )
                    if chosen is not None and chosen in scene_items:
                        if chosen.is_locked:
                            status_message = f"KİLİTLİ: {chosen.name} boyut/yön kilitli (Menüden kilidi açabilirsiniz)."
                            status_type = "WARNING"
                            status_timer = now_t
                        else:
                            history.push_undo(scene_items, room=room)
                            left_locked_item = chosen
                            active_menu_item = chosen
                            is_scaling_mode = True
                            prev_left_pt = left_ctrl_pt
                            prev_left_depth = left_depth_sz
                            left_transform_history = [(now_t, chosen.scale, chosen.rotation_y)]
                            status_message = f"SOL EL SEÇİLDİ: {chosen.name} | Yukarı/Aşağı: Boyut, Sağ/Sol: Yön | Sabitlemek için 2. Çimdik"
                            status_type = "HOLDING"
                            status_timer = now_t
                else:
                    finish_left_hand_scaling(restore_secs=0.20)

            if is_scaling_mode and left_locked_item is not None and left_locked_item in scene_items:
                if not left_pinch and (now_t - left_toggle_time > 0.18):
                    if prev_left_pt is not None and prev_left_depth is not None:
                        dx = max(-22.0, min(22.0, left_ctrl_pt[0] - prev_left_pt[0]))
                        # Vertical movement: moving hand UP (smaller Y) increases scale (+)
                        dy_up = max(-22.0, min(22.0, prev_left_pt[1] - left_ctrl_pt[1]))

                        # Horizontal movement (Sağ/Sol) -> 360° Rotation
                        delta_rot = dx * 1.45 if abs(dx) > 0.55 else 0.0
                        # Vertical movement (Yukarı/Aşağı) -> Scale (decoupled from wrist rotation!)
                        vert_deadzone = 1.1 if abs(dx) > 3.5 else 0.55
                        delta_scale = dy_up * 0.95 if abs(dy_up) > vert_deadzone else 0.0

                        if delta_scale != 0.0 or delta_rot != 0.0:
                            left_locked_item.update_transform(delta_scale=delta_scale, delta_rot=delta_rot)

                        left_transform_history.append((now_t, left_locked_item.scale, left_locked_item.rotation_y))
                        if len(left_transform_history) > 25:
                            left_transform_history.pop(0)

                prev_left_pt = left_ctrl_pt
                prev_left_depth = left_depth_sz
                target_scale_item = left_locked_item
                current_mode = f"SOL EL AKTİF: {left_locked_item.name} (2. Çimdik = Sabitle)"
            else:
                is_scaling_mode = False
                left_locked_item = None
                target_scale_item = hovered_left_item if hovered_left_item is not None else active_menu_item
        else:
            if is_scaling_mode:
                finish_left_hand_scaling(restore_secs=0.32)
            was_left_pinching_prev = False
            left_ctrl_pt = None
            prev_left_pt = None
            left_depth_sz = None
            prev_left_depth = None
            target_scale_item = active_menu_item

        is_scaling_active_or_cooldown = is_scaling_mode or (time.time() < scaling_cooldown_until)

        # ---------------------------------------------------------------------
        # SAĞ EL (RIGHT HAND): Air Mouse Cursor, Grab, Drag & Drop
        # ---------------------------------------------------------------------
        if right_hand is not None:
            primary_hand = right_hand
            fingers = tracker.get_fingers_up(primary_hand)

            raw_finger_tip = (primary_hand[8][0], primary_hand[8][1])
            cursor_pos = cursor.update(raw_finger_tip)

            is_pinching, px, py, pinch_dist = tracker.get_pinch(
                primary_hand, threshold_px=42, was_pinching=was_pinching_prev
            )
            pinch_clicked = is_pinching and not was_pinching_prev
            pinch_released = not is_pinching and was_pinching_prev
            was_pinching_prev = is_pinching

            if pinch_clicked and is_scaling_mode:
                finish_left_hand_scaling(restore_secs=0.20)
                is_scaling_active_or_cooldown = False

            if is_scaling_mode and held_item is not None and cursor_pos is not None:
                offset_x = held_item.pos[0] - cursor_pos[0]
                offset_y = held_item.pos[1] - cursor_pos[1]

            hovered_toolbar_btn = None
            if not drawer.is_open and cursor_pos is not None:
                for tb in toolbar_buttons:
                    bx1, by1, bx2, by2 = tb["bbox"]
                    if bx1 <= cursor_pos[0] <= bx2 and by1 <= cursor_pos[1] <= by2:
                        hovered_toolbar_btn = tb
                        break
                if ar_camera_mode and hovered_toolbar_btn is None:
                    for ab in ar_cal_buttons:
                        bx1, by1, bx2, by2 = ab["bbox"]
                        if bx1 <= cursor_pos[0] <= bx2 and by1 <= cursor_pos[1] <= by2:
                            hovered_ar_btn = ab
                            break

            if hovered_toolbar_btn is not None and held_item is None and not is_pinching:
                cursor_state = "DWELL"
                t_prog, t_trig = toolbar_dwell_timer.update(cursor_pos, hovered_toolbar_btn["id"])
                dwell_progress = t_prog
                if t_trig:
                    trigger_toolbar_action(hovered_toolbar_btn["id"], base_bg)
                    toolbar_dwell_timer.reset()
                ar_cal_dwell_timer.reset()
            elif hovered_ar_btn is not None and held_item is None and not is_pinching:
                cursor_state = "DWELL"
                a_prog, a_trig = ar_cal_dwell_timer.update(cursor_pos, hovered_ar_btn["id"])
                dwell_progress = a_prog
                if a_trig:
                    trigger_toolbar_action(hovered_ar_btn["id"], base_bg)
                    ar_cal_dwell_timer.reset()
                toolbar_dwell_timer.reset()
            else:
                toolbar_dwell_timer.reset()
                ar_cal_dwell_timer.reset()

            # Drag-and-Drop Release
            if pinch_released and held_item is not None and not is_scaling_active_or_cooldown:
                if grabbed_via_pinch and (time.time() - grabbed_at_time >= 0.35):
                    release_held_item(allow_trash=True, cursor_pt=cursor_pos)
                else:
                    grabbed_via_pinch = False

            # 1. Check Drawer Open/Close Gesture
            if left_hand is None and held_item is None:
                drawer.update_gesture(primary_hand, fingers)

            # 2. Update Drawer Horizontal Scroll
            drawer.update_scroll(cursor_pos)

            # 3. DRAWER CARD DWELL-TIME SELECTION (2.0s Hover required to spawn)
            if drawer.is_open and held_item is None:
                hovered_card = drawer.get_hovered_card(cursor_pos)
                if hovered_card:
                    cursor_state = "DWELL"
                    c_prog, c_trig = card_dwell_timer.update(cursor_pos, hovered_card["name"])
                    dwell_progress = c_prog
                    current_mode = f"MOBİLYA SEÇİLİYOR (%{int(c_prog * 100)})"

                    if c_trig:
                        history.push_undo(scene_items, room=room)
                        spawn_pos = room.clamp_position(
                            cursor_pos[0], cursor_pos[1], top_down_mode=top_down_mode, w=w, h=h,
                            ar_camera_mode=ar_camera_mode
                        )
                        new_item = FurnitureItem(
                            hovered_card["name"],
                            hovered_card["obj_path"],
                            initial_pos=spawn_pos,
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
                        status_message = f"ALINDI: {new_item.name} - Bırakmak için çimdik yapın (veya SPACE)."
                        status_type = "HOLDING"
                        status_timer = time.time()
                else:
                    card_dwell_timer.reset()

            # 4. INTERACTION & PINCH LOGIC
            if pinch_clicked and not is_scaling_active_or_cooldown:

                if hovered_toolbar_btn is not None and held_item is None:
                    trigger_toolbar_action(hovered_toolbar_btn["id"], base_bg)
                    toolbar_dwell_timer.reset()

                elif hovered_ar_btn is not None and held_item is None:
                    trigger_toolbar_action(hovered_ar_btn["id"], base_bg)
                    ar_cal_dwell_timer.reset()

                elif drawer.check_tab_click(cursor_pos):
                    drawer.toggle()
                    status_message = "Çekmece Açıldı" if drawer.is_open else "Çekmece Kapatıldı"
                    status_type = "INFO"
                    status_timer = time.time()

                elif drawer.is_open:
                    clicked_cat = drawer.check_category_click(cursor_pos)
                    if clicked_cat == "PAGE_PREV":
                        drawer.page_prev()
                    elif clicked_cat == "PAGE_NEXT":
                        drawer.page_next()
                    elif clicked_cat:
                        drawer.set_category(clicked_cat)
                        status_message = f"Kategori Değişti: {clicked_cat} ({len(drawer.filtered_items)} Eşya)"
                        status_type = "INFO"
                        status_timer = time.time()

                elif held_item is not None:
                    release_held_item(allow_trash=True, cursor_pt=cursor_pos)

                elif held_item is None and not drawer.is_open:
                    clicked_menu_btn = None
                    if menu_open and active_menu_item and active_menu_item in scene_items:
                        for btn in active_menu_buttons:
                            bx1, by1, bx2, by2 = btn["bbox"]
                            if bx1 <= cursor_pos[0] <= bx2 and by1 <= cursor_pos[1] <= by2:
                                clicked_menu_btn = btn
                                break

                    if clicked_menu_btn is not None:
                        apply_palette_button(clicked_menu_btn, cursor_pt=cursor_pos)
                    else:
                        clicked_item = None
                        for it in reversed(sort_scene_for_depth(scene_items)):
                            if it.contains_point(cursor_pos):
                                clicked_item = it
                                break

                        if clicked_item:
                            if clicked_item.is_locked:
                                active_menu_item = clicked_item
                                status_message = f"KİLİTLİ: {clicked_item.name} kilitli (Üzerinde bekleyip kilidi açabilirsiniz)."
                                status_type = "WARNING"
                                status_timer = time.time()
                                clicked_item = None

                        if clicked_item:
                            if clicked_item in dropped_cooldowns:
                                elapsed_drop = time.time() - dropped_cooldowns[clicked_item]
                                if elapsed_drop < 2.0:
                                    rem = round(2.0 - elapsed_drop, 1)
                                    status_message = f"KORUMA: {clicked_item.name} henüz bırakıldı ({rem}sn bekleyin)"
                                    status_type = "WARNING"
                                    status_timer = time.time()
                                    clicked_item = None

                            if clicked_item:
                                history.push_undo(scene_items, room=room)
                                held_item = clicked_item
                                grabbed_at_time = time.time()
                                grabbed_via_pinch = True
                                offset_x = clicked_item.pos[0] - cursor_pos[0]
                                offset_y = clicked_item.pos[1] - cursor_pos[1]
                                status_message = f"SAĞ EL TUTUYOR: {clicked_item.name} | SOL EL çimdikle Boyut & 360° Yön ayarlayın."
                                status_type = "HOLDING"
                                status_timer = time.time()
                                menu_open = False
                                active_menu_item = clicked_item
                                item_dwell_timer.reset()

            # 5. UPDATE HELD ITEM POSITION + SMART MAGNETIC ALIGNMENT GUIDES
            if held_item is not None:
                if not is_scaling_mode:
                    if trash_can.contains_point(cursor_pos):
                        # Bypass room wall clamping when hovering over the Top-Center Delete Capsule!
                        held_item.pos[0] = float(cursor_pos[0])
                        held_item.pos[1] = float(cursor_pos[1])
                        active_guides = []
                        del_prog, del_trig = trash_dwell_timer.update(cursor_pos, "TRASH_DROP")
                        dwell_progress = del_prog
                        current_mode = f"SİLİNİYOR: {held_item.name} (%{int(del_prog * 100)})"
                        if del_trig:
                            release_held_item(allow_trash=True, cursor_pt=cursor_pos)
                    else:
                        trash_dwell_timer.reset()
                        raw_x = cursor_pos[0] + offset_x
                        raw_y = cursor_pos[1] + offset_y
                        snapped_x, snapped_y, active_guides = compute_smart_alignment(
                            raw_x, raw_y, held_item, scene_items, w, h,
                            top_down_mode=top_down_mode, room=room, ar_camera_mode=ar_camera_mode
                        )
                        held_item.pos[0] = snapped_x
                        held_item.pos[1] = snapped_y
                        current_mode = f"TAŞIYOR: {held_item.name}"
                else:
                    trash_dwell_timer.reset()
                    current_mode = f"İKİ EL ÖLÇEK & 360° DÖNDÜRME ({held_item.name})"
                if held_item is not None:
                    cursor_state = "HOLDING"
                item_dwell_timer.reset()

            # 6. HOVER & DWELL-TIME MENU INTERACTION
            elif not is_pinching and not drawer.is_open and hovered_toolbar_btn is None and hovered_ar_btn is None:
                if menu_open and active_menu_item and active_menu_item in scene_items:
                    current_mode = f"AYAR MENÜSÜ ({active_menu_item.name})"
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
                            apply_palette_button(hovered_btn, cursor_pt=cursor_pos)
                    else:
                        menu_dwell_timer.reset()
                        cursor_state = "HOVER"

                else:
                    hovered_scene_item = None
                    for it in reversed(sort_scene_for_depth(scene_items)):
                        if it.contains_point(cursor_pos):
                            hovered_scene_item = it
                            break

                    if hovered_scene_item:
                        if not is_scaling_mode:
                            active_menu_item = hovered_scene_item
                        cursor_state = "DWELL"
                        current_mode = f"EŞYA ÜZERİNDE BEKLEME ({hovered_scene_item.name})"
                        prog, triggered = item_dwell_timer.update(cursor_pos, hovered_scene_item.name)
                        dwell_progress = prog

                        if triggered:
                            menu_open = True
                            active_menu_item = hovered_scene_item
                            status_message = f"Ayar Menüsü: {hovered_scene_item.name} (Renk, 45° Döndür, +Kopyala)"
                            status_type = "INFO"
                            status_timer = time.time()
                            item_dwell_timer.reset()
                    else:
                        item_dwell_timer.reset()
                        cursor_state = "DEFAULT"
                        current_mode = "CANLI AR AKTİF" if ar_camera_mode else ("2B KAT PLANI AKTİF" if top_down_mode else "3B STÜDYO AKTİF")

            elif is_pinching and held_item is None:
                cursor_state = "GRAB"

        else:
            was_pinching_prev = False
            item_dwell_timer.reset()
            card_dwell_timer.reset()
            menu_dwell_timer.reset()
            toolbar_dwell_timer.reset()
            ar_cal_dwell_timer.reset()
            trash_dwell_timer.reset()

        if status_type in ["SUCCESS", "WARNING"] and time.time() - status_timer > 3.5:
            status_message = "SAĞ EL: İmleç/Tut/Taşı | SOL EL (Çimdik): Yukarı/Aşağı Boyut, Sağa/Sola 360° Yön"
            status_type = "INFO"

        # Update Tabletop Elevation Stacking & Collision Detection
        update_scene_physics(scene_items)

        # -------------------------------------------------------------
        # RENDERING PIPELINE (Bottom to Top)
        # -------------------------------------------------------------

        # 0. Render Smart Alignment Laser Guides on floor
        if active_guides:
            UIOverlay.draw_alignment_guides(display_frame, active_guides)

        # 1. Render all placed 3D Furniture Items in multi-layer depth order
        active_pitch = room.ar_pitch if ar_camera_mode else 16.0
        sorted_scene = sort_scene_for_depth(scene_items)
        for it in sorted_scene:
            it.is_grabbed = (held_item == it) or (is_scaling_mode and target_scale_item == it)
            it.render(
                display_frame,
                top_down_mode=top_down_mode,
                target_pitch=active_pitch,
                room_yaw=room.camera_yaw,
                show_lock_badge=(it == hovered_scene_item or it == active_menu_item),
            )

        # 2. Render Customization Menu if open
        if menu_open and active_menu_item and active_menu_item in scene_items:
            active_menu_buttons = UIOverlay.draw_palette_menu(
                display_frame, active_menu_item.pos, is_locked=active_menu_item.is_locked
            )

        # 3. Render Trash Can
        is_trash_hovered = trash_can.contains_point(cursor_pos) if (held_item is not None) else False
        trash_can.draw(display_frame, is_holding=(held_item is not None), is_hovered=is_trash_hovered)

        # 4. Render Slide-up Furniture Drawer
        drawer.draw(display_frame, cursor_pos=cursor_pos)

        # 4.5. Render Dedicated Left-Hand Scale (Up/Down) & 360° Rotation (Left/Right) HUD
        if left_ctrl_pt is not None and target_scale_item is not None and not drawer.is_open:
            UIOverlay.draw_left_hand_controller(
                display_frame,
                left_ctrl_pt,
                is_active=is_scaling_mode,
                item_pos=target_scale_item.pos,
                scale_val=target_scale_item.scale,
                rot_y=target_scale_item.rotation_y,
                item_name=target_scale_item.name
            )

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
            can_redo=(len(history.redo_stack) > 0),
            room=room,
            ar_camera_mode=ar_camera_mode,
            active_slot=history.active_slot,
            show_pip_camera=show_pip_camera,
        )

        if ar_camera_mode and not drawer.is_open:
            ar_cal_buttons, _ = UIOverlay.draw_ar_calibration_bar(display_frame, room, cursor_pos=cursor_pos)
        else:
            ar_cal_buttons = []

        UIOverlay.draw_room_summary_badge(display_frame, scene_items, room, drawer_open=drawer.is_open)

        # 7. Render PIP Camera Monitor in Corner
        if show_pip_camera and not ar_camera_mode:
            pip_view = raw_frame.copy()
            tracker.draw_landmarks(pip_view)
            UIOverlay.draw_pip_camera(display_frame, pip_view, pos=(w - 195, 52), size=(180, 115))
        elif ar_camera_mode and show_pip_camera:
            tracker.draw_landmarks(display_frame)

        # 8. Render Dynamic Morphing Air Mouse Cursor ON TOP of everything
        if cursor_pos is not None:
            holding_name = held_item.name if held_item is not None else None
            cursor.draw(display_frame, state=cursor_state, progress=dwell_progress, holding_item_name=holding_name)

        cv2.imshow("InteriorAR Studio - Air Mouse", display_frame)

        # Keyboard event handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("[INFO] Uygulamadan çıkılıyor.")
            break
        elif key == ord('1'):
            trigger_toolbar_action("preset_salon", base_bg)
        elif key == ord('2'):
            trigger_toolbar_action("preset_ofis", base_bg)
        elif key == ord('3'):
            trigger_toolbar_action("preset_yatak", base_bg)
        elif key == ord('0'):
            trigger_toolbar_action("clear_room", base_bg)
        elif key in (ord('p'), ord('P')):
            trigger_toolbar_action("view_toggle", base_bg)
        elif key in (ord('a'), ord('A')):
            trigger_toolbar_action("ar_toggle", base_bg)
        elif key in (ord('o'), ord('O')):
            trigger_toolbar_action("room_floor", base_bg)
        elif key in (ord('u'), ord('U')):
            trigger_toolbar_action("room_wall", base_bg)
        elif key in (ord('b'), ord('B')):
            trigger_toolbar_action("room_size", base_bg)
        elif key in (ord('g'), ord('G')):
            trigger_toolbar_action("rotate_room", base_bg)
        elif key in (ord('z'), ord('Z')):
            trigger_toolbar_action("undo", base_bg)
        elif key in (ord('y'), ord('Y')):
            trigger_toolbar_action("redo", base_bg)
        elif key in (ord('s'), ord('S')):
            trigger_toolbar_action("save", base_bg)
        elif key in (ord('l'), ord('L')):
            trigger_toolbar_action("load", base_bg)
        elif key == 9:  # TAB key -> cycle Save/Load Slot 1..3
            new_slot = history.cycle_slot()
            status_message = f"KAYIT YUVASI DEĞİŞTİ: Slot {new_slot} aktif (S: Kaydet, L: Yükle)"
            status_type = "INFO"
            status_timer = time.time()
        elif key in (ord('f'), ord('F')):
            trigger_toolbar_action("snapshot", base_bg)
        elif key == ord(','):
            if drawer.is_open:
                drawer.page_prev()
        elif key == ord('.'):
            if drawer.is_open:
                drawer.page_next()
        elif key == ord('['):
            if ar_camera_mode:
                adjust_ar_calibration_preserving_items(d_pitch=-2.0, w=w, h=h)
            elif drawer.is_open:
                drawer.page_prev()
        elif key == ord(']'):
            if ar_camera_mode:
                adjust_ar_calibration_preserving_items(d_pitch=2.0, w=w, h=h)
            elif drawer.is_open:
                drawer.page_next()
        elif key in (ord('w'), ord('W')):
            if ar_camera_mode:
                adjust_ar_calibration_preserving_items(d_cy=-12.0, w=w, h=h)
        elif key in (ord('n'), ord('N')):
            if ar_camera_mode:
                adjust_ar_calibration_preserving_items(d_cy=12.0, w=w, h=h)
        elif key in (ord('k'), ord('K')):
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
                status_message = f"KOPYALANDI: {cloned.name} çoğaltıldı - Bırakmak için çimdik yapın (veya SPACE)."
                status_type = "HOLDING"
                status_timer = time.time()
        elif key in (ord('d'), ord('D')):
            drawer.toggle()
        elif key in (ord('v'), ord('V')):
            show_pip_camera = not show_pip_camera
        elif key in (ord('r'), ord('R')):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items, room=room)
                target_it.update_transform(delta_rot=45)
        elif key in (ord('+'), ord('=')):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items, room=room)
                target_it.update_transform(delta_scale=20)
        elif key in (ord('-'), ord('_')):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items, room=room)
                target_it.update_transform(delta_scale=-20)
        elif key in (ord('c'), ord('C')):
            target_it = held_item if held_item else active_menu_item
            if target_it:
                history.push_undo(scene_items, room=room)
                color_choices = [p["bgr"] for p in UIOverlay.PALETTE if "action" not in p]
                if target_it.custom_color in color_choices:
                    curr_c_idx = color_choices.index(target_it.custom_color)
                    target_it.custom_color = color_choices[(curr_c_idx + 1) % len(color_choices)]
                else:
                    target_it.custom_color = color_choices[0]
        elif key == 32:  # SPACE key
            if is_scaling_mode:
                finish_left_hand_scaling(restore_secs=0.20)
            release_held_item(allow_trash=True, cursor_pt=cursor_pos)
        elif key in (8, 127, ord('x'), ord('X')):  # Backspace, Delete, or X key -> Delete held or active item
            trigger_toolbar_action("delete_item", base_bg)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
