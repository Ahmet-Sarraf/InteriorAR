"""
Sahne Fiziği ve Akıllı Hizalama Modülü
Mobilya ve duvarlarla mıknatıslı lazer hizalamayı, 3B duvara asma projeksiyonunu,
sol el eksen kilitlemeyi, masaüstü yükseltmeyi ve çarpışma/kapı-pencere engel kontrolünü yönetir.
"""

import math
import numpy as np

# 3B stüdyo uzayındaki 4 dik (ortogonal) oda duvarı açısı:
# 215° (Sırtı sol duvara / Sağ duvara paralel)
# 125° (Sol duvara paralel / Sırtı sağ duvara)
# 305° (Sol duvara ters paralel / Sağ duvara dönük)
#  35° (Sol duvara dönük / Sağ duvara ters paralel)
ROOM_WALL_ANGLES = (35.0, 125.0, 215.0, 305.0)


def get_nearest_wall_angle(curr_angle):
    """Mevcut açıya en yakın ortogonal duvar açısını (35°, 125°, 215°, 305°) bulur."""
    best_angle = float(curr_angle)
    best_dist = 999.0
    probe = (float(curr_angle) + 0.5) % 360.0
    for wa in ROOM_WALL_ANGLES:
        diff = ((wa - probe + 180.0) % 360.0) - 180.0
        if abs(diff) < best_dist:
            best_dist = abs(diff)
            best_angle = wa
    return best_angle


def get_item_wall_margins_uv(item, room):
    """Eşyanın yönüne bağlı normalize (margin_u, margin_v) duvar paylarını hesaplar."""
    if item is None or room is None or not hasattr(item.model, "dimensions"):
        return 0.05, 0.05
    dx, _, dz = item.model.dimensions
    rel_rad = np.radians(float(item.rotation_y) - 215.0)
    cos_r = abs(float(np.cos(rel_rad)))
    sin_r = abs(float(np.sin(rel_rad)))

    ext_x_px = 0.42 * item.scale * (dx * cos_r + dz * sin_r)
    ext_z_px = 0.42 * item.scale * (dx * sin_r + dz * cos_r)

    sz = room.current_size
    room_w_px = float(sz["w"]) * float(sz["scale"])
    room_d_px = float(sz["d"]) * float(sz["scale"])

    min_m = 0.015 if (item.is_tabletop_item or item.is_wall_item) else 0.03
    margin_u = max(min_m, min(0.14, ext_x_px / max(1.0, room_w_px)))
    margin_v = max(min_m, min(0.14, ext_z_px / max(1.0, room_d_px)))
    return margin_u, margin_v


def compute_smart_alignment(
    raw_x, raw_y, held_item, scene_items, w, h, top_down_mode=False, room=None, ar_camera_mode=False
):
    """
    Yakındaki eşyalara göre mıknatıslı hizalama lazerlerini hesaplar ve
    duvara yaklaşan eşyaları en yakın duvar açısına otomatik düzeltir.
    """
    pitch_deg = room.ar_pitch if (ar_camera_mode and room is not None) else 16.0
    ground_off = (
        held_item.get_ground_offset_y(top_down_mode=top_down_mode, pitch_deg=pitch_deg)
        if held_item is not None else 0.0
    )

    # 0. 3B Duvara Asma Projeksiyonu
    if (
        held_item is not None
        and room is not None
        and not top_down_mode
        and not held_item.is_floor_item
        and not held_item.is_ceiling_item
    ):
        if held_item.is_tabletop_item and not held_item._default_wall_item:
            u_raw, v_raw = room.screen_to_room_uv(
                raw_x, raw_y + ground_off, top_down_mode=False, w=w, h=h, ar_camera_mode=ar_camera_mode
            )
            bx, bz = room.get_back_wall_signs()
            wall_push = max(-bx * u_raw, -bz * v_raw)
            if wall_push > 0.56:
                held_item.is_wall_item = True
                held_item._auto_wall_mounted = True
            elif getattr(held_item, "_auto_wall_mounted", False) and wall_push <= 0.48:
                held_item.is_wall_item = False
                held_item._auto_wall_mounted = False
                held_item.elevation_px = 0.0

        if held_item.is_wall_item:
            dims = getattr(held_item.model, "dimensions", (0.6, 0.6, 0.3))
            wx, wy, elev, w_rot, w_lbl, g1, g2, h_cm = room.screen_to_wall_mount(
                raw_x, raw_y,
                ground_offset_y=ground_off,
                item_scale=held_item.scale,
                item_dims=dims,
                w=w, h=h,
                ar_camera_mode=ar_camera_mode,
            )
            held_item.elevation_px = elev
            held_item.rotation_y = w_rot
            guides = [{
                "type": "wall_3d",
                "from": g1,
                "to": g2,
                "is_center": True,
                "label": f"{w_lbl} | Yükseklik: {h_cm} cm"
            }]
            return wx, wy, guides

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

    # 1. Yakındaki halı olmayan mobilyalarla X/Y hizalamasını denetle
    best_dx = snap_thresh + 1.0
    best_dy = snap_thresh + 1.0
    snap_target_x = None
    snap_target_y = None

    for other in scene_items:
        if other is held_item or other.is_floor_item:
            continue
        ox, oy = float(other.pos[0]), float(other.pos[1])
        if float(np.hypot(raw_x - ox, raw_y - oy)) > 280.0:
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

    # 2. 4 duvar için akıllı açı düzeltme ve canlı santimetre lazer cetveli
    if room is not None and held_item is not None and not held_item.is_floor_item:
        u, v = room.screen_to_room_uv(
            snapped_x, snapped_y + ground_off, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode
        )
        wall_v_lim = 0.49 - margin_v
        wall_u_lim = 0.49 - margin_u

        near_v_neg = (v <= -wall_v_lim + 0.055)
        near_v_pos = (v >= wall_v_lim - 0.055)
        near_u_pos = (u >= wall_u_lim - 0.055)
        near_u_neg = (u <= -wall_u_lim + 0.055)

        if (near_v_neg or near_v_pos or near_u_pos or near_u_neg) and not held_item.is_tabletop_item:
            target_rot = get_nearest_wall_angle(held_item.rotation_y)
            rot_diff = ((target_rot - held_item.rotation_y + 180.0) % 360.0) - 180.0
            if abs(rot_diff) <= 2.5:
                held_item.rotation_y = target_rot
            else:
                held_item.rotation_y = (held_item.rotation_y + 0.42 * rot_diff) % 360.0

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

        # 2.5 En yakın duvar ve en yakın mobilya için canlı metrik cetvel
        g_pt = room.room_uv_to_screen(u, v, top_down_mode=top_down_mode, w=w, h=h, ar_camera_mode=ar_camera_mode)
        dists = room.get_nearest_wall_distances_cm(u, v, margin_u=margin_u, margin_v=margin_v)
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

    # 3. Oda merkez artı işaretiyle hizalamayı denetle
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
            "type": "vertical", "coord": tx, "from": (tx, ty), "to": (snapped_x, snapped_y),
            "is_center": is_c, "label": lbl
        })

    if snap_target_y is not None:
        tx, ty, lbl, is_c = snap_target_y
        guides.append({
            "type": "horizontal", "coord": ty, "from": (tx, ty), "to": (snapped_x, snapped_y),
            "is_center": is_c, "label": lbl
        })

    return snapped_x, snapped_y, guides


def compute_left_hand_anchor_transform(
    total_dx,
    total_dy_up,
    start_scale,
    start_rot,
    active_axis=None,
    deadzone_px=13.0,
    scale_per_px=1.10,
    rot_per_px=0.88,
):
    """
    Çimdik başlangıç çapasına (anchor) göre mutlak yer değiştirmeden yeni ölçek ve açıyı hesaplar.
    Kare hızından ve hareket hızından bağımsızdır; dikey hareketi omuz yay sapmalarına karşı
    1.25x ağırlıkla önceliklendirir ve seçilen ekseni sürükleme boyunca kilitler.
    Dönüş: (yeni_ölçek, yeni_açı, aktif_eksen).
    """
    dx = float(total_dx)
    dy = float(total_dy_up)
    adx, ady = abs(dx), abs(dy)
    dist = math.hypot(dx, dy)

    if active_axis is None:
        if dist < float(deadzone_px):
            return float(start_scale), float(start_rot) % 360.0, None
        # Dikey kadraj daha dar olduğu ve kol kaldırırken hafif yatay sapma oluştuğu için dikey eksene 1.25x tolerans ver
        active_axis = "SCALE" if (ady * 1.25 >= adx) else "ROTATE"
    elif dist < float(deadzone_px) * 1.8:
        # Merkeze çok yakınken kullanıcı yön fikrini net biçimde değiştirdiyse eksen güncellemesine izin ver
        if active_axis == "ROTATE" and ady > float(deadzone_px) and ady > adx * 1.8:
            active_axis = "SCALE"
        elif active_axis == "SCALE" and adx > float(deadzone_px) and adx > ady * 2.0:
            active_axis = "ROTATE"

    if active_axis == "SCALE":
        eff_dy = math.copysign(max(0.0, ady - float(deadzone_px) * 0.8), dy)
        new_scale = max(45.0, min(350.0, float(start_scale) + eff_dy * float(scale_per_px)))
        return new_scale, float(start_rot) % 360.0, active_axis

    eff_dx = math.copysign(max(0.0, adx - float(deadzone_px) * 0.8), dx)
    raw_rot = (float(start_rot) + eff_dx * float(rot_per_px)) % 360.0
    # Duvar açılarına (35°, 125°, 215°, 305°) yaklaşıldığında yumuşak mıknatıslı hizalama
    for cardinal in ROOM_WALL_ANGLES:
        diff = ((raw_rot - cardinal + 180.0) % 360.0) - 180.0
        if abs(diff) <= 4.5:
            raw_rot = cardinal
            break
    return float(start_scale), raw_rot, active_axis


def step_left_hand_transform(dx, dy_up, active_axis, idle_since, now_t):
    """Artımlı sol el hareketleri için eksen kilitli ölçekleme ve döndürme adımı hesaplar."""
    dx_c = max(-28.0, min(28.0, float(dx)))
    dy_c = max(-28.0, min(28.0, float(dy_up)))
    adx, ady = abs(dx_c), abs(dy_c)

    if adx < 0.8 and ady < 0.8:
        if idle_since == 0.0:
            idle_since = now_t
        elif now_t - idle_since >= 0.16:
            active_axis = None
        return 0.0, 0.0, active_axis, idle_since

    idle_since = 0.0
    if active_axis is None:
        if ady >= 1.4 and ady * 1.25 >= adx:
            active_axis = "SCALE"
        elif adx >= 1.4 and adx > ady * 1.25:
            active_axis = "ROTATE"
    elif active_axis == "ROTATE" and ady >= 4.0 and ady > adx * 2.0:
        active_axis = "SCALE"
    elif active_axis == "SCALE" and adx >= 4.5 and adx > ady * 2.2:
        active_axis = "ROTATE"

    delta_rot = (dx_c * 1.05) if (active_axis == "ROTATE" and adx >= 0.8) else 0.0
    delta_scale = (dy_c * 1.35) if (active_axis == "SCALE" and ady >= 0.8) else 0.0
    return delta_scale, delta_rot, active_axis, idle_since


def update_scene_physics(scene_items, room=None, top_down_mode=False, ar_camera_mode=False):
    """Masaüstü yükseltmeyi, zemin çarpışmalarını ve kapı/pencere engellerini günceller."""
    surface_providers = [it for it in scene_items if it.is_surface_provider]

    for it in scene_items:
        it.is_colliding = False
        it.obstruction_warning = (
            room.check_item_architectural_obstruction(it, top_down_mode=top_down_mode, ar_camera_mode=ar_camera_mode)
            if room is not None else None
        )
        if it.is_tabletop_item and not it.is_wall_item:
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
    """Sahne eşyalarını dikey katman ve ekran Y koordinatına göre arkadan öne sıralar."""
    return sorted(scene_items, key=lambda it: (it.render_layer, float(it.pos[1])))
