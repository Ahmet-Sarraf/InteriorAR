"""Mobilya, oda merkezi ve duvar hizalama kuralları."""

import math
import numpy as np

# 3B stüdyo uzayındaki 4 dik (ortogonal) oda duvarı açısı:
ROOM_WALL_ANGLES = (35.0, 125.0, 215.0, 305.0)
# Arka duvara doğru itildiğinde otomatik duvar montajına geçebilen masaüstü eşya türleri
AUTO_WALL_MOUNT_KEYWORDS = ("television", "computerscreen", "speaker")


def get_nearest_wall_angle(curr_angle):
    """Mevcut açıya en yakın ortogonal duvar açısını (35°, 125°, 215°, 305°) bulur."""
    best_angle = float(curr_angle)
    best_dist = 999.0
    # 0.5° küçük kaydırma tam ortadaki (45°) açılarda tutarlı yuvarlama sağlar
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


def compute_smart_alignment(raw_x, raw_y, held_item, scene_items, w, h, room=None):
    """
    Yakındaki eşyalara göre mıknatıslı hizalama lazerlerini hesaplar ve
    duvara yaklaşan eşyaları en yakın duvar açısına otomatik düzeltir.
    """
    ground_off = held_item.get_ground_offset_y(pitch_deg=16.0) if held_item is not None else 0.0

    # 1. Öncelik: Duvar eşyaları ve duvara itilen TV/hoparlörlerin duvar yüzeyine montajı
    mounted = _align_wall_item(raw_x, raw_y, held_item, room, ground_off, w, h)
    if mounted is not None:
        return mounted

    # 2. Öncelik: Masaüstü eşyaların destek yüzeyi (masa/sehpa/tezgah) üstüne oturtulması
    on_surface = _align_tabletop_on_surface(raw_x, raw_y, held_item, scene_items)
    if on_surface is not None:
        return on_surface

    # 3. Öncelik: Zemin eşyalarının oda sınırlarına kırpılması, komşu/duvar/merkez mıknatıslı hizalaması
    margin_u, margin_v = get_item_wall_margins_uv(held_item, room)
    if room is not None:
        raw_x, raw_y = room.clamp_position(
            raw_x, raw_y, w=w, h=h, ground_offset_y=ground_off, margin_u=margin_u, margin_v=margin_v
        )

    snap_thresh = 3.5
    snapped_x, snapped_y, snap_target_x, snap_target_y = _snap_to_neighbors(
        raw_x, raw_y, held_item, scene_items, snap_thresh
    )
    guides = []
    if room is not None and held_item is not None and not held_item.is_floor_item:
        snapped_x, snapped_y, u, v, margin_u, margin_v = _snap_to_room_walls(
            snapped_x, snapped_y, held_item, room, ground_off, margin_u, margin_v, guides, w, h
        )
        _add_distance_guides(room, u, v, margin_u, margin_v, held_item, scene_items, guides, w, h)

    return _snap_to_room_center(
        snapped_x, snapped_y, snap_target_x, snap_target_y, snap_thresh, guides, room, w, h
    )


def _align_wall_item(raw_x, raw_y, held_item, room, ground_off, w, h):
    """Duvar eşyalarını ve arka duvara itilen uyumlu eşyaları (TV/monitör/hoparlör) duvara hizalar."""
    if (
        held_item is not None
        and room is not None
        and not held_item.is_floor_item
        and not held_item.is_ceiling_item
    ):
        if held_item.is_tabletop_item and not held_item._default_wall_item:
            can_auto_mount = any(k in held_item.asset_id for k in AUTO_WALL_MOUNT_KEYWORDS)
            if can_auto_mount or getattr(held_item, "_auto_wall_mounted", False):
                u_raw, v_raw = room.screen_to_room_uv(raw_x, raw_y + ground_off, w=w, h=h)
                bx, bz = room.get_back_wall_signs()
                wall_push = max(-bx * u_raw, -bz * v_raw)
                # Histerezis (0.62 giriş / 0.48 çıkış) duvar sınırında sürekli mod geçişi titremesini önler
                if can_auto_mount and wall_push > 0.62:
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
            )
            held_item.elevation_px = elev
            held_item.rotation_y = w_rot
            guides = [{
                "type": "wall_3d",
                "from": g1,
                "to": g2,
                "is_center": True,
                "label": f"{w_lbl} | Yükseklik: {h_cm} cm",
            }]
            return wx, wy, guides
    return None


def _align_tabletop_on_surface(vis_x, vis_y, held_item, scene_items):
    """
    Masaüstü eşyaları (kitap, laptop, lamba, kahve makinesi, TV, yastık vb.) imlecin ekrandaki
    görsel konumuna göre doğrudan masa/sehpa/tezgah/yatak üst yüzeyine sıfır havada kalmayla oturtur.
    """
    if held_item is None or not held_item.is_tabletop_item or held_item.is_wall_item:
        return None

    it_ground_off = held_item.get_ground_offset_y(pitch_deg=16.0)
    best_surf = None
    best_dist = float("inf")

    for surf in scene_items:
        if surf is held_item or not getattr(surf, "is_surface_provider", False):
            continue
        tx1, ty1, tx2, ty2 = surf.get_top_surface_rect(pitch_deg=16.0)
        if (tx1 - 18.0 <= vis_x <= tx2 + 18.0) and (ty1 - it_ground_off - 16.0 <= vis_y <= ty2 + 16.0):
            tcx = 0.5 * (tx1 + tx2)
            tcy = 0.5 * (ty1 + ty2)
            dist = math.hypot(float(vis_x) - tcx, (float(vis_y) + 0.4 * it_ground_off) - tcy)
            if dist < best_dist:
                best_dist = dist
                best_surf = surf

    if best_surf is None:
        held_item.elevation_px = 0.0
        return None

    tx1, ty1, tx2, ty2 = best_surf.get_top_surface_rect(pitch_deg=16.0)
    surf_h = best_surf.get_surface_height_px(pitch_deg=16.0)
    tcx = 0.5 * (tx1 + tx2)
    tcy = 0.5 * (ty1 + ty2)

    # Eşyanın alt temas noktasını üst tablanın iç sınırları içinde tut ve merkezde hafifçe mıknatısla
    in_pad_x = min(12.0, 0.14 * max(1.0, tx2 - tx1))
    in_pad_y = min(3.5, 0.14 * max(1.0, ty2 - ty1))
    contact_x = max(tx1 + in_pad_x, min(tx2 - in_pad_x, float(vis_x)))
    contact_y = max(ty1 + in_pad_y, min(ty2 - in_pad_y, float(vis_y) + 0.35 * it_ground_off))

    if abs(contact_x - tcx) <= 3.5:
        contact_x = tcx
    if abs(contact_y - tcy) <= 3.5:
        contact_y = tcy

    # Görsel merkezden yükseltmeyi geri çıkararak zemin referanslı pos_y koordinatını hesapla
    held_item.elevation_px = surf_h
    pos_x = contact_x
    pos_y = contact_y - it_ground_off + surf_h
    guides = [{
        "type": "ruler",
        "from": (contact_x, contact_y),
        "to": (tcx, tcy),
        "is_wall": False,
        "label": f"{best_surf.name} Üzerinde",
    }]
    return float(pos_x), float(pos_y), guides


def _snap_to_neighbors(raw_x, raw_y, held_item, scene_items, snap_thresh):
    """280px mesafe içindeki komşu mobilyaların X veya Y merkez eksenlerine mıknatıslı hizalama uygular."""
    snapped_x = float(raw_x)
    snapped_y = float(raw_y)
    best_dx = snap_thresh + 1.0
    best_dy = snap_thresh + 1.0
    snap_target_x = None
    snap_target_y = None

    for other in scene_items:
        if other is held_item or other.is_floor_item or (other.is_tabletop_item and other.elevation_px > 5.0):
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
    return snapped_x, snapped_y, snap_target_x, snap_target_y


def _snap_to_room_walls(snapped_x, snapped_y, held_item, room, ground_off, margin_u, margin_v, guides, w, h):
    """Oda duvarlarına yaklaşan eşyayı en yakın ortogonal duvar açısına yumuşakça çevirir ve duvar kılavuzu ekler."""
    u, v = room.screen_to_room_uv(snapped_x, snapped_y + ground_off, w=w, h=h)
    wall_v_lim = 0.49 - margin_v
    wall_u_lim = 0.49 - margin_u

    near_v_neg = (v <= -wall_v_lim + 0.055)
    near_v_pos = (v >= wall_v_lim - 0.055)
    near_u_pos = (u >= wall_u_lim - 0.055)
    near_u_neg = (u <= -wall_u_lim + 0.055)

    if (near_v_neg or near_v_pos or near_u_pos or near_u_neg) and not held_item.is_tabletop_item:
        target_rot = get_nearest_wall_angle(held_item.rotation_y)
        rot_diff = ((target_rot - held_item.rotation_y + 180.0) % 360.0) - 180.0
        # Ani sıçramayı önlemek için hedef açıya kademeli (%26/kare) yakınsama uygulanır
        if abs(rot_diff) <= 2.0:
            held_item.rotation_y = target_rot
        else:
            held_item.rotation_y = (held_item.rotation_y + 0.26 * rot_diff) % 360.0

        margin_u, margin_v = get_item_wall_margins_uv(held_item, room)
        snapped_x, snapped_y = room.clamp_position(
            snapped_x, snapped_y, w=w, h=h, ground_offset_y=ground_off, margin_u=margin_u, margin_v=margin_v
        )
        u, v = room.screen_to_room_uv(snapped_x, snapped_y + ground_off, w=w, h=h)

        if near_v_neg or near_v_pos:
            orient_lbl = "YATAY" if int(round(target_rot)) in (125, 305) else "DİKEY"
            w_lbl = "PENCERE DUVARI" if near_v_neg else "ÖN DUVAR"
            p1 = room.room_uv_to_screen(-0.44, v, w=w, h=h)
            p2 = room.room_uv_to_screen(0.44, v, w=w, h=h)
            guides.append({
                "type": "wall_3d", "from": p1, "to": p2, "is_center": True,
                "label": f"{w_lbl} ({orient_lbl} HİZALI)",
            })

        if near_u_pos or near_u_neg:
            orient_lbl = "YATAY" if int(round(target_rot)) in (35, 215) else "DİKEY"
            w_lbl = "KAPI DUVARI" if near_u_pos else "YAN DUVAR"
            p1 = room.room_uv_to_screen(u, -0.44, w=w, h=h)
            p2 = room.room_uv_to_screen(u, 0.44, w=w, h=h)
            guides.append({
                "type": "wall_3d", "from": p1, "to": p2, "is_center": True,
                "label": f"{w_lbl} ({orient_lbl} HİZALI)",
            })
    return snapped_x, snapped_y, u, v, margin_u, margin_v


def _add_distance_guides(room, u, v, margin_u, margin_v, held_item, scene_items, guides, w, h):
    """Taşınan eşyanın en yakın duvara ve en yakın komşu mobilyaya olan mesafesini (cm) cetvel kılavuzu olarak ekler."""
    g_pt = room.room_uv_to_screen(u, v, w=w, h=h)
    dists = room.get_nearest_wall_distances_cm(u, v, margin_u=margin_u, margin_v=margin_v)
    wall_candidates = [
        (dists["u_neg_cm"], (-0.49, v)),
        (dists["u_pos_cm"], (0.49, v)),
        (dists["v_neg_cm"], (u, -0.49)),
        (dists["v_pos_cm"], (u, 0.49)),
    ]
    min_w_cm, (wu, wv) = min(wall_candidates, key=lambda x: x[0])
    if 4 <= min_w_cm <= 190:
        w_pt = room.room_uv_to_screen(wu, wv, w=w, h=h)
        guides.append({
            "type": "ruler", "from": g_pt, "to": w_pt, "is_wall": True,
            "label": f"Duvar: {min_w_cm} cm",
        })

    sz = room.current_size
    best_nb = None
    best_nb_cm = 220
    for other in scene_items:
        if other is held_item or other.is_floor_item or other.is_tabletop_item:
            continue
        o_off = other.get_ground_offset_y(pitch_deg=16.0)
        ou, ov = room.screen_to_room_uv(other.pos[0], other.pos[1] + o_off, w=w, h=h)
        du_cm = (u - ou) * float(sz["w_m"]) * 100.0
        dv_cm = (v - ov) * float(sz["d_m"]) * 100.0
        dist_cm = int(round(math.hypot(du_cm, dv_cm)))
        if 10 <= dist_cm < best_nb_cm:
            best_nb_cm = dist_cm
            best_nb = room.room_uv_to_screen(ou, ov, w=w, h=h)
    if best_nb is not None:
        guides.append({
            "type": "ruler", "from": g_pt, "to": best_nb, "is_wall": False,
            "label": f"{best_nb_cm} cm",
        })


def _snap_to_room_center(snapped_x, snapped_y, snap_target_x, snap_target_y, snap_thresh, guides, room, w, h):
    """Komşu hizalaması yoksa eşyayı oda merkez eksenlerine mıknatısla ve dikey/yatay lazer kılavuzlarını ekle."""
    center_x, center_y = float(w // 2), float(int(h * 0.68))
    if room is not None:
        center_x, center_y = room.room_uv_to_screen(0.0, 0.0, w=w, h=h)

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
            "is_center": is_c, "label": lbl,
        })

    if snap_target_y is not None:
        tx, ty, lbl, is_c = snap_target_y
        guides.append({
            "type": "horizontal", "coord": ty, "from": (tx, ty), "to": (snapped_x, snapped_y),
            "is_center": is_c, "label": lbl,
        })

    return snapped_x, snapped_y, guides
