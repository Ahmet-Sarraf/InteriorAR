"""Sol el dönüşümleri, sahne çarpışmaları ve yüzey yükseltmesi."""

import math
from src.alignment import (
    ROOM_WALL_ANGLES as ROOM_WALL_ANGLES,
    compute_smart_alignment as compute_smart_alignment,
    get_item_wall_margins_uv as get_item_wall_margins_uv,
    get_nearest_wall_angle,
)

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
