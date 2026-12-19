"""Sol el dönüşümleri, sahne çarpışmaları ve yüzey yükseltmesi."""

import math
from src.alignment import (
    ROOM_WALL_ANGLES as ROOM_WALL_ANGLES,
    compute_smart_alignment as compute_smart_alignment,
    get_item_wall_margins_uv as get_item_wall_margins_uv,
    get_nearest_wall_angle as get_nearest_wall_angle,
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

    # İlk anlamlı harekette ekseni belirle; ölü bölgenin hemen dışında yanlış ilk seçim varsa düzeltmeye izin ver
    if active_axis is None:
        if dist < float(deadzone_px):
            return float(start_scale), float(start_rot) % 360.0, None
        active_axis = "SCALE" if (ady * 1.25 >= adx) else "ROTATE"
    elif dist < float(deadzone_px) * 1.8:
        if active_axis == "ROTATE" and ady > float(deadzone_px) and ady > adx * 1.8:
            active_axis = "SCALE"
        elif active_axis == "SCALE" and adx > float(deadzone_px) and adx > ady * 2.0:
            active_axis = "ROTATE"

    # Ölü bölge payı çıkarılarak başlangıç anında ani sıçrama olmadan akıcı ölçek/döndürme hesaplanır
    if active_axis == "SCALE":
        eff_dy = math.copysign(max(0.0, ady - float(deadzone_px) * 0.8), dy)
        new_scale = max(45.0, min(350.0, float(start_scale) + eff_dy * float(scale_per_px)))
        return new_scale, float(start_rot) % 360.0, active_axis

    eff_dx = math.copysign(max(0.0, adx - float(deadzone_px) * 0.8), dx)
    raw_rot = (float(start_rot) + eff_dx * float(rot_per_px)) % 360.0
    # 4 ana duvar açısına 2.2° yaklaşıldığında hassas dik açıya mıknatısla
    for cardinal in ROOM_WALL_ANGLES:
        diff = ((raw_rot - cardinal + 180.0) % 360.0) - 180.0
        if abs(diff) <= 2.2:
            raw_rot = cardinal
            break
    return float(start_scale), raw_rot, active_axis


def find_supporting_surface(item, surface_providers, pitch_deg=16.0, pad_x=18.0, pad_y=16.0):
    """Masaüstü eşyanın zemin izdüşümüne karşılık gelen en uygun yüzey sağlayıcı mobilyayı döner."""
    best_surf = None
    best_elev = 0.0
    best_dist = float("inf")
    ix_floor = float(item.pos[0])
    iy_floor = float(item.pos[1]) + item.get_ground_offset_y(pitch_deg=pitch_deg)

    for surf in surface_providers:
        if surf is item:
            continue
        sx1, sy1, sx2, sy2 = surf.get_floor_footprint_rect(pitch_deg=pitch_deg)
        if (sx1 - pad_x <= ix_floor <= sx2 + pad_x) and (sy1 - pad_y <= iy_floor <= sy2 + pad_y):
            elev = surf.get_surface_height_px(pitch_deg=pitch_deg)
            dist = math.hypot(ix_floor - 0.5 * (sx1 + sx2), iy_floor - 0.5 * (sy1 + sy2))
            # Örtüşen yüzeyler arasında önce daha yüksek olanı, eşit yükseklikteyse merkeze en yakın olanı seç
            if elev > best_elev + 1.0 or (abs(elev - best_elev) <= 1.0 and dist < best_dist):
                best_elev = elev
                best_dist = dist
                best_surf = surf
    return best_surf, best_elev


def update_scene_physics(scene_items, room=None):
    """Masaüstü yükseltmeyi, zemin çarpışmalarını ve kapı/pencere engellerini günceller."""
    surface_providers = [it for it in scene_items if it.is_surface_provider]

    for it in scene_items:
        it.is_colliding = False
        it.obstruction_warning = room.check_item_architectural_obstruction(it) if room is not None else None
        if it.is_tabletop_item and not it.is_wall_item:
            _, best_elev = find_supporting_surface(it, surface_providers, pitch_deg=16.0)
            it.elevation_px = best_elev

    # Yalnızca zemin mobilya katmanındaki (render_layer == 1) eşya çiftleri arasında fiziksel çarpışma kontrol et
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
    """Sahne eşyalarını dikey katman ve ekran zemin temas Y koordinatına göre arkadan öne sıralar."""
    return sorted(
        scene_items,
        key=lambda it: (it.render_layer, float(it.pos[1]) + it.get_ground_offset_y(pitch_deg=16.0)),
    )
