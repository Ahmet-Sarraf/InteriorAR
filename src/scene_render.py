"""Sahne katmanları ve mobilyalar arası 3B yüzey derinlik sıralaması."""

import cv2
import numpy as np

# 19x19 piksel-hassasiyetli seçim tamponu için önceden hesaplanan dairesel mesafe maskeleri
_DOT_MASK_R3 = None
_RING_DIST_SQ_R9 = None


def _get_pick_masks():
    """İmleç seçiminde merkez nokta (~3.5px) ve çevre halka mesafe maskelerini önbellekten döner."""
    global _DOT_MASK_R3, _RING_DIST_SQ_R9
    if _DOT_MASK_R3 is None:
        yy, xx = np.ogrid[-9:10, -9:10]
        dist_sq = xx * xx + yy * yy
        _DOT_MASK_R3 = dist_sq <= 12
        _RING_DIST_SQ_R9 = dist_sq
    return _DOT_MASK_R3, _RING_DIST_SQ_R9


def render_scene_items(frame, scene_items, hovered_item=None, active_item=None, room=None):
    """Tüm sahne mobilyalarını nesneler arası 3B yüzey derinlik sıralamasıyla (Z-sort) çizer."""
    if not scene_items:
        return

    # 1. Katman 0 (halı/zemin örtüleri) tüm mobilyaların altında kalacak şekilde çizilir
    _render_items(frame, _layer_items(scene_items, 0), hovered_item, active_item, room)
    # 2. Ana mobilyalar ve masaüstü eşyalar ortak yüzey derinlik havuzunda Z-sıralı çizilir
    batch_main, batch_top, badge_queue = _prepare_scene_batches(frame, scene_items, room, hovered_item=hovered_item)
    for batch in (batch_main, batch_top):
        _draw_face_batch(frame, batch)
    # Rozetler 3B geometrinin arkasında kalmasın diye tüm yüzeylerden sonra üst katmanda çizilir
    for it in badge_queue:
        it._draw_item_badge(
            frame,
            show_lock_badge=(it == hovered_item or it == active_item),
            room=room,
            is_hovered=(it == hovered_item),
        )

    # 3. Katman 3 (tavan lambaları/vantilatörler) en üstte çizilir
    _render_items(frame, _layer_items(scene_items, 3), hovered_item, active_item, room)


def _render_items(frame, items, hovered_item, active_item, room):
    """Tek bir katmandaki eşyaları sırayla kendi render() metotlarıyla çizer."""
    for item in items:
        is_hov = (item == hovered_item)
        item.render(
            frame,
            draw_wireframe=is_hov,
            show_lock_badge=(is_hov or item == active_item),
            room=room,
            is_hovered=is_hov,
        )


def _layer_items(scene_items, layer):
    """Belirli çizim katmanındaki eşyaları zemin temas Y koordinatına göre arkadan öne sıralar."""
    return sorted(
        (item for item in scene_items if item.render_layer == layer),
        key=lambda item: float(item.pos[1]) + item.get_ground_offset_y(pitch_deg=16.0),
    )


def _prepare_scene_batches(frame, scene_items, room, hovered_item=None):
    """Orta katman eşyalarının görünür yüzeylerini ana mobilya ve masaüstü gruplarına ayırır."""
    batch_main = []
    batch_top = []
    badge_queue = []
    room_cy = float(room.current_size["cy"]) if room is not None else 510.0

    for it in scene_items:
        if it.render_layer in (0, 3):
            continue
        if len(it.model.vertices) == 0 or len(it.model.faces) == 0:
            continue
        entry = _prepare_item_faces(it, frame.shape, room_cy, is_hovered=(it == hovered_item))
        if it.is_tabletop_item and not it.is_wall_item:
            batch_top.append(entry)
        else:
            batch_main.append(entry)
        badge_queue.append(it)
    return batch_main, batch_top, badge_queue


def _prepare_item_faces(it, frame_shape, room_cy, is_hovered=False):
    """Tek bir eşyanın görünür yüzeylerini, aydınlatılmış renklerini ve dünya uzayı Z-derinliklerini hazırlar."""
    R, Ry, Rx, cos_x, sin_x, eff_elev_y, screen_pts = it._compute_frame_transform(frame_shape)
    it._compute_footprint(R, cos_x)

    rot_normals_room = it.model.face_normals @ Ry.T
    rot_normals_cam = rot_normals_room @ Rx.T
    visible_mask = rot_normals_cam[:, 2] >= -0.08
    visible_indices = np.nonzero(visible_mask)[0]
    if len(visible_indices) == 0:
        visible_indices = np.arange(len(it.model.faces))

    shaded_colors = it._shade_visible_faces(rot_normals_room, rot_normals_cam, visible_indices)

    # Eşyanın ekran zemin temas noktasından kamera bakış eksenindeki dünya derinliğini (z_cam_item) çıkar
    ground_off = it.get_ground_offset_y(pitch_deg=16.0)
    gy_floor = float(it.pos[1]) + ground_off
    sin_p = max(1e-4, abs(sin_x))
    z_room_px = (gy_floor - room_cy) / sin_p
    y_world_px = (ground_off + eff_elev_y) / max(1e-4, cos_x)
    z_cam_item = sin_x * y_world_px + cos_x * z_room_px
    # Her yüzeyin yerel derinliğini eşya derinliğine ekleyerek mobilyalar arası doğru örtüşme sağla
    face_depths = z_cam_item + (
        it.model.face_centroids[visible_indices] @ R[2, :] + 0.015 * it.model.face_normals[visible_indices, 1]
    ) * it.scale

    if it.is_grabbed and it.is_colliding:
        wire_color = (40, 60, 255)
    elif it.is_grabbed:
        wire_color = (0, 255, 255)
    elif is_hovered:
        wire_color = (180, 235, 60)
    else:
        wire_color = None
    return (it, screen_pts, visible_indices, shaded_colors, face_depths, wire_color)


def _draw_face_batch(frame, batch):
    """Bir gruptaki tüm eşyaların görünür yüzeylerini tek dizide birleştirip Z-derinliğine göre çizer."""
    if not batch:
        return
    all_depths = np.concatenate([e[4] for e in batch])
    poly_list = []
    color_list = []
    wire_list = []
    for it, screen_pts, visible_indices, shaded_colors, _, wire_color in batch:
        faces = it.model.faces
        for i, f_idx in enumerate(visible_indices):
            poly_list.append(screen_pts[faces[f_idx]])
            color_list.append((int(shaded_colors[i, 0]), int(shaded_colors[i, 1]), int(shaded_colors[i, 2])))
            wire_list.append(wire_color)

    # Kararlı sıralama (mergesort) eşit derinlikteki yüzeylerin kareler arası titremesini önler
    order = np.argsort(all_depths, kind="mergesort")
    for idx in order:
        pts = poly_list[idx]
        cv2.fillPoly(frame, [pts], color_list[idx], lineType=cv2.LINE_AA)
        w_col = wire_list[idx]
        if w_col is not None:
            cv2.polylines(frame, [pts], isClosed=True, color=w_col, thickness=1, lineType=cv2.LINE_AA)


def _collect_roi_faces(it, frame_shape, room_cy, rx1, ry1, rx2, ry2):
    """Verilen eşyanın yalnızca (rx1..rx2, ry1..ry2) penceresiyle kesişen görünür 3B yüzeylerini ve derinliklerini döner."""
    R, Ry, Rx, cos_x, sin_x, eff_elev_y, screen_pts = it._compute_frame_transform(frame_shape)
    rot_normals_room = it.model.face_normals @ Ry.T
    rot_normals_cam = rot_normals_room @ Rx.T
    visible_mask = rot_normals_cam[:, 2] >= -0.08
    visible_indices = np.nonzero(visible_mask)[0]
    if len(visible_indices) == 0:
        visible_indices = np.arange(len(it.model.faces))

    ground_off = it.get_ground_offset_y(pitch_deg=16.0)
    gy_floor = float(it.pos[1]) + ground_off
    sin_p = max(1e-4, abs(sin_x))
    z_room_px = (gy_floor - room_cy) / sin_p
    y_world_px = (ground_off + eff_elev_y) / max(1e-4, cos_x)
    z_cam_item = sin_x * y_world_px + cos_x * z_room_px
    face_depths = z_cam_item + (
        it.model.face_centroids[visible_indices] @ R[2, :]
        + 0.015 * it.model.face_normals[visible_indices, 1]
    ) * it.scale

    polys = []
    depths = []
    faces = it.model.faces
    sx_list = screen_pts[:, 0].tolist()
    sy_list = screen_pts[:, 1].tolist()
    fd_list = face_depths.tolist()
    for i, f_idx in enumerate(visible_indices.tolist()):
        face = faces[f_idx]
        xs = [sx_list[v] for v in face]
        if max(xs) < rx1 or min(xs) > rx2:
            continue
        ys = [sy_list[v] for v in face]
        if max(ys) < ry1 or min(ys) > ry2:
            continue
        polys.append(screen_pts[face])
        depths.append(fd_list[i])
    return polys, depths


def pick_scene_item_at_point(scene_items, pt, room=None, frame_shape=(720, 1280)):
    """
    İmleç noktasındaki (pt) en üstte görünen mobilyayı piksel-hassasiyetli 3B Z-derinlik
    sıralamasıyla seçer. Masa önündeki veya arkasından sırtlığı görünen sandalyelerin,
    masanın geniş 2B dikdörtgen kutusu tarafından yutulmasını önler.
    """
    if pt is None or not scene_items:
        return None

    px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
    fh, fw = frame_shape[:2]
    if px < -9 or px >= fw + 9 or py < -9 or py >= fh + 9:
        return None

    candidates = []
    for it in scene_items:
        if it.bounding_box == (0, 0, 0, 0) and len(it.model.vertices) > 0:
            it._compute_frame_transform(frame_shape)
        if it.contains_point((px, py), pad=9):
            candidates.append(it)

    if not candidates:
        return None

    # İmleç etrafında 19x19 piksellik küçük bir seçim tamponu oluştur;
    # her piksele ((çizim_sırası << 10) | aday_kimliği) yazılarak en son (en üstte) çizilen bulunur.
    rx1, ry1 = px - 9, py - 9
    rx2, ry2 = px + 9, py + 9
    offset = np.array([rx1, ry1], dtype=np.int32)
    pick_buf = np.zeros((19, 19), dtype=np.int32)
    room_cy = float(room.current_size["cy"]) if room is not None else 510.0

    cid_map = {id(it): idx + 1 for idx, it in enumerate(candidates)}
    step_idx = 0

    # 1. Katman 0 (Halılar / Zemin eşyaları)
    for it in _layer_items(candidates, 0):
        if len(it.model.vertices) == 0 or len(it.model.faces) == 0:
            continue
        cid = cid_map[id(it)]
        polys, depths = _collect_roi_faces(it, frame_shape, room_cy, rx1, ry1, rx2, ry2)
        for idx in np.argsort(depths, kind="mergesort"):
            step_idx += 1
            cv2.fillPoly(pick_buf, [polys[idx] - offset], int((step_idx << 10) | cid), lineType=cv2.LINE_8)

    # 2. Ana 3B mobilyalar ve masaüstü eşyalar (gerçek Z-derinlik sırasıyla)
    batch_main = []
    batch_top = []
    for it in candidates:
        if it.render_layer in (0, 3) or len(it.model.vertices) == 0 or len(it.model.faces) == 0:
            continue
        cid = cid_map[id(it)]
        polys, depths = _collect_roi_faces(it, frame_shape, room_cy, rx1, ry1, rx2, ry2)
        target_batch = batch_top if (it.is_tabletop_item and not it.is_wall_item) else batch_main
        for pts, d_val in zip(polys, depths):
            target_batch.append((d_val, cid, pts))

    for batch in (batch_main, batch_top):
        if not batch:
            continue
        order = np.argsort([entry[0] for entry in batch], kind="mergesort")
        for idx in order:
            _, cid, pts = batch[int(idx)]
            step_idx += 1
            cv2.fillPoly(pick_buf, [pts - offset], int((step_idx << 10) | cid), lineType=cv2.LINE_8)

    # 3. Katman 3 (Tavan eşyaları)
    for it in _layer_items(candidates, 3):
        if len(it.model.vertices) == 0 or len(it.model.faces) == 0:
            continue
        cid = cid_map[id(it)]
        polys, depths = _collect_roi_faces(it, frame_shape, room_cy, rx1, ry1, rx2, ry2)
        for idx in np.argsort(depths, kind="mergesort"):
            step_idx += 1
            cv2.fillPoly(pick_buf, [polys[idx] - offset], int((step_idx << 10) | cid), lineType=cv2.LINE_8)

    # Önce imleç merkezindeki sıkı diskte (~3.5px) en üstteki yüzey aranır;
    # boşsa 8px yarıçaplı çevre halkada en yakın dolu piksel seçilir (ince bacak/sırtlık toleransı).
    dot_mask, dist_sq = _get_pick_masks()
    max_dot = int(np.max(pick_buf[dot_mask]))
    if max_dot > 0:
        return candidates[(max_dot & 0x3FF) - 1]

    ring_mask = (pick_buf > 0) & (dist_sq <= 64)
    if np.any(ring_mask):
        ys, xs = np.nonzero(ring_mask)
        d2 = dist_sq[ys, xs]
        min_d2 = int(np.min(d2))
        nearest_vals = pick_buf[ys[d2 == min_d2], xs[d2 == min_d2]]
        best_val = int(np.max(nearest_vals))
        return candidates[(best_val & 0x3FF) - 1]

    return None
