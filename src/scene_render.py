"""Sahne katmanları ve mobilyalar arası 3B yüzey derinlik sıralaması."""

import cv2
import numpy as np


def render_scene_items(frame, scene_items, hovered_item=None, active_item=None, room=None):
    """Tüm sahne mobilyalarını nesneler arası 3B yüzey derinlik sıralamasıyla (Z-sort) çizer."""
    if not scene_items:
        return

    _render_items(frame, _layer_items(scene_items, 0), hovered_item, active_item, room)
    batch_main, batch_top, badge_queue = _prepare_scene_batches(frame, scene_items, room)
    for batch in (batch_main, batch_top):
        _draw_face_batch(frame, batch)
    for it in badge_queue:
        it._draw_item_badge(frame, show_lock_badge=(it == hovered_item or it == active_item), room=room)

    _render_items(frame, _layer_items(scene_items, 3), hovered_item, active_item, room)


def _render_items(frame, items, hovered_item, active_item, room):
    for item in items:
        item.render(frame, show_lock_badge=(item == hovered_item or item == active_item), room=room)


def _layer_items(scene_items, layer):
    return sorted((item for item in scene_items if item.render_layer == layer), key=lambda item: float(item.pos[1]))


def _prepare_scene_batches(frame, scene_items, room):
    batch_main = []
    batch_top = []
    badge_queue = []
    room_cy = float(room.current_size["cy"]) if room is not None else 510.0

    for it in scene_items:
        if it.render_layer in (0, 3):
            continue
        if len(it.model.vertices) == 0 or len(it.model.faces) == 0:
            continue
        entry = _prepare_item_faces(it, frame.shape, room_cy)
        if it.is_tabletop_item and not it.is_wall_item:
            batch_top.append(entry)
        else:
            batch_main.append(entry)
        badge_queue.append(it)
    return batch_main, batch_top, badge_queue


def _prepare_item_faces(it, frame_shape, room_cy):
    R, Ry, Rx, cos_x, sin_x, eff_elev_y, screen_pts = it._compute_frame_transform(frame_shape)
    it._compute_footprint(R, cos_x)

    rot_normals_room = it.model.face_normals @ Ry.T
    rot_normals_cam = rot_normals_room @ Rx.T
    visible_mask = rot_normals_cam[:, 2] >= -0.08
    visible_indices = np.nonzero(visible_mask)[0]
    if len(visible_indices) == 0:
        visible_indices = np.arange(len(it.model.faces))

    shaded_colors = it._shade_visible_faces(rot_normals_room, rot_normals_cam, visible_indices)

    ground_off = it.get_ground_offset_y(pitch_deg=16.0)
    gy_floor = float(it.pos[1]) + ground_off
    sin_p = max(1e-4, abs(sin_x))
    z_room_px = (gy_floor - room_cy) / sin_p
    y_world_px = (ground_off + eff_elev_y) / max(1e-4, cos_x)
    z_cam_item = sin_x * y_world_px + cos_x * z_room_px
    face_depths = z_cam_item + (
        it.model.face_centroids[visible_indices] @ R[2, :] + 0.015 * it.model.face_normals[visible_indices, 1]
    ) * it.scale

    wire_color = (40, 60, 255) if (it.is_grabbed and it.is_colliding) else ((0, 255, 255) if it.is_grabbed else None)
    return (it, screen_pts, visible_indices, shaded_colors, face_depths, wire_color)


def _draw_face_batch(frame, batch):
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

    order = np.argsort(all_depths, kind="mergesort")
    for idx in order:
        pts = poly_list[idx]
        cv2.fillPoly(frame, [pts], color_list[idx], lineType=cv2.LINE_AA)
        w_col = wire_list[idx]
        if w_col is not None:
            cv2.polylines(frame, [pts], isClosed=True, color=w_col, thickness=1, lineType=cv2.LINE_AA)
