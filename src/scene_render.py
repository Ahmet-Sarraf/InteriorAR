"""Sahne katmanları ve mobilyalar arası yüzey derinlik sıralaması."""

import cv2
import numpy as np

def render_scene_items(
    frame,
    scene_items,
    top_down_mode=False,
    target_pitch=16.0,
    room_yaw=215.0,
    hovered_item=None,
    active_item=None,
    room=None,
    ambient_gain=1.0,
    ambient_tint=(1.0, 1.0, 1.0),
    ar_camera_mode=False,
):
    """
    Tüm sahne mobilyalarını nesneler arası 3B yüzey derinlik sıralamasıyla (Z-sort) çizer.
    2B kat planı veya geçiş karelerinde katmanlı tekil çizime döner.
    """
    if not scene_items:
        return

    render_options = dict(
        top_down_mode=top_down_mode, target_pitch=target_pitch, room_yaw=room_yaw,
        room=room, ambient_gain=ambient_gain, ambient_tint=ambient_tint,
    )
    if top_down_mode or any(it.rotation_x > 55.0 for it in scene_items):
        items = sorted(scene_items, key=lambda it: (it.render_layer, float(it.pos[1])))
        _render_items(frame, items, hovered_item, active_item, render_options)
        return

    _render_items(frame, _layer_items(scene_items, 0), hovered_item, active_item, render_options)
    batch_main, batch_top, cutaway_wall_items, badge_queue = _prepare_scene_batches(
        frame, scene_items, target_pitch, room_yaw, room, ar_camera_mode, ambient_gain, ambient_tint
    )
    for batch in (batch_main, batch_top):
        _draw_face_batch(frame, batch)
    for it, is_plan_view, rad_y in badge_queue:
        it._draw_overlays_and_badges(
            frame, is_plan_view, rad_y,
            show_lock_badge=(it == hovered_item or it == active_item), room=room,
        )

    _render_cutaway_items(frame, cutaway_wall_items, render_options)
    _render_items(frame, _layer_items(scene_items, 3), hovered_item, active_item, render_options)


def _render_items(frame, items, hovered_item, active_item, options):
    for item in items:
        item.render(frame, show_lock_badge=(item == hovered_item or item == active_item), **options)


def _layer_items(scene_items, layer):
    return sorted((item for item in scene_items if item.render_layer == layer), key=lambda item: float(item.pos[1]))


def _prepare_scene_batches(frame, scene_items, target_pitch, room_yaw, room, ar_camera_mode, ambient_gain, ambient_tint):
    batch_main = []
    batch_top = []
    cutaway_wall_items = []
    badge_queue = []
    base_pitch = float(target_pitch)
    fh, fw = frame.shape[:2]

    for it in scene_items:
        if it.render_layer == 0 or it.render_layer == 3:
            continue
        if len(it.model.vertices) == 0 or len(it.model.faces) == 0:
            continue
        if room is not None and not it.is_grabbed and room.is_wall_item_on_cutaway(it, top_down_mode=False, ar_camera_mode=ar_camera_mode, w=fw, h=fh):
            cutaway_wall_items.append(it)
            continue
        entry, is_plan_view, rad_y = _prepare_item_faces(
            it, frame.shape, base_pitch, room_yaw, ambient_gain, ambient_tint
        )
        if it.is_tabletop_item and not it.is_wall_item:
            batch_top.append(entry)
        else:
            batch_main.append(entry)
        badge_queue.append((it, is_plan_view, rad_y))
    return batch_main, batch_top, cutaway_wall_items, badge_queue


def _prepare_item_faces(it, frame_shape, base_pitch, room_yaw, ambient_gain, ambient_tint):
    R, Ry, Rx, cos_x, sin_x, rad_y, eff_elev_y, is_plan_view, screen_pts = it._compute_frame_transform(
        frame_shape, top_down_mode=False, target_pitch=base_pitch, room_yaw=room_yaw
    )
    it._compute_footprint(R, cos_x)

    rot_normals_room = it.model.face_normals @ Ry.T
    rot_normals_cam = rot_normals_room @ Rx.T
    visible_mask = rot_normals_cam[:, 2] >= -0.08
    visible_indices = np.nonzero(visible_mask)[0]
    if len(visible_indices) == 0:
        visible_indices = np.arange(len(it.model.faces))

    shaded_colors = it._shade_visible_faces(
        rot_normals_room, rot_normals_cam, visible_indices,
        ambient_gain=ambient_gain, ambient_tint=ambient_tint,
    )

    ground_off = it.get_ground_offset_y(top_down_mode=False, pitch_deg=base_pitch)
    gy_floor = float(it.pos[1]) + ground_off
    sin_p = max(1e-4, abs(sin_x))
    z_room_px = (gy_floor - 510.0) / sin_p
    y_world_px = (ground_off + eff_elev_y) / max(1e-4, cos_x)
    z_cam_item = sin_x * y_world_px + cos_x * z_room_px
    face_depths = z_cam_item + (it.model.face_centroids[visible_indices] @ R[2, :] + 0.015 * it.model.face_normals[visible_indices, 1]) * it.scale

    wire_color = (40, 60, 255) if (it.is_grabbed and it.is_colliding) else ((0, 255, 255) if it.is_grabbed else None)
    entry = (it, screen_pts, visible_indices, shaded_colors, face_depths, wire_color)
    return entry, is_plan_view, rad_y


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


def _render_cutaway_items(frame, cutaway_wall_items, options):
    fh, fw = frame.shape[:2]
    base_pitch = float(options["target_pitch"])
    room_yaw = options["room_yaw"]
    for it in sorted(cutaway_wall_items, key=lambda x: float(x.pos[1])):
        transform = it._compute_frame_transform(
            frame.shape, top_down_mode=False, target_pitch=base_pitch, room_yaw=room_yaw
        )
        x1, y1, x2, y2 = it.bounding_box
        rx1, ry1 = max(0, x1 - 4), max(0, y1 - 4)
        rx2, ry2 = min(fw, x2 + 4), min(fh, y2 + 4)
        if rx2 > rx1 and ry2 > ry1:
            roi_before = frame[ry1:ry2, rx1:rx2].copy()
            it.render(frame, show_lock_badge=False, draw_badges=False, transform=transform, **options)
            roi_after = frame[ry1:ry2, rx1:rx2]
            cv2.addWeighted(roi_after, 0.24, roi_before, 0.76, 0, roi_after)
