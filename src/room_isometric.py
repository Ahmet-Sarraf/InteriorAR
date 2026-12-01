"""İzometrik oda kabuğu, zemin, açıklıklar ve ışık çizimi."""

import math
import cv2
import numpy as np
from src.text_renderer import put_text

def draw_isometric_studio(room, w, h):
    canvas = _studio_background(w, h)
    size_info = room.current_size
    floor_info, wall_info = room.current_floor, room.current_wall
    W, D, H = size_info["w"], size_info["d"], size_info["h"]
    prj = _studio_projector(size_info, room.camera_yaw)
    bx, bz = room.get_back_wall_signs()
    faces = _room_faces(prj, W, D, H, bx, bz)
    _draw_room_faces(canvas, faces, wall_info, floor_info)
    _draw_floor_texture(canvas, prj, W, D, floor_info)
    _draw_baseboards(canvas, prj, W, D, bx, bz)
    if bz > 0:
        _draw_window(canvas, prj, W, D, H, bx)
    _draw_floor_shadows(canvas, prj, W, D, bx, bz)
    _draw_daylight(canvas, prj, W, D)
    if bx < 0:
        _draw_door(canvas, prj, W, D, H)
    _draw_room_outline(canvas, faces)
    # Floor center anchor crosshair
    p_anchor = prj([[0, 0, 0]])[0]
    cv2.drawMarker(canvas, tuple(p_anchor), (0, 220, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # Architectural stamp watermark
    corner_idx = room.view_angle_idx + 1
    stamp = f"3B SANAL ODA (Açı {corner_idx}/4): {size_info['name']}  |  {floor_info['name']}  |  {wall_info['name']}"
    put_text(canvas, stamp, (24, h - 18), 0.40, (140, 150, 168), 1)

    return canvas


def _studio_background(w, h):
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # 1. Dark architectural studio ambient background gradient + soft radial vignette
    y_norm = (np.arange(h, dtype=np.float32) / float(h))[:, np.newaxis]
    x_norm = ((np.arange(w, dtype=np.float32) - w * 0.5) / (w * 0.5))[np.newaxis, :]
    vig = np.clip(1.0 - 0.24 * (x_norm ** 2 + (y_norm - 0.55) ** 2), 0.72, 1.05)
    canvas[:, :, 0] = np.clip((21.0 + y_norm * 9.0) * vig, 0, 255).astype(np.uint8)
    canvas[:, :, 1] = np.clip((23.0 + y_norm * 10.0) * vig, 0, 255).astype(np.uint8)
    canvas[:, :, 2] = np.clip((28.0 + y_norm * 11.0) * vig, 0, 255).astype(np.uint8)
    return canvas


def _studio_projector(size_info, yaw):
    pitch = 16.0
    ry, rx = math.radians(yaw), math.radians(pitch)
    cos_y, sin_y = math.cos(ry), math.sin(ry)
    cos_x, sin_x = math.cos(rx), math.sin(rx)
    Ry = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]], dtype=np.float32)
    R = Rx @ Ry

    scale = size_info["scale"]
    cx = size_info["cx"]
    cy = size_info["cy"]

    def prj(pts_3d):
        pts = np.asarray(pts_3d, dtype=np.float32)
        rot = pts @ R.T
        sx = rot[:, 0] * scale + cx
        sy = -rot[:, 1] * scale + cy
        return np.column_stack([sx, sy]).astype(np.int32)
    return prj


def _room_faces(prj, W, D, H, bx, bz):
    fx, fz = -bx, -bz
    T, B = 0.22, 0.36
    pts_floor = prj([
        [bx * W/2, 0, bz * D/2],
        [fx * W/2, 0, bz * D/2],
        [fx * W/2, 0, fz * D/2],
        [bx * W/2, 0, fz * D/2],
    ])

    pts_z_wall = prj([
        [fx * W/2, 0, bz * D/2],
        [bx * W/2, 0, bz * D/2],
        [bx * W/2, H, bz * D/2],
        [fx * W/2, H, bz * D/2],
    ])

    pts_x_wall = prj([
        [bx * W/2, 0, bz * D/2],
        [bx * W/2, 0, fz * D/2],
        [bx * W/2, H, fz * D/2],
        [bx * W/2, H, bz * D/2],
    ])

    pts_top_z = prj([
        [fx * W/2,             H, bz * D/2],
        [bx * W/2,             H, bz * D/2],
        [bx * (W/2 + T),       H, bz * (D/2 + T)],
        [fx * W/2,             H, bz * (D/2 + T)],
    ])

    pts_top_x = prj([
        [bx * W/2,             H, bz * D/2],
        [bx * W/2,             H, fz * D/2],
        [bx * (W/2 + T),       H, fz * D/2],
        [bx * (W/2 + T),       H, bz * (D/2 + T)],
    ])

    pts_slab_x = prj([
        [fx * W/2,  0, bz * D/2],
        [fx * W/2,  0, fz * D/2],
        [fx * W/2, -B, fz * D/2],
        [fx * W/2, -B, bz * D/2],
    ])

    pts_slab_z = prj([
        [fx * W/2,  0, fz * D/2],
        [bx * W/2,  0, fz * D/2],
        [bx * W/2, -B, fz * D/2],
        [fx * W/2, -B, fz * D/2],
    ])
    return (pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x, pts_slab_x, pts_slab_z)


def _draw_room_faces(canvas, faces, wall_info, floor_info):
    pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x, pts_slab_x, pts_slab_z = faces
    # Assign brighter/darker wall tint based on which back wall is screen-left vs screen-right
    z_wall_mid_sx = int(np.mean(pts_z_wall[:, 0]))
    x_wall_mid_sx = int(np.mean(pts_x_wall[:, 0]))
    if z_wall_mid_sx <= x_wall_mid_sx:
        z_wall_col, x_wall_col = wall_info["left_bgr"], wall_info["right_bgr"]
    else:
        z_wall_col, x_wall_col = wall_info["right_bgr"], wall_info["left_bgr"]

    # 4. Render 3D Floor Pedestal Slab
    cv2.fillPoly(canvas, [pts_slab_x], (36, 40, 50), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_slab_z], (28, 31, 40), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_slab_x], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_slab_z], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)

    # 5. Render Back Walls Inner Faces
    cv2.fillPoly(canvas, [pts_z_wall], z_wall_col, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_x_wall], x_wall_col, lineType=cv2.LINE_AA)

    # 6. Render Wall Top Thickness Faces
    cv2.fillPoly(canvas, [pts_top_z], wall_info["top_bgr"], lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_top_x], wall_info["right_bgr"], lineType=cv2.LINE_AA)

    # 7. Render 3D Floor Surface
    cv2.fillPoly(canvas, [pts_floor], floor_info["base_bgr"], lineType=cv2.LINE_AA)


def _draw_floor_texture(canvas, prj, W, D, floor_info):
    joint_col = floor_info["joint_bgr"]
    f_type = floor_info.get("type", "parquet")

    if f_type == "parquet":
        z_steps = 18
        for zi in np.linspace(-D/2, D/2, z_steps):
            p1 = prj([[-W/2, 0, zi]])[0]
            p2 = prj([[ W/2, 0, zi]])[0]
            cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

        x_steps = 8
        for xi in np.linspace(-W/2, W/2, x_steps):
            p1 = prj([[xi, 0, -D/2]])[0]
            p2 = prj([[xi, 0,  D/2]])[0]
            cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

    elif f_type == "tiles":
        tile_steps = 9
        for zi in np.linspace(-D/2, D/2, tile_steps):
            p1 = prj([[-W/2, 0, zi]])[0]
            p2 = prj([[ W/2, 0, zi]])[0]
            cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)
        for xi in np.linspace(-W/2, W/2, tile_steps):
            p1 = prj([[xi, 0, -D/2]])[0]
            p2 = prj([[xi, 0,  D/2]])[0]
            cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)

    elif f_type in ("slabs", "grid"):
        grid_steps = 11
        for zi in np.linspace(-D/2, D/2, grid_steps):
            p1 = prj([[-W/2, 0, zi]])[0]
            p2 = prj([[ W/2, 0, zi]])[0]
            cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)
        for xi in np.linspace(-W/2, W/2, grid_steps):
            p1 = prj([[xi, 0, -D/2]])[0]
            p2 = prj([[xi, 0,  D/2]])[0]
            cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)


def _draw_baseboards(canvas, prj, W, D, bx, bz):
    fx, fz = -bx, -bz
    sb_h = 0.10
    sb_z = prj([
        [fx * W/2, 0,    bz * D/2],
        [bx * W/2, 0,    bz * D/2],
        [bx * W/2, sb_h, bz * D/2],
        [fx * W/2, sb_h, bz * D/2],
    ])
    sb_x = prj([
        [bx * W/2, 0,    bz * D/2],
        [bx * W/2, 0,    fz * D/2],
        [bx * W/2, sb_h, fz * D/2],
        [bx * W/2, sb_h, bz * D/2],
    ])
    cv2.fillPoly(canvas, [sb_z], (45, 48, 58), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [sb_x], (38, 41, 50), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [sb_z], True, (65, 70, 82), 1, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [sb_x], True, (65, 70, 82), 1, lineType=cv2.LINE_AA)


def _draw_window(canvas, prj, W, D, H, bx):
    wx1, wx2 = W * 0.24, -W * 0.18
    wy1, wy2 = 0.62, H - 0.28
    w_depth = 0.10
    pts_win_outer = prj([
        [wx1, wy1, D/2],
        [wx2, wy1, D/2],
        [wx2, wy2, D/2],
        [wx1, wy2, D/2],
    ])
    pts_win_glass = prj([
        [wx1, wy1, D/2 + w_depth],
        [wx2, wy1, D/2 + w_depth],
        [wx2, wy2, D/2 + w_depth],
        [wx1, wy2, D/2 + w_depth],
    ])
    pts_win_sill = prj([
        [wx1, wy1, D/2],
        [wx2, wy1, D/2],
        [wx2, wy1, D/2 + w_depth],
        [wx1, wy1, D/2 + w_depth],
    ])
    jamb_x = wx2 if bx < 0 else wx1
    pts_win_jamb = prj([
        [jamb_x, wy1, D/2],
        [jamb_x, wy2, D/2],
        [jamb_x, wy2, D/2 + w_depth],
        [jamb_x, wy1, D/2 + w_depth],
    ])
    cv2.fillPoly(canvas, [pts_win_outer], (52, 58, 68), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_win_sill], (125, 132, 145), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_win_jamb], (95, 102, 115), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_win_glass], (218, 202, 168), lineType=cv2.LINE_AA)

    pts_glare = prj([
        [wx1 - 0.12, wy1 + 0.08, D/2 + w_depth],
        [wx1 - 0.48, wy1 + 0.08, D/2 + w_depth],
        [wx1 - 0.22, wy2 - 0.08, D/2 + w_depth],
        [wx1 - 0.02, wy2 - 0.08, D/2 + w_depth],
    ])
    glare_overlay = canvas.copy()
    cv2.fillPoly(glare_overlay, [pts_glare], (248, 242, 225), lineType=cv2.LINE_AA)
    cv2.addWeighted(glare_overlay, 0.35, canvas, 0.65, 0, canvas)

    w_mid_x = (wx1 + wx2) * 0.5
    m_bot = prj([[w_mid_x, wy1, D/2 + w_depth]])[0]
    m_top = prj([[w_mid_x, wy2, D/2 + w_depth]])[0]
    cv2.line(canvas, tuple(m_bot), tuple(m_top), (52, 58, 68), 2, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_win_outer], True, (42, 48, 58), 2, lineType=cv2.LINE_AA)


def _draw_floor_shadows(canvas, prj, W, D, bx, bz):
    fx, fz = -bx, -bz
    ao_band_z = prj([
        [fx * W/2, 0, bz * D/2],
        [bx * W/2, 0, bz * D/2],
        [bx * W/2, 0, bz * (D/2 - 0.34)],
        [fx * W/2, 0, bz * (D/2 - 0.34)],
    ])
    ao_band_x = prj([
        [bx * W/2, 0, bz * D/2],
        [bx * W/2, 0, fz * D/2],
        [bx * (W/2 - 0.34), 0, fz * D/2],
        [bx * (W/2 - 0.34), 0, bz * D/2],
    ])
    ao_overlay = canvas.copy()
    cv2.fillPoly(ao_overlay, [ao_band_z], (16, 18, 24), lineType=cv2.LINE_AA)
    cv2.fillPoly(ao_overlay, [ao_band_x], (16, 18, 24), lineType=cv2.LINE_AA)
    cv2.addWeighted(ao_overlay, 0.16, canvas, 0.84, 0, canvas)


def _draw_daylight(canvas, prj, W, D):
    wx1_s, wx2_s = W * 0.24, -W * 0.18
    sun_pts = prj([
        [wx1_s - 0.05, 0, D/2 - 0.18],
        [wx2_s + 0.05, 0, D/2 - 0.18],
        [wx2_s - 0.35, 0, D/2 - 1.75],
        [wx1_s - 0.45, 0, D/2 - 1.75],
    ])
    sun_overlay = canvas.copy()
    cv2.fillPoly(sun_overlay, [sun_pts], (215, 235, 250), lineType=cv2.LINE_AA)
    cv2.addWeighted(sun_overlay, 0.16, canvas, 0.84, 0, canvas)


def _draw_door(canvas, prj, W, D, H):
    dz1, dz2 = -D/2 + 1.35, -D/2 + 0.38
    dh = min(1.78, H - 0.24)
    pts_door_frame = prj([
        [-W/2, 0,  dz1],
        [-W/2, 0,  dz2],
        [-W/2, dh, dz2],
        [-W/2, dh, dz1],
    ])
    pts_door_leaf = prj([
        [-W/2, 0,         dz1 - 0.05],
        [-W/2, 0,         dz2 + 0.05],
        [-W/2, dh - 0.05, dz2 + 0.05],
        [-W/2, dh - 0.05, dz1 - 0.05],
    ])
    cv2.fillPoly(canvas, [pts_door_frame], (48, 52, 62), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_door_leaf], (78, 92, 114), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_door_frame], True, (35, 38, 46), 2, lineType=cv2.LINE_AA)
    p_handle = prj([[-W/2, dh * 0.48, dz2 + 0.16]])[0]
    cv2.circle(canvas, tuple(p_handle), 3, (190, 215, 235), -1, lineType=cv2.LINE_AA)


def _draw_room_outline(canvas, faces):
    pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x, _, _ = faces
    p_corner_bot = pts_floor[0]
    p_corner_top = pts_z_wall[2]
    cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (30, 34, 44), 3, lineType=cv2.LINE_AA)
    cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (15, 18, 25), 1, lineType=cv2.LINE_AA)

    for p in [pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x]:
        cv2.polylines(canvas, [p], True, (42, 46, 56), 1, lineType=cv2.LINE_AA)
