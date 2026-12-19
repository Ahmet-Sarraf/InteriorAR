"""İzometrik oda kabuğu, zemin, duvar mimarisi, açıklıklar ve ışık çizimi."""

import math
import cv2
import numpy as np
from src.text_renderer import put_text


def draw_isometric_studio(room, w, h):
    """
    Verilen VirtualRoom profili için 3B izometrik stüdyo tuvalini katman sırasıyla çizer:
    arka plan -> duvar/zemin kabuğu -> duvar mimarisi -> zemin derzleri -> süpürgelik ->
    pencere, köşe gölgesi, gün ışığı -> kapı -> dış kontur ve zemin merkez çapası.
    """
    canvas = _studio_background(w, h)
    size_info = room.current_size
    floor_info, wall_info = room.current_floor, room.current_wall
    W, D, H = size_info["w"], size_info["d"], size_info["h"]
    prj = _studio_projector(size_info, room.camera_yaw)
    bx, bz = room.get_back_wall_signs()
    faces = _room_faces(prj, W, D, H, bx, bz)

    _draw_room_faces(canvas, faces, wall_info, floor_info)
    _draw_wall_architecture(canvas, prj, W, D, H, bx, bz, room.wall_style, wall_info)
    _draw_floor_texture(canvas, prj, W, D, floor_info)
    _draw_baseboards(canvas, prj, W, D, bx, bz, room.current_baseboard)

    win_cfg = room.current_window
    if bz > 0 and win_cfg is not None:
        _draw_window(canvas, prj, W, D, H, bx, win_cfg)
    _draw_floor_shadows(canvas, prj, W, D, bx, bz)
    if bz > 0 and win_cfg is not None and win_cfg.get("daylight", True):
        _draw_daylight(canvas, prj, W, D, win_cfg)

    door_cfg = room.current_door
    if bx < 0 and door_cfg is not None:
        _draw_door(canvas, prj, W, D, H, door_cfg)

    _draw_room_outline(canvas, faces)
    # Zemin merkez çapası
    p_anchor = prj([[0, 0, 0]])[0]
    cv2.drawMarker(canvas, tuple(p_anchor), (0, 220, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # Mimari oda damgası
    stamp = f"3B SANAL STÜDYO: {size_info['name']}"
    put_text(canvas, stamp, (24, h - 18), 0.40, (140, 150, 168), 1)

    return canvas


def _studio_background(w, h):
    """Stüdyo tuvali için koyu dikey degrade ve kenarlara doğru yumuşak vinyet arka planı üretir."""
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    y_norm = (np.arange(h, dtype=np.float32) / float(h))[:, np.newaxis]
    x_norm = ((np.arange(w, dtype=np.float32) - w * 0.5) / (w * 0.5))[np.newaxis, :]
    vig = np.clip(1.0 - 0.24 * (x_norm ** 2 + (y_norm - 0.55) ** 2), 0.72, 1.05)
    canvas[:, :, 0] = np.clip((21.0 + y_norm * 9.0) * vig, 0, 255).astype(np.uint8)
    canvas[:, :, 1] = np.clip((23.0 + y_norm * 10.0) * vig, 0, 255).astype(np.uint8)
    canvas[:, :, 2] = np.clip((28.0 + y_norm * 11.0) * vig, 0, 255).astype(np.uint8)
    return canvas


def _studio_projector(size_info, yaw):
    """3B noktaları RoomProjection ile aynı yaw/pitch ortografik matrisiyle 2B piksel koordinatına çeviren fonksiyon döner."""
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
    """Zemin, iki görünür arka duvar, üst duvar kalınlıkları (T) ve alt döşeme kesitlerinin (B) 2B poligonlarını üretir."""
    fx, fz = -bx, -bz
    T, B = 0.22, 0.36
    pts_floor = prj([
        [bx * W / 2, 0, bz * D / 2],
        [fx * W / 2, 0, bz * D / 2],
        [fx * W / 2, 0, fz * D / 2],
        [bx * W / 2, 0, fz * D / 2],
    ])

    pts_z_wall = prj([
        [fx * W / 2, 0, bz * D / 2],
        [bx * W / 2, 0, bz * D / 2],
        [bx * W / 2, H, bz * D / 2],
        [fx * W / 2, H, bz * D / 2],
    ])

    pts_x_wall = prj([
        [bx * W / 2, 0, bz * D / 2],
        [bx * W / 2, 0, fz * D / 2],
        [bx * W / 2, H, fz * D / 2],
        [bx * W / 2, H, bz * D / 2],
    ])

    pts_top_z = prj([
        [fx * W / 2,       H, bz * D / 2],
        [bx * W / 2,       H, bz * D / 2],
        [bx * (W / 2 + T), H, bz * (D / 2 + T)],
        [fx * W / 2,       H, bz * (D / 2 + T)],
    ])

    pts_top_x = prj([
        [bx * W / 2,       H, bz * D / 2],
        [bx * W / 2,       H, fz * D / 2],
        [bx * (W / 2 + T), H, fz * D / 2],
        [bx * (W / 2 + T), H, bz * (D / 2 + T)],
    ])

    pts_slab_x = prj([
        [fx * W / 2,  0, bz * D / 2],
        [fx * W / 2,  0, fz * D / 2],
        [fx * W / 2, -B, fz * D / 2],
        [fx * W / 2, -B, bz * D / 2],
    ])

    pts_slab_z = prj([
        [fx * W / 2,  0, fz * D / 2],
        [bx * W / 2,  0, fz * D / 2],
        [bx * W / 2, -B, fz * D / 2],
        [fx * W / 2, -B, fz * D / 2],
    ])
    return (pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x, pts_slab_x, pts_slab_z)


def _draw_room_faces(canvas, faces, wall_info, floor_info):
    """Döşeme kalınlığı, sağ/sol tonlanmış arka duvarlar, üst duvar kesiti ve ana zemin yüzeyini doldurur."""
    pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x, pts_slab_x, pts_slab_z = faces
    # Ekranda solda kalan duvara daha aydınlık, sağdakine gölgeli tonu atayarak 3B derinlik ver
    z_wall_mid_sx = int(np.mean(pts_z_wall[:, 0]))
    x_wall_mid_sx = int(np.mean(pts_x_wall[:, 0]))
    if z_wall_mid_sx <= x_wall_mid_sx:
        z_wall_col, x_wall_col = wall_info["left_bgr"], wall_info["right_bgr"]
    else:
        z_wall_col, x_wall_col = wall_info["right_bgr"], wall_info["left_bgr"]

    cv2.fillPoly(canvas, [pts_slab_x], (36, 40, 50), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_slab_z], (28, 31, 40), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_slab_x], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_slab_z], True, (50, 54, 66), 1, lineType=cv2.LINE_AA)

    cv2.fillPoly(canvas, [pts_z_wall], z_wall_col, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_x_wall], x_wall_col, lineType=cv2.LINE_AA)

    cv2.fillPoly(canvas, [pts_top_z], wall_info["top_bgr"], lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_top_x], wall_info["right_bgr"], lineType=cv2.LINE_AA)

    cv2.fillPoly(canvas, [pts_floor], floor_info["base_bgr"], lineType=cv2.LINE_AA)


def _draw_wall_architecture(canvas, prj, W, D, H, bx, bz, wall_style, wall_info):
    """Oda tipine özgü duvar dokusu ve mimari aksanları (lambri, fayans, panel vb.) çizer."""
    if not wall_style:
        return
    fx, fz = -bx, -bz

    if wall_style == "wainscoting":
        rail_y = 0.78
        p_z1, p_z2 = prj([[fx * W / 2, rail_y, bz * D / 2], [bx * W / 2, rail_y, bz * D / 2]])
        p_x1, p_x2 = prj([[bx * W / 2, rail_y, bz * D / 2], [bx * W / 2, rail_y, fz * D / 2]])
        lower_z = prj([
            [fx * W / 2, 0.10, bz * D / 2],
            [bx * W / 2, 0.10, bz * D / 2],
            [bx * W / 2, rail_y, bz * D / 2],
            [fx * W / 2, rail_y, bz * D / 2],
        ])
        lower_x = prj([
            [bx * W / 2, 0.10, bz * D / 2],
            [bx * W / 2, 0.10, fz * D / 2],
            [bx * W / 2, rail_y, fz * D / 2],
            [bx * W / 2, rail_y, bz * D / 2],
        ])
        cv2.fillPoly(canvas, [lower_z], (202, 206, 212), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [lower_x], (176, 181, 188), lineType=cv2.LINE_AA)
        # Lambri dikey bölmeleri
        for xi in np.linspace(-W / 2 + 0.55, W / 2 - 0.55, 5):
            a, b = prj([[xi, 0.16, bz * D / 2], [xi, rail_y - 0.06, bz * D / 2]])
            cv2.line(canvas, tuple(a), tuple(b), (176, 180, 188), 1, lineType=cv2.LINE_AA)
        for zi in np.linspace(-D / 2 + 0.55, D / 2 - 0.55, 4):
            a, b = prj([[bx * W / 2, 0.16, zi], [bx * W / 2, rail_y - 0.06, zi]])
            cv2.line(canvas, tuple(a), tuple(b), (152, 158, 166), 1, lineType=cv2.LINE_AA)
        cv2.line(canvas, tuple(p_z1), tuple(p_z2), (226, 230, 234), 2, lineType=cv2.LINE_AA)
        cv2.line(canvas, tuple(p_x1), tuple(p_x2), (206, 210, 216), 2, lineType=cv2.LINE_AA)

    elif wall_style == "headboard_panel":
        # Sağ duvarda kapıdan uzak bölümde sıcak ahşap akustik yatak başı paneli
        z_p1, z_p2 = 0.05, D / 2 - 0.35
        y_top = H - 0.18
        panel = prj([
            [bx * W / 2, 0.09, z_p2],
            [bx * W / 2, 0.09, z_p1],
            [bx * W / 2, y_top, z_p1],
            [bx * W / 2, y_top, z_p2],
        ])
        cv2.fillPoly(canvas, [panel], (92, 118, 150), lineType=cv2.LINE_AA)
        for zi in np.linspace(z_p1 + 0.08, z_p2 - 0.08, 11):
            a, b = prj([[bx * W / 2, 0.10, zi], [bx * W / 2, y_top, zi]])
            cv2.line(canvas, tuple(a), tuple(b), (64, 84, 110), 1, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [panel], True, (74, 96, 124), 1, lineType=cv2.LINE_AA)

    elif wall_style == "slat_accent":
        # Çalışma odasında koyu aksan duvarda modern ince mimari ızgara çıtaları
        for zi in np.linspace(-D / 2 + 1.25, D / 2 - 0.25, 8):
            a, b = prj([[bx * W / 2, 0.12, zi], [bx * W / 2, H - 0.10, zi]])
            cv2.line(canvas, tuple(a), tuple(b), (82, 68, 56), 1, lineType=cv2.LINE_AA)
        shelf_y = 1.22
        sa, sb = prj([[bx * W / 2, shelf_y, 0.15], [bx * W / 2, shelf_y, D / 2 - 0.35]])
        cv2.line(canvas, tuple(sa), tuple(sb), (132, 118, 102), 2, lineType=cv2.LINE_AA)

    elif wall_style == "backsplash":
        # Mutfakta her iki arka duvarda tezgah arkası fayans bandı (0.78m..1.38m)
        y1, y2 = 0.78, 1.38
        bs_z = prj([
            [fx * W / 2, y1, bz * D / 2],
            [bx * W / 2, y1, bz * D / 2],
            [bx * W / 2, y2, bz * D / 2],
            [fx * W / 2, y2, bz * D / 2],
        ])
        bs_x = prj([
            [bx * W / 2, y1, bz * D / 2],
            [bx * W / 2, y1, fz * D / 2],
            [bx * W / 2, y2, fz * D / 2],
            [bx * W / 2, y2, bz * D / 2],
        ])
        cv2.fillPoly(canvas, [bs_z], (222, 228, 232), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [bs_x], (202, 208, 214), lineType=cv2.LINE_AA)
        for yi in np.linspace(y1, y2, 5):
            a, b = prj([[fx * W / 2, yi, bz * D / 2], [bx * W / 2, yi, bz * D / 2]])
            cv2.line(canvas, tuple(a), tuple(b), (176, 184, 192), 1, lineType=cv2.LINE_AA)
            c, d = prj([[bx * W / 2, yi, bz * D / 2], [bx * W / 2, yi, fz * D / 2]])
            cv2.line(canvas, tuple(c), tuple(d), (160, 168, 176), 1, lineType=cv2.LINE_AA)
        for xi in np.linspace(-W / 2, W / 2, 13):
            a, b = prj([[xi, y1, bz * D / 2], [xi, y2, bz * D / 2]])
            cv2.line(canvas, tuple(a), tuple(b), (182, 190, 196), 1, lineType=cv2.LINE_AA)
        for zi in np.linspace(-D / 2, D / 2, 11):
            a, b = prj([[bx * W / 2, y1, zi], [bx * W / 2, y2, zi]])
            cv2.line(canvas, tuple(a), tuple(b), (166, 174, 182), 1, lineType=cv2.LINE_AA)

    elif wall_style == "full_tile":
        # Banyoda tüm duvar boyunca seramik fayans ızgarası + spa bordür şeridi
        for yi in np.linspace(0.28, H - 0.14, 7):
            a, b = prj([[fx * W / 2, yi, bz * D / 2], [bx * W / 2, yi, bz * D / 2]])
            cv2.line(canvas, tuple(a), tuple(b), (186, 188, 172), 1, lineType=cv2.LINE_AA)
            c, d = prj([[bx * W / 2, yi, bz * D / 2], [bx * W / 2, yi, fz * D / 2]])
            cv2.line(canvas, tuple(c), tuple(d), (168, 170, 154), 1, lineType=cv2.LINE_AA)
        for xi in np.linspace(-W / 2, W / 2, 9):
            a, b = prj([[xi, 0.08, bz * D / 2], [xi, H, bz * D / 2]])
            cv2.line(canvas, tuple(a), tuple(b), (186, 188, 172), 1, lineType=cv2.LINE_AA)
        for zi in np.linspace(-D / 2, D / 2, 9):
            a, b = prj([[bx * W / 2, 0.08, zi], [bx * W / 2, H, zi]])
            cv2.line(canvas, tuple(a), tuple(b), (168, 170, 154), 1, lineType=cv2.LINE_AA)
        # Yatay spa bordür şeridi
        by1, by2 = 1.06, 1.15
        band_z = prj([
            [fx * W / 2, by1, bz * D / 2], [bx * W / 2, by1, bz * D / 2],
            [bx * W / 2, by2, bz * D / 2], [fx * W / 2, by2, bz * D / 2],
        ])
        band_x = prj([
            [bx * W / 2, by1, bz * D / 2], [bx * W / 2, by1, fz * D / 2],
            [bx * W / 2, by2, fz * D / 2], [bx * W / 2, by2, bz * D / 2],
        ])
        cv2.fillPoly(canvas, [band_z], (178, 184, 152), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [band_x], (158, 164, 134), lineType=cv2.LINE_AA)


# Zemin kaplama türüne göre Z ve X eksenlerindeki derz/tahta çizgi sayıları
_FLOOR_GRID_STEPS = {
    "parquet": (18, 8),
    "tiles": (9, 9),
    "slabs": (7, 7),
    "grid": (11, 11),
}


def _draw_floor_texture(canvas, prj, W, D, floor_info):
    """Zemin tipine göre (parke, seramik karo, beton plak) perspektif uyumlu derz çizgilerini çizer."""
    joint_col = floor_info["joint_bgr"]
    f_type = floor_info.get("type", "parquet")
    steps = _FLOOR_GRID_STEPS.get(f_type)
    if steps is None:
        return
    z_steps, x_steps = steps
    for zi in np.linspace(-D / 2, D / 2, z_steps):
        p1 = prj([[-W / 2, 0, zi]])[0]
        p2 = prj([[W / 2, 0, zi]])[0]
        cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)
    for xi in np.linspace(-W / 2, W / 2, x_steps):
        p1 = prj([[xi, 0, -D / 2]])[0]
        p2 = prj([[xi, 0, D / 2]])[0]
        cv2.line(canvas, tuple(p1), tuple(p2), joint_col, 1, lineType=cv2.LINE_AA)


def _draw_baseboards(canvas, prj, W, D, bx, bz, baseboard_cfg=None):
    """Her iki arka duvarın tabanına oda profiline uygun yükseklik ve renkte süpürgelik çizer."""
    fx, fz = -bx, -bz
    cfg = baseboard_cfg or {}
    sb_h = float(cfg.get("height", 0.10))
    z_col = cfg.get("z_bgr", (45, 48, 58))
    x_col = cfg.get("x_bgr", (38, 41, 50))
    bdr_col = cfg.get("border_bgr", (65, 70, 82))

    sb_z = prj([
        [fx * W / 2, 0,    bz * D / 2],
        [bx * W / 2, 0,    bz * D / 2],
        [bx * W / 2, sb_h, bz * D / 2],
        [fx * W / 2, sb_h, bz * D / 2],
    ])
    sb_x = prj([
        [bx * W / 2, 0,    bz * D / 2],
        [bx * W / 2, 0,    fz * D / 2],
        [bx * W / 2, sb_h, fz * D / 2],
        [bx * W / 2, sb_h, bz * D / 2],
    ])
    cv2.fillPoly(canvas, [sb_z], z_col, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [sb_x], x_col, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [sb_z], True, bdr_col, 1, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [sb_x], True, bdr_col, 1, lineType=cv2.LINE_AA)


def _draw_window(canvas, prj, W, D, H, bx, win_cfg):
    """+Z duvarına gömme derinlikli (denizlik, söve, cam, kayıt ve opsiyonel perde/buzlu cam) pencere çizer."""
    wx1 = W * float(win_cfg.get("x1_ratio", 0.24))
    wx2 = W * float(win_cfg.get("x2_ratio", -0.18))
    wy1 = float(win_cfg.get("y1", 0.62))
    wy2 = max(wy1 + 0.35, H - float(win_cfg.get("y2_margin", 0.28)))
    w_depth = 0.10
    style = win_cfg.get("style", "panoramic")
    mullions = int(win_cfg.get("mullions", 1))

    pts_win_outer = prj([
        [wx1, wy1, D / 2],
        [wx2, wy1, D / 2],
        [wx2, wy2, D / 2],
        [wx1, wy2, D / 2],
    ])
    pts_win_glass = prj([
        [wx1, wy1, D / 2 + w_depth],
        [wx2, wy1, D / 2 + w_depth],
        [wx2, wy2, D / 2 + w_depth],
        [wx1, wy2, D / 2 + w_depth],
    ])
    pts_win_sill = prj([
        [wx1, wy1, D / 2],
        [wx2, wy1, D / 2],
        [wx2, wy1, D / 2 + w_depth],
        [wx1, wy1, D / 2 + w_depth],
    ])
    jamb_x = wx2 if bx < 0 else wx1
    pts_win_jamb = prj([
        [jamb_x, wy1, D / 2],
        [jamb_x, wy2, D / 2],
        [jamb_x, wy2, D / 2 + w_depth],
        [jamb_x, wy1, D / 2 + w_depth],
    ])

    frame_col = (72, 78, 86) if style == "frosted" else (52, 58, 68)
    glass_col = (224, 232, 230) if style == "frosted" else (218, 202, 168)

    cv2.fillPoly(canvas, [pts_win_outer], frame_col, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_win_sill], (125, 132, 145), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_win_jamb], (95, 102, 115), lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_win_glass], glass_col, lineType=cv2.LINE_AA)

    if style == "frosted":
        # Buzlu cam yatay yarı saydam doku çizgileri
        for yi in np.linspace(wy1 + 0.08, wy2 - 0.08, 4):
            a, b = prj([[wx1, yi, D / 2 + w_depth], [wx2, yi, D / 2 + w_depth]])
            cv2.line(canvas, tuple(a), tuple(b), (242, 246, 245), 1, lineType=cv2.LINE_AA)
    else:
        span_x = wx1 - wx2
        pts_glare = prj([
            [wx1 - span_x * 0.06, wy1 + 0.08, D / 2 + w_depth],
            [wx1 - span_x * 0.24, wy1 + 0.08, D / 2 + w_depth],
            [wx1 - span_x * 0.12, wy2 - 0.08, D / 2 + w_depth],
            [wx1 - span_x * 0.02, wy2 - 0.08, D / 2 + w_depth],
        ])
        glare_overlay = canvas.copy()
        cv2.fillPoly(glare_overlay, [pts_glare], (248, 242, 225), lineType=cv2.LINE_AA)
        cv2.addWeighted(glare_overlay, 0.35, canvas, 0.65, 0, canvas)

    for m_idx in range(1, mullions + 1):
        frac = float(m_idx) / float(mullions + 1)
        mx = wx1 + (wx2 - wx1) * frac
        m_bot = prj([[mx, wy1, D / 2 + w_depth]])[0]
        m_top = prj([[mx, wy2, D / 2 + w_depth]])[0]
        cv2.line(canvas, tuple(m_bot), tuple(m_top), frame_col, 2, lineType=cv2.LINE_AA)

    cv2.polylines(canvas, [pts_win_outer], True, (42, 48, 58), 2, lineType=cv2.LINE_AA)

    if style == "curtained":
        # Yatak odası penceresinin iki yanında yumuşak keten fon perde bantları
        cw = 0.20
        for cx1, cx2 in ((wx1 + cw, wx1 - 0.04), (wx2 + 0.04, wx2 - cw)):
            c_pts = prj([
                [cx1, 0.12, D / 2 - 0.01],
                [cx2, 0.12, D / 2 - 0.01],
                [cx2, wy2 + 0.10, D / 2 - 0.01],
                [cx1, wy2 + 0.10, D / 2 - 0.01],
            ])
            cv2.fillPoly(canvas, [c_pts], (182, 198, 206), lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [c_pts], True, (148, 164, 174), 1, lineType=cv2.LINE_AA)
        rod_a, rod_b = prj([[wx1 + cw + 0.06, wy2 + 0.11, D / 2 - 0.02], [wx2 - cw - 0.06, wy2 + 0.11, D / 2 - 0.02]])
        cv2.line(canvas, tuple(rod_a), tuple(rod_b), (72, 76, 84), 2, lineType=cv2.LINE_AA)


def _draw_floor_shadows(canvas, prj, W, D, bx, bz):
    """Duvar-zemin birleşim hattı boyunca yarı saydam ortam karartması (ambient occlusion) şeritleri çizer."""
    fx, fz = -bx, -bz
    ao_band_z = prj([
        [fx * W / 2, 0, bz * D / 2],
        [bx * W / 2, 0, bz * D / 2],
        [bx * W / 2, 0, bz * (D / 2 - 0.34)],
        [fx * W / 2, 0, bz * (D / 2 - 0.34)],
    ])
    ao_band_x = prj([
        [bx * W / 2, 0, bz * D / 2],
        [bx * W / 2, 0, fz * D / 2],
        [bx * (W / 2 - 0.34), 0, fz * D / 2],
        [bx * (W / 2 - 0.34), 0, bz * D / 2],
    ])
    ao_overlay = canvas.copy()
    cv2.fillPoly(ao_overlay, [ao_band_z], (16, 18, 24), lineType=cv2.LINE_AA)
    cv2.fillPoly(ao_overlay, [ao_band_x], (16, 18, 24), lineType=cv2.LINE_AA)
    cv2.addWeighted(ao_overlay, 0.16, canvas, 0.84, 0, canvas)


def _draw_daylight(canvas, prj, W, D, win_cfg):
    """Pencereden zemine vuran yumuşak ve yarı saydam gün ışığı yamuğunu çizer."""
    wx1_s = W * float(win_cfg.get("x1_ratio", 0.24))
    wx2_s = W * float(win_cfg.get("x2_ratio", -0.18))
    reach = min(1.75, D * 0.36)
    sun_pts = prj([
        [wx1_s - 0.05, 0, D / 2 - 0.18],
        [wx2_s + 0.05, 0, D / 2 - 0.18],
        [wx2_s - 0.28, 0, D / 2 - reach],
        [wx1_s - 0.36, 0, D / 2 - reach],
    ])
    sun_overlay = canvas.copy()
    cv2.fillPoly(sun_overlay, [sun_pts], (215, 235, 250), lineType=cv2.LINE_AA)
    cv2.addWeighted(sun_overlay, 0.15, canvas, 0.85, 0, canvas)


def _draw_door(canvas, prj, W, D, H, door_cfg):
    """-X duvarına çerçeve, kanat ve kapı koluyla birlikte oda giriş kapısını çizer."""
    z_far = float(door_cfg.get("z_far", 1.35))
    z_near = float(door_cfg.get("z_near", 0.38))
    h_max = float(door_cfg.get("h_max", 1.78))
    frame_col = door_cfg.get("frame_bgr", (48, 52, 62))
    leaf_col = door_cfg.get("leaf_bgr", (78, 92, 114))

    dz1, dz2 = -D / 2 + z_far, -D / 2 + z_near
    dh = min(h_max, H - 0.24)
    pts_door_frame = prj([
        [-W / 2, 0,  dz1],
        [-W / 2, 0,  dz2],
        [-W / 2, dh, dz2],
        [-W / 2, dh, dz1],
    ])
    pts_door_leaf = prj([
        [-W / 2, 0,         dz1 - 0.05],
        [-W / 2, 0,         dz2 + 0.05],
        [-W / 2, dh - 0.05, dz2 + 0.05],
        [-W / 2, dh - 0.05, dz1 - 0.05],
    ])
    cv2.fillPoly(canvas, [pts_door_frame], frame_col, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts_door_leaf], leaf_col, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_door_frame], True, (35, 38, 46), 2, lineType=cv2.LINE_AA)
    p_handle = prj([[-W / 2, dh * 0.48, dz2 + 0.16]])[0]
    cv2.circle(canvas, tuple(p_handle), 3, (190, 215, 235), -1, lineType=cv2.LINE_AA)


def _draw_room_outline(canvas, faces):
    """İki arka duvarın iç köşe birleşimini vurgular ve tüm oda yüzeylerinin dış kontur çizgilerini çizer."""
    pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x, _, _ = faces
    p_corner_bot = pts_floor[0]
    p_corner_top = pts_z_wall[2]
    cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (30, 34, 44), 3, lineType=cv2.LINE_AA)
    cv2.line(canvas, tuple(p_corner_bot), tuple(p_corner_top), (15, 18, 25), 1, lineType=cv2.LINE_AA)

    for p in [pts_floor, pts_z_wall, pts_x_wall, pts_top_z, pts_top_x]:
        cv2.polylines(canvas, [p], True, (42, 46, 56), 1, lineType=cv2.LINE_AA)
