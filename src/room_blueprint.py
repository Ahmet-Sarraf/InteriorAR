"""Kuşbakışı kat planı çizimi."""

import cv2
import numpy as np
from src.text_renderer import put_text

def draw_cad_blueprint(room, w=1280, h=720):
    """
    3B oda boyutlarıyla örtüşen dış duvarlar, 90 cm kapı açılma yayı ve pencere
    işaretlerini içeren 2B kuşbakışı mimari CAD kat planını çizer.
    """
    canvas = _blueprint_grid(w, h)
    bounds = room.get_2d_room_bounds(w, h)
    rx1, ry1, rx2, ry2 = bounds
    size_info = room.current_size
    # Outer walls
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (160, 135, 95), 3, cv2.LINE_AA)
    cv2.rectangle(canvas, (rx1 - 6, ry1 - 6), (rx2 + 6, ry2 + 6), (95, 78, 54), 1, cv2.LINE_AA)

    _draw_plan_door(canvas, bounds, room.get_door_uv_zone())
    _draw_plan_window(canvas, bounds, room.get_window_uv_zone(), size_info["w_m"])
    _draw_plan_dimensions(canvas, bounds, size_info)
    return canvas


def _blueprint_grid(w, h):
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = (36, 26, 18)  # Architectural blueprint slate

    # Minor (25px) & Major (100px) grid
    minor_col = (46, 35, 25)
    for x in range(0, w, 25):
        cv2.line(canvas, (x, 0), (x, h), minor_col, 1)
    for y in range(0, h, 25):
        cv2.line(canvas, (0, y), (w, y), minor_col, 1)

    major_col = (68, 52, 36)
    for x in range(0, w, 100):
        cv2.line(canvas, (x, 0), (x, h), major_col, 1)
    for y in range(0, h, 100):
        cv2.line(canvas, (0, y), (w, y), major_col, 1)
    return canvas


def _draw_plan_door(canvas, bounds, door_zone):
    _, ry1, rx2, ry2 = bounds
    box_h = ry2 - ry1
    door_y1 = int((ry1 + ry2) * 0.5 + door_zone["v_min"] * box_h)
    door_y2 = int((ry1 + ry2) * 0.5 + door_zone["v_max"] * box_h)
    door_h = max(36, door_y2 - door_y1)
    cv2.line(canvas, (rx2, door_y1), (rx2, door_y1 + door_h), (36, 26, 18), 6)
    cv2.line(canvas, (rx2, door_y1), (rx2 - door_h, door_y1), (190, 160, 110), 2, cv2.LINE_AA)
    cv2.ellipse(canvas, (rx2, door_y1), (door_h, door_h), 0, 180, 270, (140, 115, 80), 1, cv2.LINE_AA)
    put_text(canvas, "KAPI (90cm)", (rx2 + 15, door_y1 + door_h // 2), 0.36, (170, 150, 110), 1)


def _draw_plan_window(canvas, bounds, win_zone, width_m):
    rx1, ry1, rx2, _ = bounds
    box_w = rx2 - rx1
    wx1 = int((rx1 + rx2) * 0.5 + win_zone["u_min"] * box_w)
    wx2 = int((rx1 + rx2) * 0.5 + win_zone["u_max"] * box_w)
    cv2.line(canvas, (wx1, ry1), (wx2, ry1), (36, 26, 18), 6)
    cv2.rectangle(canvas, (wx1, ry1 - 4), (wx2, ry1 + 4), (210, 225, 240), 1, cv2.LINE_AA)
    cv2.line(canvas, (wx1, ry1), (wx2, ry1), (120, 210, 245), 2, cv2.LINE_AA)
    win_cm = int(round((win_zone["u_max"] - win_zone["u_min"]) * float(width_m) * 100.0))
    put_text(canvas, f"PENCERE ({win_cm}cm)", (wx1 + 12, ry1 + 18), 0.34, (140, 200, 230), 1)


def _draw_plan_dimensions(canvas, bounds, size_info):
    rx1, ry1, rx2, ry2 = bounds
    h = canvas.shape[0]
    dim_w_lbl = f"{size_info['w_m']}m"
    dim_d_lbl = f"{size_info['d_m']}m"
    put_text(canvas, f"ODA GENİŞLİĞİ: {dim_w_lbl}", ((rx1 + rx2) // 2 - 65, ry1 - 14), 0.42, (190, 170, 125), 1)
    put_text(canvas, dim_d_lbl, (rx2 + 16, (ry1 + ry2) // 2), 0.42, (190, 170, 125), 1)

    # Center axes
    cx_bp, cy_bp = (rx1 + rx2) // 2, (ry1 + ry2) // 2
    cv2.line(canvas, (cx_bp, ry1), (cx_bp, ry2), (62, 50, 35), 1, cv2.LINE_AA)
    cv2.line(canvas, (rx1, cy_bp), (rx2, cy_bp), (62, 50, 35), 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, (cx_bp, cy_bp), (0, 210, 240), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

    # Room info badge
    area = round(size_info['w_m'] * size_info['d_m'], 1)
    stamp = f"2B KAT PLANI: {size_info['name']}  |  Alan: {area} m²"
    put_text(canvas, stamp, (24, h - 18), 0.42, (175, 155, 115), 1)
