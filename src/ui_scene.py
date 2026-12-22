"""Sahne hizalama ve mimari uyarı katmanları."""

import cv2
import numpy as np
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size

class SceneOverlay:
    """Sahne içi hizalama lazerleri, mimari engel alanları, özet rozeti ve çıkış düğmesi çizim mixin sınıfı."""

    @staticmethod
    def draw_alignment_guides(frame, guides):
        """Taşınan eşya duvarlarla, merkezle veya diğer eşyalarla hizalandığında lazer kılavuz çizgilerini çizer."""
        if not guides:
            return

        h, w = frame.shape[:2]
        overlay_lines = []
        fg_items = []

        for g in guides:
            g_type = g["type"]
            coord = int(g.get("coord", 0))
            pt_from = (int(g["from"][0]), int(g["from"][1]))
            pt_to = (int(g["to"][0]), int(g["to"][1]))
            col = (255, 230, 0) if g.get("is_center") else (255, 100, 255)

            if g_type == "vertical":
                overlay_lines.append(((coord, 95), (coord, h - 40), col, 1))
            elif g_type == "horizontal":
                overlay_lines.append(((120, coord), (w - 120, coord), col, 1))
            elif g_type == "wall_3d":
                col = (0, 255, 190)
                overlay_lines.append((pt_from, pt_to, col, 3))
            elif g_type == "ruler":
                col = (80, 225, 255) if g.get("is_wall") else (255, 205, 90)
                overlay_lines.append((pt_from, pt_to, col, 2))

            fg_items.append((g_type, pt_from, pt_to, col, g.get("label", "HİZALI")))

        # Kılavuz çizgilerinin kapsadığı en küçük dikdörtgen (ROI) üzerinde tek geçişte yarı saydam harmanlama yap
        if overlay_lines:
            xs = [p[0] for p1, p2, _, _ in overlay_lines for p in (p1, p2)]
            ys = [p[1] for p1, p2, _, _ in overlay_lines for p in (p1, p2)]
            rx1, ry1 = max(0, min(xs) - 4), max(0, min(ys) - 4)
            rx2, ry2 = min(w, max(xs) + 5), min(h, max(ys) + 5)
            if rx2 > rx1 and ry2 > ry1:
                roi = frame[ry1:ry2, rx1:rx2]
                overlay_roi = roi.copy()
                for p1, p2, col, thick in overlay_lines:
                    cv2.line(
                        overlay_roi,
                        (p1[0] - rx1, p1[1] - ry1),
                        (p2[0] - rx1, p2[1] - ry1),
                        col,
                        thick,
                        cv2.LINE_AA,
                    )
                cv2.addWeighted(overlay_roi, 0.35, roi, 0.65, 0, roi)

        for g_type, pt_from, pt_to, col, label in fg_items:
            if g_type in ("vertical", "horizontal", "wall_3d"):
                cv2.line(frame, pt_from, pt_to, col, 2, cv2.LINE_AA)
            elif g_type == "ruler":
                cv2.circle(frame, pt_from, 3, col, -1, lineType=cv2.LINE_AA)
                cv2.circle(frame, pt_to, 3, col, -1, lineType=cv2.LINE_AA)

            mid_x = (pt_from[0] + pt_to[0]) // 2
            mid_y = (pt_from[1] + pt_to[1]) // 2
            (tw, th), _ = get_text_size(label, 0.33, 1)
            cv2.rectangle(frame, (mid_x - tw // 2 - 5, mid_y - th - 3), (mid_x + tw // 2 + 5, mid_y + 5), (18, 20, 28), -1)
            put_text(frame, label, (mid_x - tw // 2, mid_y + 2), 0.33, col, 1)

    @staticmethod
    def draw_architectural_zones(frame, room, scene_items):
        """Bir eşya kapı açılma alanını veya pencere önünü kapattığında zeminde uyarı bölgesini vurgular."""
        if room is None:
            return
        warnings = {getattr(it, "obstruction_warning", None) for it in scene_items}
        block_door = "KAPI ÖNÜ ENGELLİ!" in warnings
        block_win = "PENCERE ÖNÜ ENGELLİ!" in warnings
        if not block_door and not block_win:
            return

        h, w = frame.shape[:2]
        zones = []
        if block_door:
            zones.append((room.get_door_uv_zone(), "KAPI AÇILMA ALANI"))
        if block_win:
            zones.append((room.get_window_uv_zone(), "PENCERE ÖNÜ"))

        zone_polys = []
        for z, label in zones:
            corners = [
                room.room_uv_to_screen(z["u_min"], z["v_min"], w=w, h=h),
                room.room_uv_to_screen(z["u_max"], z["v_min"], w=w, h=h),
                room.room_uv_to_screen(z["u_max"], z["v_max"], w=w, h=h),
                room.room_uv_to_screen(z["u_min"], z["v_max"], w=w, h=h),
            ]
            zone_polys.append((np.array(corners, dtype=np.int32), label))

        # Tüm uyarı çokgenlerini tek ROI içinde yarı saydam kırmızı-turuncu doldurup kenarlık ve etiket çiz
        all_pts = np.vstack([pts for pts, _ in zone_polys])
        rx1 = max(0, int(np.min(all_pts[:, 0])) - 4)
        ry1 = max(0, int(np.min(all_pts[:, 1])) - 4)
        rx2 = min(w, int(np.max(all_pts[:, 0])) + 5)
        ry2 = min(h, int(np.max(all_pts[:, 1])) + 5)
        if rx2 > rx1 and ry2 > ry1:
            roi = frame[ry1:ry2, rx1:rx2]
            overlay_roi = roi.copy()
            offset = np.array([[rx1, ry1]], dtype=np.int32)
            for pts, _ in zone_polys:
                cv2.fillPoly(overlay_roi, [pts - offset], (20, 65, 220), lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay_roi, 0.28, roi, 0.72, 0, roi)

        for pts, label in zone_polys:
            cv2.polylines(frame, [pts], True, (40, 165, 255), 2, lineType=cv2.LINE_AA)
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            (tw, _), _ = get_text_size(label, 0.32, 1)
            put_text(frame, label, (cx - tw // 2, cy + 4), 0.32, (255, 230, 190), 1)

    @classmethod
    def draw_room_summary_badge(cls, frame, scene_items, room, drawer_open=False):
        """Sağ alt köşeye eşya sayısı, oda alanı (m²) ve doluluk yüzdesi özet rozetini çizer."""
        if drawer_open or room is None:
            return
        h, w = frame.shape[:2]
        sz = room.current_size
        area_m2 = round(float(sz["w_m"]) * float(sz["d_m"]), 1)
        floor_items = [
            it for it in scene_items
            if not it.is_floor_item and not it.is_tabletop_item and not it.is_wall_item and not it.is_ceiling_item
        ]
        # Oda boyutları ve eşya ölçeklerinden yaklaşık zemin doluluk oranını hesapla
        room_px_area = max(1.0, float(sz["w"]) * float(sz["d"]) * float(sz["scale"]) ** 2)
        occ_px_area = 0.0
        for it in floor_items:
            dx, _, dz = getattr(it.model, "dimensions", (0.6, 0.6, 0.6))
            occ_px_area += (float(dx) * it.scale) * (float(dz) * it.scale)
        occ_pct = min(99, int(round((occ_px_area / room_px_area) * 100.0)))
        locked_cnt = sum(1 for it in scene_items if getattr(it, "is_locked", False))
        lock_str = f" | Kilitli: {locked_cnt}" if locked_cnt else ""
        text = f"Eşya: {len(scene_items)} | Alan: {area_m2} m² | Doluluk: %{occ_pct}{lock_str}"
        (tw, th), _ = get_text_size(text, 0.35, 1)
        bw, bh = tw + 18, th + 12
        x2, y2 = w - 18, h - 10
        x1, y1 = x2 - bw, y2 - bh
        blend_rect(frame, x1, y1, x2, y2, (18, 22, 28), 0.85)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (65, 80, 100), 1, lineType=cv2.LINE_AA)
        put_text(frame, text, (x1 + 9, y2 - 6), 0.35, (185, 210, 230), 1)

    @classmethod
    def draw_exit_room_button(cls, frame, bbox, is_hovered=False, progress=0.0, dwell_seconds=2.0):
        """Sol alt köşede 2 sn beklemeli 'ODADAN ÇIK (Otomatik Kaydet)' butonunu çizer."""
        if bbox is None:
            return
        x1, y1, x2, y2 = bbox
        prog = max(0.0, min(1.0, float(progress)))

        if is_hovered:
            bg_col = (24, 38, 62)
            border_col = (0, 240, 255) if prog < 0.7 else (80, 255, 160)
            txt_col = (255, 255, 255)
        else:
            bg_col = (22, 24, 34)
            border_col = (95, 115, 165)
            txt_col = (210, 220, 235)

        blend_rect(frame, x1, y1, x2, y2, bg_col, 0.98)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if is_hovered else 1, cv2.LINE_AA)

        # Bekleme (dwell) ilerledikçe buton içinde dolgu katmanı ve alt ilerleme çubuğu göster
        if is_hovered and prog > 0.0:
            fill_w = int((x2 - x1 - 4) * prog)
            if fill_w > 0:
                blend_rect(frame, x1 + 2, y1 + 2, x1 + 2 + fill_w, y2 - 2, (20, 105, 85), 0.45)
                cv2.rectangle(frame, (x1 + 2, y2 - 5), (x1 + 2 + fill_w, y2 - 2), (0, 250, 180), -1)

        if is_hovered and prog > 0.0:
            rem = max(0.0, float(dwell_seconds) * (1.0 - prog))
            label = f"← KAYDEDİP ÇIKILIYOR... {rem:.1f} sn"
        else:
            label = "← ODADAN ÇIK  •  2 sn bekle (Oto-Kayıt)"

        (tw, th), _ = get_text_size(label, 0.39, 2 if is_hovered else 1)
        tx = x1 + max(10, (x2 - x1 - tw) // 2)
        ty = y1 + (y2 - y1 + th) // 2 - 2
        put_text(frame, label, (tx, ty), 0.39, txt_col, 2 if is_hovered else 1)
