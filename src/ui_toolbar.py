"""El ile kontrol edilen temel üst araç çubuğu."""

import cv2
from src.draw_utils import blend_rect
from src.text_renderer import put_text, get_text_size


class ToolbarOverlay:
    """Üst sahne araç çubuğunun yerleşimini, sığdırmasını ve buton çizimini yöneten mixin sınıfı."""

    @classmethod
    def draw_top_toolbar(
        cls,
        frame,
        cursor_pos=None,
        can_undo=False,
        can_redo=False,
        show_pip_camera=True,
    ):
        """
        Temel sahne ve kayıt araçlarını (Sil, Boş Oda, Geri/İleri Al, Kaydet, Yükle, Foto)
        PiP kamerayla çakışmayacak şekilde çizer.
        Dönüş: (buton_listesi, üzerindeki_buton_veya_None).
        """
        _, fw = frame.shape[:2]
        y1, y2 = 84, 114
        start_x = 18
        max_right = (fw - 208) if show_pip_camera else (fw - 18)

        items_spec = cls._toolbar_specs(can_undo, can_redo)
        available_width = max(320, max_right - start_x)
        font_scale, pad_x, gap, widths = cls._fit_toolbar(items_spec, available_width)
        buttons, hovered_btn = cls._draw_toolbar_backgrounds(
            frame, items_spec, widths, cursor_pos, start_x, max_right, y1, y2 - y1, pad_x, gap
        )
        cls._draw_toolbar_labels(frame, buttons, pad_x, font_scale)
        return buttons, hovered_btn

    @staticmethod
    def _toolbar_specs(can_undo, can_redo):
        """Araç çubuğundaki düğme tanımlarını (kimlik, etiket, vurgu rengi) döner."""
        return [
            {"id": "delete_item", "label": "SİL",      "active": False, "accent": (70, 70, 255)},
            {"id": "clone_item",  "label": "KOPYALA",  "active": False, "accent": (110, 235, 95)},
            {"id": "clear_room",  "label": "BOŞ ODA",  "active": False, "accent": (140, 150, 255)},
            {"id": "undo",        "label": "GERİ AL",  "active": False, "accent": (0, 230, 255) if can_undo else (90, 95, 105)},
            {"id": "redo",        "label": "İLERİ AL", "active": False, "accent": (0, 230, 255) if can_redo else (90, 95, 105)},
            {"id": "save",        "label": "KAYDET",   "active": False, "accent": (80, 240, 140)},
            {"id": "load",        "label": "YÜKLE",    "active": False, "accent": (80, 220, 255)},
            {"id": "snapshot",    "label": "FOTO",     "active": False, "accent": (230, 140, 255)},
        ]

    @staticmethod
    def _fit_toolbar(items_spec, avail_w):
        """Düğmeler mevcut genişliğe sığmazsa yazı ölçeğini, iç boşluğu ve aralığı kademeli küçültür."""
        font_scale, pad_x, gap = 0.36, 10, 8
        widths = [get_text_size(spec["label"], font_scale, 1)[0][0] for spec in items_spec]
        total_w = sum(w_ + pad_x * 2 for w_ in widths) + gap * (len(items_spec) - 1)

        if total_w > avail_w:
            for cand_scale, cand_pad, cand_gap in ((0.33, 6, 5), (0.31, 4, 3)):
                font_scale, pad_x, gap = cand_scale, cand_pad, cand_gap
                widths = [get_text_size(spec["label"], font_scale, 1)[0][0] for spec in items_spec]
                total_w = sum(w_ + pad_x * 2 for w_ in widths) + gap * (len(items_spec) - 1)
                if total_w <= avail_w:
                    break
        return font_scale, pad_x, gap, widths

    @staticmethod
    def _draw_toolbar_backgrounds(frame, items_spec, widths, cursor_pos, start_x, max_right, y1, row_h, pad_x, gap):
        """Araç çubuğu düğmelerinin konumlarını hesaplar (gerekirse alt satıra sarar), arka planları boyar ve hover durumunu belirler."""
        curr_x = start_x
        curr_y = y1
        buttons = []
        hovered_btn = None

        for spec, tw in zip(items_spec, widths):
            bw = tw + pad_x * 2
            if curr_x > start_x and curr_x + bw > max_right:
                curr_x = start_x
                curr_y += row_h + 4
            x1, x2 = curr_x, curr_x + bw
            by1, by2 = curr_y, curr_y + row_h

            is_hov = False
            if cursor_pos is not None:
                cx, cy = cursor_pos
                is_hov = (x1 <= cx <= x2 and by1 <= cy <= by2)

            if spec["active"]:
                bg_col = (48, 95, 28) if not is_hov else (62, 125, 36)
            elif is_hov:
                bg_col = (45, 52, 68)
            else:
                bg_col = (22, 25, 32)

            blend_rect(frame, x1, by1, x2, by2, bg_col, 0.88)

            btn_info = {
                "id": spec["id"],
                "label": spec["label"],
                "bbox": (x1, by1, x2, by2),
                "accent": spec["accent"],
                "active": spec["active"],
                "hovered": is_hov,
            }
            buttons.append(btn_info)
            if is_hov:
                hovered_btn = btn_info

            curr_x = x2 + gap
        return buttons, hovered_btn

    @staticmethod
    def _draw_toolbar_labels(frame, buttons, pad_x, font_scale):
        """Tüm araç çubuğu düğmelerinin dış çerçevelerini ve metin etiketlerini çizer."""
        for b in buttons:
            x1, y1, x2, y2 = b["bbox"]
            border_col = b["accent"] if (b["active"] or b["hovered"]) else (70, 76, 90)
            thickness = 2 if b["hovered"] else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, thickness, cv2.LINE_AA)
            txt_col = (255, 255, 255) if (b["active"] or b["hovered"]) else (205, 210, 220)
            put_text(frame, b["label"], (x1 + pad_x, y1 + 20), font_scale, txt_col, 1)
