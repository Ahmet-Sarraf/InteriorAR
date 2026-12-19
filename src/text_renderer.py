"""
TrueType Türkçe Metin Çizim Modülü
Pillow TrueType yazı tipleri ve bellek önbelleği ile OpenCV BGR kareleri üzerinde
hızlı, kenar yumuşatmalı Türkçe Unicode metin (ç, ğ, ı, ö, ş, ü, Ç, Ğ, İ, Ö, Ş, Ü, °, m²) çizer.
"""

import os
import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


# macOS, Linux ve Windows sistemlerinde aranacak öncelikli TrueType yazı tipi yolları
_FONT_PATHS_REGULAR = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Avenir.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

_FONT_PATHS_BOLD = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]

# Yazı tipi nesnesi ve önceden rasterize edilmiş metin alfa maskesi önbellekleri
_FONT_OBJ_CACHE = {}
_GLYPH_MASK_CACHE = {}
_MAX_CACHE_SIZE = 2500


def _scale_to_px(font_scale):
    """OpenCV Hershey yazı ölçeğini (~0.32..0.85) TrueType piksel yüksekliğine çevirir."""
    return max(10, int(round(font_scale * 31.0)))


def _get_font(px_size, bold=False):
    """İstenen piksel boyutu ve kalınlık için sistem TrueType yazı tipini yükleyip önbellekten döner."""
    key = (px_size, bold)
    if key in _FONT_OBJ_CACHE:
        return _FONT_OBJ_CACHE[key]

    font_obj = None
    candidates = _FONT_PATHS_BOLD if bold else _FONT_PATHS_REGULAR
    for path in candidates:
        if os.path.exists(path):
            try:
                font_obj = ImageFont.truetype(path, px_size)
                break
            except Exception:
                continue

    if font_obj is None and _HAS_PIL:
        try:
            font_obj = ImageFont.load_default()
        except Exception:
            font_obj = None

    _FONT_OBJ_CACHE[key] = font_obj
    return font_obj


def _get_rendered_mask(text, px_size, bold=False):
    """
    Verilen metin için (maske_uint8, taban_çizgisi_y, genişlik, yükseklik) döner.
    Tekrar eden karelerde CPU yükünü sıfıra indirmek için önbellekte tutulur.
    """
    key = (text, px_size, bold)
    if key in _GLYPH_MASK_CACHE:
        return _GLYPH_MASK_CACHE[key]

    font = _get_font(px_size, bold=bold)
    if font is None:
        return None

    try:
        ascent, _ = font.getmetrics()
        bbox = font.getbbox(text)
        if bbox is None:
            return None
        left, top, right, bottom = bbox
        w = max(1, right - left + 2)
        h = max(1, bottom - top + 2)

        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        draw.text((-left + 1, -top + 1), text, font=font, fill=255)
        mask = np.array(img, dtype=np.uint8)
        # Oluşturulan bitmap üstünden tipografik taban çizgisine olan mesafe
        baseline_y = max(1, ascent - top + 1)
    except Exception:
        return None

    if len(_GLYPH_MASK_CACHE) >= _MAX_CACHE_SIZE:
        # Önbellek dolduğunda en eski çeyreği temizle
        keys = list(_GLYPH_MASK_CACHE.keys())[: _MAX_CACHE_SIZE // 4]
        for k in keys:
            _GLYPH_MASK_CACHE.pop(k, None)

    result = (mask, baseline_y, w, h)
    _GLYPH_MASK_CACHE[key] = result
    return result


def get_text_size(text, font_scale=0.42, thickness=1):
    """cv2.getTextSize ile uyumlu metin boyut ölçümü; ((genişlik, yükseklik), taban) döner."""
    text = str(text)
    if not text:
        return (0, 0), 0

    bold = thickness >= 2
    px_size = _scale_to_px(font_scale)
    info = _get_rendered_mask(text, px_size, bold=bold)
    if info is not None:
        _, baseline_y, w, h = info
        return (w, baseline_y), max(2, h - baseline_y)

    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)


def put_text(frame, text, org, font_scale=0.42, color=(255, 255, 255), thickness=1):
    """
    Tam Türkçe Unicode destekli cv2.putText alternatifi.
    `org` koordinatı (x, y) sol-alt taban çizgisi olarak yorumlanır.
    """
    if frame is None or not text:
        return frame

    text = str(text)
    bold = thickness >= 2
    px_size = _scale_to_px(font_scale)
    info = _get_rendered_mask(text, px_size, bold=bold)

    if info is None:
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        return frame

    mask, baseline_y, mw, mh = info
    fh, fw = frame.shape[:2]

    x0 = int(org[0])
    y0 = int(org[1]) - baseline_y

    # Kare sınırlarına kırp
    sx1 = max(0, x0)
    sy1 = max(0, y0)
    sx2 = min(fw, x0 + mw)
    sy2 = min(fh, y0 + mh)

    if sx2 <= sx1 or sy2 <= sy1:
        return frame

    mx1 = sx1 - x0
    my1 = sy1 - y0
    mx2 = mx1 + (sx2 - sx1)
    my2 = my1 + (sy2 - sy1)

    sub_mask = mask[my1:my2, mx1:mx2]
    roi = frame[sy1:sy2, sx1:sx2]

    # Kayan nokta yerine 16-bit tamsayı çarpımı + sağa 8 bit kaydırma (>> 8) ile hızlı alfa harmanlama
    alpha = sub_mask[:, :, np.newaxis].astype(np.uint16)
    inv_alpha = 255 - alpha
    col_arr = np.array([int(color[0]), int(color[1]), int(color[2])], dtype=np.uint16).reshape((1, 1, 3))

    roi[:] = ((roi.astype(np.uint16) * inv_alpha + col_arr * alpha) >> 8).astype(np.uint8)
    return frame
