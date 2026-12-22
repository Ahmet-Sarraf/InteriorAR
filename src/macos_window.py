"""
macOS Cocoa OpenCV Pencere Düzeltme Yardımcıları
OpenCV'nin macOS Cocoa arka ucunda (window_cocoa.mm) tam ekran sırasında oluşan:
  1) Açık tema (Light Mode) beyaz NSWindow arka planı ve beyaz üst başlık şeridi,
  2) CVView::setFrameSize:/setImageData:'in imageView'i alt kenara (y=0) yapıştırıp üstte beyaz boşluk bırakması,
  3) cv2.getWindowImageRect()'in gerçek pencere yüksekliği yerine küçültülmüş imageView boyutunu dönmesi
sorunlarını önbellekli ctypes + Objective-C runtime çağrılarıyla sıfıra yakın gecikmeyle çözer.
"""

import ctypes
import ctypes.util
import platform
import sys

_IS_MAC_ARM64 = (sys.platform == "darwin" and platform.machine() == "arm64")
_IS_MACOS = (sys.platform == "darwin")

_OBJC = None
_APPKIT = None
_INITIALIZED = False
_STYLED_WINDOWS = set()
_WINDOW_CACHE = {}
_SEL_CACHE = {}
_FN_CACHE = {}


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _CGSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


class _CGRect(ctypes.Structure):
    _fields_ = [("origin", _CGPoint), ("size", _CGSize)]


def _ensure_objc():
    """macOS Objective-C runtime ve AppKit kütüphanelerini tek seferde yükler."""
    global _OBJC, _APPKIT, _INITIALIZED
    if _INITIALIZED:
        return _OBJC is not None
    _INITIALIZED = True
    if not _IS_MACOS:
        return False
    try:
        objc_path = ctypes.util.find_library("objc")
        if not objc_path:
            return False
        objc = ctypes.cdll.LoadLibrary(objc_path)
        appkit = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/AppKit.framework/AppKit")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        _OBJC = objc
        _APPKIT = appkit
        return True
    except OSError:
        _OBJC = None
        _APPKIT = None
        return False


def _sel(name):
    """Objective-C selector işaretçisini önbellekten döner."""
    ptr = _SEL_CACHE.get(name)
    if ptr is None:
        ptr = _OBJC.sel_registerName(name)
        _SEL_CACHE[name] = ptr
    return ptr


def _msg(obj, sel_name, restype=ctypes.c_void_p, argtypes=(), *args):
    """Önbellekli CFUNCTYPE prototipiyle Objective-C nesnesine düşük gecikmeli mesaj gönderir."""
    key = (restype, argtypes)
    fn = _FN_CACHE.get(key)
    if fn is None:
        fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(("objc_msgSend", _OBJC))
        _FN_CACHE[key] = fn
    return fn(obj, _sel(sel_name), *args)


def _get_rect(obj, sel_name):
    """NSView/NSWindow için bounds veya frame dikdörtgenini (CGRect) döner."""
    if _IS_MAC_ARM64:
        return _msg(obj, sel_name, _CGRect)
    key = ("stret", _CGRect)
    fn = _FN_CACHE.get(key)
    if fn is None:
        fn = ctypes.CFUNCTYPE(None, ctypes.POINTER(_CGRect), ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend_stret", _OBJC))
        _FN_CACHE[key] = fn
    out = _CGRect()
    fn(ctypes.byref(out), obj, _sel(sel_name))
    return out


def _ns_string(text):
    """Python metninden NSString nesnesi oluşturur."""
    NSString = _OBJC.objc_getClass(b"NSString")
    return _msg(NSString, b"stringWithUTF8String:", ctypes.c_void_p, (ctypes.c_char_p,), text.encode("utf-8"))


def _find_cv_window(window_name):
    """NSApplication içindeki aktif OpenCV CVWindow nesnesini önbellekli biçimde bulur."""
    cached = _WINDOW_CACHE.get(window_name)
    if cached:
        return cached

    NSApplication = _OBJC.objc_getClass(b"NSApplication")
    app = _msg(NSApplication, b"sharedApplication")
    if not app:
        return None
    windows = _msg(app, b"windows")
    if not windows:
        return None
    count = int(_msg(windows, b"count", ctypes.c_ulong))
    if count <= 0:
        return None

    cv_win_cls = _OBJC.objc_getClass(b"CVWindow")
    fallback_cv = None
    for idx in range(count):
        win = _msg(windows, b"objectAtIndex:", ctypes.c_void_p, (ctypes.c_ulong,), idx)
        if not win:
            continue
        title_obj = _msg(win, b"title")
        if title_obj:
            utf8_ptr = _msg(title_obj, b"UTF8String", ctypes.c_char_p)
            if utf8_ptr and utf8_ptr.decode("utf-8", errors="ignore") == window_name:
                _WINDOW_CACHE[window_name] = win
                return win
        if cv_win_cls and _msg(win, b"isKindOfClass:", ctypes.c_bool, (ctypes.c_void_p,), cv_win_cls):
            fallback_cv = win
    if fallback_cv:
        _WINDOW_CACHE[window_name] = fallback_cv
    return fallback_cv


def _apply_dark_style(win, bg_bgr):
    """NSWindow'u koyu tema (DarkAqua) ve stüdyo arka plan rengiyle yapılandırır."""
    if win in _STYLED_WINDOWS:
        return
    NSAppearance = _OBJC.objc_getClass(b"NSAppearance")
    dark_name = _ns_string("NSAppearanceNameDarkAqua")
    dark_app = _msg(NSAppearance, b"appearanceNamed:", ctypes.c_void_p, (ctypes.c_void_p,), dark_name)
    if dark_app:
        _msg(win, b"setAppearance:", None, (ctypes.c_void_p,), dark_app)

    b, g, r = [float(c) / 255.0 for c in bg_bgr]
    NSColor = _OBJC.objc_getClass(b"NSColor")
    bg_col = _msg(
        NSColor,
        b"colorWithSRGBRed:green:blue:alpha:",
        ctypes.c_void_p,
        (ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double),
        r, g, b, 1.0,
    )
    if bg_col:
        _msg(win, b"setBackgroundColor:", None, (ctypes.c_void_p,), bg_col)

    _STYLED_WINDOWS.add(win)


def sync_macos_window_view(window_name, bg_bgr=(18, 20, 25)):
    """
    macOS'ta OpenCV CVWindow'un koyu tema/arka planını uygular, CVView içindeki imageView'i
    tam pencere alanına (0, 0, cw, ch) yayar ve gerçek içerik boyutu (cw, ch)'yi döner.
    """
    if not _ensure_objc():
        return None
    try:
        win = _find_cv_window(window_name)
        if not win:
            return None

        _apply_dark_style(win, bg_bgr)

        content_view = _msg(win, b"contentView")
        if not content_view:
            return None
        bounds = _get_rect(content_view, b"bounds")
        cw = float(bounds.size.width)
        ch = float(bounds.size.height)
        if cw < 100.0 or ch < 100.0:
            return None

        if _msg(content_view, b"respondsToSelector:", ctypes.c_bool, (ctypes.c_void_p,), _sel(b"imageView")):
            img_view = _msg(content_view, b"imageView")
            if img_view:
                iv_frame = _get_rect(img_view, b"frame")
                if (
                    abs(iv_frame.origin.x) > 0.5
                    or abs(iv_frame.origin.y) > 0.5
                    or abs(iv_frame.size.width - cw) > 0.5
                    or abs(iv_frame.size.height - ch) > 0.5
                ):
                    full_rect = _CGRect(_CGPoint(0.0, 0.0), _CGSize(cw, ch))
                    _msg(img_view, b"setFrame:", None, (_CGRect,), full_rect)

        return int(round(cw)), int(round(ch))
    except Exception:
        _WINDOW_CACHE.pop(window_name, None)
        return None
