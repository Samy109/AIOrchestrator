"""Windows title bar colors, matched to the studio theme."""
from __future__ import annotations

import ctypes
import sys

from .theme import CANVAS

WINDOW_TITLE = "AI Orchestrator"

_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_CAPTION_COLOR = 35  # Windows 11; older versions ignore it


def system_prefers_dark() -> bool:
    if sys.platform != "win32":
        return True
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
        ) as key:
            return winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0
    except OSError:
        return False


def style_title_bar(dark: bool) -> None:
    if sys.platform != "win32":
        return
    hwnd = ctypes.windll.user32.FindWindowW(None, WINDOW_TITLE)
    if not hwnd:
        return
    red, green, blue = bytes.fromhex(CANVAS["dark" if dark else "light"][1:])
    colorref = red | green << 8 | blue << 16
    for attribute, value in ((_DWMWA_USE_IMMERSIVE_DARK_MODE, int(dark)), (_DWMWA_CAPTION_COLOR, colorref)):
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd), attribute, ctypes.byref(ctypes.c_int(value)), 4
        )
