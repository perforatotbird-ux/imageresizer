"""Native Windows Explorer drag-and-drop support (WM_DROPFILES) for Tkinter."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from typing import Callable, Optional

WM_DROPFILES = 0x0233
WM_NCDESTROY = 0x0082
GWL_WNDPROC = -4
_IS_64 = ctypes.sizeof(ctypes.c_void_p) == 8

if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _shell32 = ctypes.windll.shell32

    _LONG_PTR = ctypes.c_ssize_t
    _WNDPROC_TYPE = ctypes.WINFUNCTYPE(
        _LONG_PTR,
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )

    if _IS_64:
        _set_wnd_long = _user32.SetWindowLongPtrW
        _get_wnd_long = _user32.GetWindowLongPtrW
    else:
        _set_wnd_long = _user32.SetWindowLongW
        _get_wnd_long = _user32.GetWindowLongW

    _set_wnd_long.argtypes = [wintypes.HWND, ctypes.c_int, _LONG_PTR]
    _set_wnd_long.restype = _LONG_PTR
    _get_wnd_long.argtypes = [wintypes.HWND, ctypes.c_int]
    _get_wnd_long.restype = _LONG_PTR

    _user32.CallWindowProcW.argtypes = [
        _LONG_PTR,
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    _user32.CallWindowProcW.restype = _LONG_PTR

    _user32.GetParent.argtypes = [wintypes.HWND]
    _user32.GetParent.restype = wintypes.HWND

    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL

    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL

    _user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _user32.ClientToScreen.restype = wintypes.BOOL

    _shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
    _shell32.DragAcceptFiles.restype = None

    _shell32.DragQueryFileW.argtypes = [
        ctypes.c_void_p,
        wintypes.UINT,
        wintypes.LPWSTR,
        wintypes.UINT,
    ]
    _shell32.DragQueryFileW.restype = wintypes.UINT

    _shell32.DragQueryPoint.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.POINT),
    ]
    _shell32.DragQueryPoint.restype = wintypes.BOOL

    _shell32.DragFinish.argtypes = [ctypes.c_void_p]
    _shell32.DragFinish.restype = None


def enable_drop_zone(
    drop_widget,
    enqueue_drop: Callable[[list[str]], None],
) -> Optional[object]:
    """Register native OS file/folder drop (WM_DROPFILES) on the toplevel window.

    IMPORTANT: ``enqueue_drop`` is invoked directly from the Win32 WNDPROC
    while ``_tkinter`` may have released the GIL inside ``Tcl_DoOneEvent``.
    ``enqueue_drop`` MUST NOT touch Tkinter/Tcl (e.g. only ``queue.put``).
    """
    if sys.platform != "win32":
        return None

    try:
        top = drop_widget.winfo_toplevel()
        top.update_idletasks()
        top_hwnd = int(top.winfo_id())
        drop_hwnd = int(drop_widget.winfo_id())
    except Exception:
        return None
    if not top_hwnd or not drop_hwnd:
        return None

    parent_hwnd = int(_user32.GetParent(top_hwnd) or 0)
    target_hwnd = parent_hwnd or top_hwnd

    _shell32.DragAcceptFiles(target_hwnd, True)
    old_proc = _get_wnd_long(target_hwnd, GWL_WNDPROC)
    if not old_proc:
        return None

    def _wndproc(h_wnd, msg, w_param, l_param):
        if msg == WM_DROPFILES:
            h_drop = ctypes.c_void_p(w_param)
            paths: list[str] = []
            pt = wintypes.POINT()
            rect = wintypes.RECT()
            in_zone = True
            try:
                if _shell32.DragQueryPoint(h_drop, ctypes.byref(pt)):
                    _user32.ClientToScreen(h_wnd, ctypes.byref(pt))
                    if _user32.IsWindowVisible(drop_hwnd) and _user32.GetWindowRect(
                        drop_hwnd, ctypes.byref(rect)
                    ):
                        in_zone = (
                            rect.left <= pt.x <= rect.right
                            and rect.top <= pt.y <= rect.bottom
                        )
                    else:
                        in_zone = False
                if in_zone:
                    count = _shell32.DragQueryFileW(h_drop, 0xFFFFFFFF, None, 0)
                    for idx in range(count):
                        length = _shell32.DragQueryFileW(h_drop, idx, None, 0)
                        if length > 0:
                            buf = ctypes.create_unicode_buffer(length + 1)
                            _shell32.DragQueryFileW(h_drop, idx, buf, length + 1)
                            if buf.value:
                                paths.append(buf.value)
            finally:
                _shell32.DragFinish(h_drop)
            if paths:
                try:
                    enqueue_drop(paths)
                except Exception:
                    pass
            return 0
        if msg == WM_NCDESTROY:
            _set_wnd_long(h_wnd, GWL_WNDPROC, old_proc)
            return _user32.CallWindowProcW(old_proc, h_wnd, msg, w_param, l_param)
        return _user32.CallWindowProcW(old_proc, h_wnd, msg, w_param, l_param)

    proc_cb = _WNDPROC_TYPE(_wndproc)
    proc_ptr = ctypes.cast(proc_cb, ctypes.c_void_p).value
    _set_wnd_long(target_hwnd, GWL_WNDPROC, proc_ptr)
    return (target_hwnd, proc_cb, old_proc)
