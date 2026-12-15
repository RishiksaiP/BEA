"""One Windows pointer sample, limited to the parent BEA browser window."""

import ctypes
import os
from ctypes import wintypes


def pointer_position() -> str:
    if os.name != "nt":
        return "Pointer inspection is available only in the Windows BEA browser."
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.GetPhysicalCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user.GetPhysicalCursorPos.restype = wintypes.BOOL
    user.WindowFromPhysicalPoint.argtypes = [wintypes.POINT]
    user.WindowFromPhysicalPoint.restype = wintypes.HWND
    user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user.GetAncestor.restype = wintypes.HWND
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetWindowThreadProcessId.restype = wintypes.DWORD
    user.GetForegroundWindow.restype = wintypes.HWND
    user.GetDpiForWindow.argtypes = [wintypes.HWND]
    user.GetDpiForWindow.restype = wintypes.UINT
    user.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user.ScreenToClient.restype = wintypes.BOOL
    user.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p

    screen = wintypes.POINT()
    if not user.GetPhysicalCursorPos(ctypes.byref(screen)):
        return "Windows could not supply a pointer position."
    window = user.GetAncestor(user.WindowFromPhysicalPoint(screen), 2)
    pid = wintypes.DWORD()
    if (
        not window
        or window != user.GetForegroundWindow()
        or not user.GetWindowThreadProcessId(window, ctypes.byref(pid))
        or pid.value != os.getppid()
    ):
        return "The pointer is outside the foreground BEA window."

    previous = user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    relative = wintypes.POINT(screen.x, screen.y)
    try:
        dpi = user.GetDpiForWindow(window)
        if not previous or not dpi or not user.ScreenToClient(window, ctypes.byref(relative)):
            return "Windows could not map the pointer into the BEA window."
    finally:
        if previous:
            user.SetThreadDpiAwarenessContext(previous)
    return (
        f"The pointer is at screen pixel ({screen.x}, {screen.y}), "
        f"or ({relative.x * 96 / dpi:.1f}, {relative.y * 96 / dpi:.1f}) "
        "in BEA window coordinates at 96 DPI. No element was identified."
    )
