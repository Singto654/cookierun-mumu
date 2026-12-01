"""Background screen capture straight from MuMuPlayer (external_renderer_ipc.dll).

Reads the emulator's own frame buffer — no window grab, so MuMu can be covered by other
apps while the bot runs. Measured on this MuMu build: ~2 ms per 1280x720 frame (adb
screencap ~300-500 ms), pixel difference vs adb screencap 0.85/255 (image arrives
bottom-up RGBA and is flipped to BGR here). Falls back to None when the DLL is missing.
"""
from __future__ import annotations
import ctypes
import os
import threading
from pathlib import Path

import numpy as np

from .mumu import mumu_dirs

_DLL_NAME = "external_renderer_ipc.dll"


def find_mumu_root_and_dll() -> tuple[str, str] | tuple[None, None]:
    """(MuMu install root, path of external_renderer_ipc.dll)."""
    for d in mumu_dirs():
        for cand in (d / "sdk" / _DLL_NAME, d / "shell" / "sdk" / _DLL_NAME):
            if cand.is_file():
                root = d.parent if d.name.lower() in ("nx_main", "shell") else d
                return str(root), str(cand)
    return None, None


class MuMuIpc:
    def __init__(self, index: int = 0, log=print):
        self.index = int(index)
        self.log = log
        self._lib = None
        self._handle = 0
        self._lock = threading.Lock()
        self._buf = None
        self._size = (0, 0)
        self.root = None

    def connect(self) -> bool:
        root, dll = find_mumu_root_and_dll()
        if not dll:
            return False
        try:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(Path(dll).parent))
            lib = ctypes.CDLL(dll)
            lib.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
            lib.nemu_connect.restype = ctypes.c_int
            lib.nemu_disconnect.argtypes = [ctypes.c_int]
            lib.nemu_capture_display.argtypes = [
                ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int), ctypes.c_void_p]
            lib.nemu_capture_display.restype = ctypes.c_int
        except (OSError, AttributeError) as exc:
            self.log(f"⚠️ โหลด {_DLL_NAME} ไม่ได้: {exc}")
            return False
        handle = lib.nemu_connect(root, self.index)
        if not handle:
            return False
        self._lib, self._handle, self.root = lib, handle, root
        return self._probe_size()

    def _probe_size(self) -> bool:
        w, h = ctypes.c_int(0), ctypes.c_int(0)
        rc = self._lib.nemu_capture_display(self._handle, 0, 0, ctypes.byref(w), ctypes.byref(h), None)
        if rc != 0 or w.value <= 0 or h.value <= 0:
            return False
        self._size = (w.value, h.value)
        self._buf = (ctypes.c_ubyte * (w.value * h.value * 4))()
        return True

    @property
    def connected(self) -> bool:
        return bool(self._handle)

    def capture(self):
        """BGR ndarray at the emulator's real resolution, or None."""
        with self._lock:
            if not self._handle:                     # checked under the lock: close() may race
                return None
            w, h = ctypes.c_int(0), ctypes.c_int(0)
            rc = self._lib.nemu_capture_display(self._handle, 0, len(self._buf),
                                                ctypes.byref(w), ctypes.byref(h), self._buf)
            if rc != 0 or (w.value, h.value) != self._size:
                # resolution/orientation changed (or a transient error): re-probe once
                if not self._probe_size():
                    return None
                rc = self._lib.nemu_capture_display(self._handle, 0, len(self._buf),
                                                    ctypes.byref(w), ctypes.byref(h), self._buf)
                if rc != 0:
                    return None
            arr = np.frombuffer(self._buf, np.uint8).reshape(h.value, w.value, 4)
            return np.ascontiguousarray(arr[::-1, :, 2::-1])     # bottom-up RGBA -> BGR

    def close(self) -> None:
        with self._lock:
            if self._handle and self._lib is not None:
                try:
                    self._lib.nemu_disconnect(self._handle)
                except Exception:
                    pass
            self._handle = 0


class IpcFrames:
    """Fast frame source for the in-run AI / recorder (same interface as WindowCapture)."""
    def __init__(self, ipc: MuMuIpc):
        self._ipc = ipc
        self.ok = ipc.connected

    def start(self) -> bool:
        return self.ok

    def frame(self):
        return self._ipc.capture()

    def stop(self) -> None:
        self.ok = False                  # the device owns (and closes) the IPC connection
