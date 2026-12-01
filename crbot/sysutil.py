"""Process-level helpers.

* TimestampLog — every log line gets [YYYY-mm-dd HH:MM:SS] (cookierun-classic-bot main.py)
  and is also appended to logs/bot_YYYYmmdd.log (cookierun-classic run_all.py tees its log).
* keep_awake — stop Windows from sleeping / blanking the display while farming; a sleeping
  display starves window capture (cookierun-classic run_all.py _hold_display_awake).
* SerialLock — one bot per MuMu adb serial (cookierun-classic monitor.py device lock), so two
  bots never tap the same emulator.
"""
from __future__ import annotations
import os
import re
import tempfile
import threading
import time


class TimestampLog:
    def __init__(self, sink=print, log_dir: str | None = None):
        self._sink = sink
        self._log_dir = log_dir
        self._lock = threading.Lock()

    @property
    def path(self) -> str | None:
        if not self._log_dir:
            return None
        return os.path.join(self._log_dir, f"bot_{time.strftime('%Y%m%d')}.log")

    def __call__(self, msg) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        path = self.path
        if path:
            try:
                with self._lock:
                    os.makedirs(self._log_dir, exist_ok=True)
                    with open(path, "a", encoding="utf-8") as fh:
                        fh.write(line + "\n")
            except OSError:
                pass
        self._sink(line)


_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


def keep_awake(enable: bool, display: bool = True) -> bool:
    """Per-thread on Windows: call enable/disable from the same (bot) thread. `display`
    also keeps the screen on (only needed when capturing the MuMu WINDOW)."""
    try:
        import ctypes
        flags = _ES_CONTINUOUS
        if enable:
            flags |= _ES_SYSTEM_REQUIRED | (_ES_DISPLAY_REQUIRED if display else 0)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:
        return False


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return bool(ok) and code.value == 259          # STILL_ACTIVE
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class LockError(RuntimeError):
    pass


class SerialLock:
    def __init__(self, serial: str, lock_dir: str | None = None):
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", serial)
        self.path = os.path.join(lock_dir or tempfile.gettempdir(), f"crbot_{safe}.lock")
        self._held = False

    def acquire(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                other = int((fh.read().strip() or "0"))
        except (OSError, ValueError):
            other = 0
        if other and other != os.getpid() and pid_alive(other):
            raise LockError(f"มีบอทอีกตัว (PID {other}) คุม MuMu เครื่องนี้อยู่แล้ว — ปิดตัวนั้นก่อน")
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        self._held = True

    def release(self) -> None:
        if not self._held:
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                mine = fh.read().strip() == str(os.getpid())
            if mine:
                os.remove(self.path)
        except OSError:
            pass
        self._held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
