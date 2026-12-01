"""ADB device for MuMuPlayer.

Capture: `adb exec-out screencap -p` (from cookierun-classic-bot), presented in a canonical
1280x720 space (idea from cookierun-classic's LDPlayerDevice), so templates and button
coordinates work on any 16:9 MuMu resolution; taps are scaled back to real pixels.

Input: a PERSISTENT `adb shell` fed through stdin (from cookierun-classic: ~0 ms per tap
instead of ~100 ms per fresh adb exec), with reset_shell() for the silent dead-session case.
Taps are `input touchscreen swipe x y x y <ms>` with a fresh contact time every press.
"""
from __future__ import annotations
import subprocess
import threading

import cv2
import numpy as np

from .coords import CANON_W, CANON_H
from .mumu import NO_WINDOW, adb_run

CANON = (CANON_W, CANON_H)


class DeviceError(RuntimeError):
    pass


class AdbDevice:
    def __init__(self, adb: str, serial: str, human, package: str = "com.devsisters.crg",
                 log=print, capture: str = "adb", mumu_index: int = 0):
        self.adb = adb
        self.serial = serial
        self.human = human
        self.package = package
        self.log = log
        self.capture_mode = capture
        self.mumu_index = mumu_index
        self.ipc = None                  # MuMuIpc when background capture is available
        self._real = CANON
        self._shell = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ capture
    def _open_ipc(self) -> None:
        if self.capture_mode == "adb":
            return
        from .mumu_ipc import MuMuIpc
        ipc = MuMuIpc(self.mumu_index, log=self.log)
        try:
            ok = ipc.connect() and ipc.capture() is not None
        except Exception as exc:
            ok = False
            self.log(f"⚠️ จับภาพผ่าน MuMu ไม่ได้ ({type(exc).__name__}: {exc})")
        if ok:
            self.ipc = ipc
        else:
            ipc.close()
            msg = "จับภาพผ่าน MuMu (ทำงานเบื้องหลัง) ไม่ได้ — ใช้ adb screencap แทน"
            if self.capture_mode == "ipc":
                raise DeviceError(msg)
            self.log("⚠️ " + msg)

    @property
    def capture_label(self) -> str:
        return "MuMu IPC (เบื้องหลังได้)" if self.ipc is not None else "adb screencap"

    def start(self) -> tuple[int, int]:
        self._open_ipc()
        raw = self.ipc.capture() if self.ipc is not None else None
        if raw is None:
            raw = self.screenshot_raw()
        if raw is None:
            raise DeviceError("adb screencap ไม่ได้ภาพ — MuMu เปิด ADB อยู่หรือไม่")
        h, w = raw.shape[:2]
        if h > w:
            raise DeviceError(f"จอเป็นแนวตั้ง {w}x{h} — ตั้ง MuMu เป็นแนวนอน (แท็บเล็ต) 1280x720")
        if abs(w / h - CANON_W / CANON_H) > 0.02:
            raise DeviceError(f"สัดส่วนจอ {w}x{h} ไม่ใช่ 16:9 — ตั้ง MuMu เป็น 1280x720")
        self._real = (w, h)
        return self._real

    @property
    def real_resolution(self) -> tuple[int, int]:
        return self._real

    def screenshot_raw(self):
        try:
            r = subprocess.run([self.adb, "-s", self.serial, "exec-out", "screencap", "-p"],
                               capture_output=True, timeout=15, creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0 or not r.stdout:
            return None
        return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)

    def frame(self):
        """Current screen as BGR in canonical 1280x720, or None on a capture failure.
        MuMu IPC first (background-safe, ~2 ms), adb screencap as the fallback."""
        raw = self.ipc.capture() if self.ipc is not None else None
        if raw is None:
            raw = self.screenshot_raw()
        if raw is None or raw.size == 0:
            return None
        h, w = raw.shape[:2]
        if h > w:                      # transient portrait frame (launcher / splash)
            return None
        if (w, h) != CANON:
            interp = cv2.INTER_AREA if w > CANON_W else cv2.INTER_LINEAR
            raw = cv2.resize(raw, CANON, interpolation=interp)
        return raw

    def to_real(self, x: float, y: float) -> tuple[int, int]:
        w, h = self._real
        return int(round(x * w / CANON_W)), int(round(y * h / CANON_H))

    # ------------------------------------------------------------------ persistent shell
    def _ensure_shell(self):
        if self._shell is not None and self._shell.poll() is None:
            return self._shell
        try:
            self._shell = subprocess.Popen(
                [self.adb, "-s", self.serial, "shell"], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                creationflags=NO_WINDOW)
        except OSError:
            self._shell = None
        return self._shell

    def _send(self, line: str) -> None:
        with self._lock:
            for _ in range(2):
                sh = self._ensure_shell()
                if sh is None or sh.stdin is None:
                    break
                try:
                    sh.stdin.write(line + "\n")
                    sh.stdin.flush()
                    return
                except (BrokenPipeError, OSError):
                    self._shell = None
        try:                                            # fallback: one-shot adb exec
            adb_run(self.adb, "-s", self.serial, "shell", line, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeviceError(f"ส่งคำสั่งไป MuMu ไม่ได้: {exc}") from exc

    def reset_shell(self) -> None:
        """Respawn the input shell: a remote session can die while adb.exe looks alive,
        silently swallowing every tap (observed in cookierun-classic)."""
        with self._lock:
            if self._shell is not None:
                try:
                    self._shell.kill()
                except OSError:
                    pass
                self._shell = None

    def stop(self) -> None:
        if self.ipc is not None:
            self.ipc.close()
            self.ipc = None
        with self._lock:
            if self._shell is not None:
                try:
                    self._shell.stdin.write("exit\n")
                    self._shell.stdin.flush()
                    self._shell.wait(timeout=2)
                except Exception:
                    try:
                        self._shell.kill()
                    except OSError:
                        pass
                self._shell = None

    # ------------------------------------------------------------------ input
    def tap(self, key: str, x: float, y: float, half_w: float | None = None,
            half_h: float | None = None) -> tuple[int, int]:
        """Humanized tap of button `key`: fresh point + fresh contact time. Returns the
        canonical point used. The pause AFTER the tap is the caller's job (actions._tap)."""
        px, py = self.human.point(key, x, y, half_w, half_h)
        rx, ry = self.to_real(px, py)
        self._send(f"input touchscreen swipe {rx} {ry} {rx} {ry} {self.human.press_ms()}")
        return px, py

    def hold(self, x: float, y: float, duration_ms: int) -> None:
        rx, ry = self.to_real(x, y)
        self._send(f"input touchscreen swipe {rx} {ry} {rx} {ry} {int(duration_ms)}")

    def press(self, x: float, y: float) -> None:
        rx, ry = self.to_real(x, y)
        self._send(f"input motionevent DOWN {rx} {ry}")

    def release(self, x: float, y: float) -> None:
        rx, ry = self.to_real(x, y)
        self._send(f"input motionevent UP {rx} {ry}")

    def swipe(self, key: str, x1: float, y1: float, x2: float, y2: float,
              duration_ms: int) -> None:
        sx, sy, ex, ey, dur = self.human.swipe(key, x1, y1, x2, y2, duration_ms)
        a, b = self.to_real(sx, sy)
        c, d = self.to_real(ex, ey)
        self._send(f"input touchscreen swipe {a} {b} {c} {d} {dur}")

    def back(self) -> None:
        self._send("input keyevent 4")

    # ------------------------------------------------------------------ app control
    def is_app_running(self) -> bool:
        try:
            r = adb_run(self.adb, "-s", self.serial, "shell", "pidof", self.package, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return bool(r.stdout.strip())

    def restart_app(self, should_stop=None, max_retries: int = 5) -> bool:
        """Force-stop + relaunch with a stability check (cookierun-classic-bot), every adb call
        time-bounded (cookierun-classic). Returns False if stopped by the user."""
        stopped = lambda: bool(should_stop and should_stop())  # noqa: E731
        self.log(f"🔄 ปิดเกม {self.package} ...")
        try:
            adb_run(self.adb, "-s", self.serial, "shell", "am", "force-stop", self.package,
                    timeout=15)
        except subprocess.TimeoutExpired:
            self.log("⚠️ adb ไม่ตอบตอนปิดเกม")
        self.human.sleep(self.human.value("restart-stop", 13, 17, 0.5), should_stop)
        for attempt in range(1, max_retries + 1):
            if stopped():
                return False
            self.log(f"📱 เปิดเกม (ครั้งที่ {attempt}/{max_retries})")
            try:
                adb_run(self.adb, "-s", self.serial, "shell", "monkey", "-p", self.package,
                        "-c", "android.intent.category.LAUNCHER", "1", timeout=20)
            except subprocess.TimeoutExpired:
                self.log("⚠️ adb ไม่ตอบตอนเปิดเกม")
            self.human.sleep(self.human.value("restart-launch", 13, 17, 0.5), should_stop)
            if self.is_app_running():
                stable = True
                for check in range(1, 4):
                    self.human.sleep(self.human.value("restart-check", 17, 23, 0.5), should_stop)
                    if stopped():
                        return False
                    if not self.is_app_running():
                        self.log(f"💥 เกมเด้งระหว่างเช็กความเสถียร ({check}/3)")
                        stable = False
                        break
                if stable:
                    self.log("✅ เกมเปิดแล้วและเสถียร")
                    return True
            self.human.sleep(self.human.value("restart-retry", 4, 6, 0.3), should_stop)
        raise DeviceError(f"เปิด {self.package} ไม่สำเร็จหลังลอง {max_retries} ครั้ง")
