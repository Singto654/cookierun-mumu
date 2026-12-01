"""Fast window-grab capture of the MuMu game area — only needed for the in-run AI.

Ported from cookierun-classic's LDPlayerDevice: adb screencap (~0.3-0.6 s/frame) is fine for
menus but far too slow to dodge, so the game area is grabbed straight off the desktop —
dxcam (DXGI, GPU) when available, else GDI via Pillow. The game-area rectangle inside the
emulator window is found once by matching an adb screenshot against a window grab.
The MuMu window must stay visible (not minimized, not covered) while the AI plays.
"""
from __future__ import annotations
import time

import cv2
import numpy as np

from . import win_input


class WindowCapture:
    def __init__(self, titles, guest_frame_fn, log=print):
        self._titles = [t for t in titles if t]
        self._guest_frame_fn = guest_frame_fn      # raw adb screenshot (real resolution)
        self.log = log
        self._hwnd = None
        self._off = (0, 0)
        self._ga = (0, 0)
        self._cam = None
        self._mon_origin = (0, 0)
        self._cache = None
        self.ok = False

    # ------------------------------------------------------------------ setup
    def start(self) -> bool:
        win_input.set_dpi_aware()
        for t in self._titles:
            self._hwnd = win_input.find_window(t)
            if self._hwnd is not None:
                break
        if self._hwnd is None:
            self.log(f"⚠️ AI: ไม่พบหน้าต่าง MuMu (ลองชื่อ {self._titles}) — ตั้ง device.window_title")
            return False
        win_input.foreground(self._hwnd)
        guest = self._guest_frame_fn()
        if guest is None:
            self.log("⚠️ AI: adb screencap ไม่ได้ภาพสำหรับเทียบตำแหน่ง")
            return False
        rect = win_input.get_window_rect(self._hwnd)
        if rect[0] <= -30000 or (rect[2] - rect[0]) < 320 or (rect[3] - rect[1]) < 240:
            self.log("⚠️ AI: หน้าต่าง MuMu ถูกย่อ/อยู่นอกจอ")
            return False
        try:
            off, size, conf = win_input.match_gamearea(guest, win_input.grab_bbox(rect))
        except RuntimeError:
            self.log("⚠️ AI: หาพื้นที่เกมในหน้าต่าง MuMu ไม่เจอ")
            return False
        if conf < 0.55:
            self.log(f"⚠️ AI: เทียบพื้นที่เกมได้ความมั่นใจต่ำ ({conf:.2f}) — ให้หน้าต่าง MuMu ไม่ถูกบัง")
            return False
        self._off, self._ga = off, size
        self._init_dxcam()
        self.ok = True
        self.log(f"🎥 AI: จับภาพเร็ว {'dxcam' if self._cam else 'GDI'} พื้นที่เกม {size[0]}x{size[1]} "
                 f"(ความมั่นใจ {conf:.2f})")
        return True

    def _virtual_region(self):
        l, t, _, _ = win_input.get_window_rect(self._hwnd)
        gx, gy = l + self._off[0], t + self._off[1]
        return (gx, gy, gx + self._ga[0], gy + self._ga[1])

    def _local_region(self):
        x1, y1, x2, y2 = self._virtual_region()
        ox, oy = self._mon_origin
        return (x1 - ox, y1 - oy, x2 - ox, y2 - oy)

    def _init_dxcam(self) -> None:
        """Pick the dxcam output that really shows the window (validated against a GDI grab
        by correlation — on multi-monitor desktops output 0 may be the wrong screen)."""
        self._cam = None
        try:
            import dxcam
        except Exception:
            return
        try:
            mon = win_input.monitor_of_window(self._hwnd)
            self._mon_origin = (mon[0], mon[1])
            gdi = win_input.grab_bbox(self._virtual_region())
            gg = cv2.resize(cv2.cvtColor(gdi, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
            gg -= gg.mean()
            n_out = len([ln for ln in dxcam.output_info().splitlines() if "Output" in ln])
            best_corr, best_cam = 0.0, None
            for idx in range(max(n_out, 1)):
                cam = None
                try:
                    cam = dxcam.create(output_idx=idx, output_color="BGR")
                    if cam is None:
                        continue
                    fr = None
                    for _ in range(15):
                        fr = cam.grab(region=self._local_region())
                        if fr is not None and fr.size:
                            break
                        time.sleep(0.1)
                    if fr is None or fr.shape[:2] != gdi.shape[:2]:
                        raise ValueError("no frame")
                    fg = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
                    fg -= fg.mean()
                    corr = float((fg * gg).sum()) / (float(np.sqrt((fg * fg).sum() * (gg * gg).sum())) or 1.0)
                    if corr > best_corr:
                        if best_cam is not None:
                            best_cam.release()
                        best_corr, best_cam = corr, cam
                        continue
                    cam.release()
                except Exception:
                    if cam is not None and cam is not best_cam:
                        try:
                            cam.release()
                        except Exception:
                            pass
            if best_cam is not None and best_corr > 0.6:
                self._cam = best_cam
            elif best_cam is not None:
                best_cam.release()
        except Exception:
            self._cam = None

    # ------------------------------------------------------------------ frames
    def frame(self):
        """BGR game-area crop at window resolution, or None."""
        if not self.ok:
            return None
        raw = None
        if self._cam is not None:
            try:
                raw = self._cam.grab(region=self._local_region())
            except Exception:
                raw = None
            if raw is None and self._cache is not None:
                return self._cache                 # dxcam: None == unchanged
        if raw is None:
            try:
                raw = win_input.grab_bbox(self._virtual_region())
            except Exception:
                return None
        if raw is None or raw.size == 0:
            return None
        self._cache = raw
        return raw

    def stop(self) -> None:
        if self._cam is not None:
            try:
                self._cam.release()
            except Exception:
                pass
        self._cam = None
        self.ok = False
