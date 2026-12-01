"""Click-through read-only JUMP/SLIDE overlay for playing by hand (cookierun-classic
agents/overlay_watch.py, on MuMu fast window capture). Sends NO input to the game.

  python main.py --overlay            # Ctrl+C in the console (or --seconds N) to close
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import traceback
from types import SimpleNamespace

import cv2
import numpy as np

from .gameplay import POLICY_SIZE
from .gestures import ACTION_JUMP, ACTION_SLIDE
from .policies.rule_based import ActionDecision, StreamingRuleBasedAgent

# play band used for the "skill/channeling" particle check (fractions of W, H)
PLAY_BAND = (0.0, 0.15, 1.0, 0.85)


@dataclass(frozen=True)
class OverlayState:
    text: str
    bg: str
    fg: str
    visible: bool


SKILL_STATE = OverlayState("SKILL", "#7c3aed", "#ffffff", True)


def state_for_action(action: int, show_noop: bool = False) -> OverlayState:
    if action == ACTION_JUMP:
        return OverlayState("JUMP", "#ffb000", "#111111", True)
    if action == ACTION_SLIDE:
        return OverlayState("SLIDE", "#00c2ff", "#07131a", True)
    if show_noop:
        return OverlayState("READY", "#1f2933", "#e5e7eb", True)
    return OverlayState("", "#000000", "#ffffff", False)


def channeling_score(frame) -> float:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = PLAY_BAND
    zone = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    if zone.size == 0:
        return 0.0
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, np.array([15, 70, 130]), np.array([45, 255, 255]))
    sparkle = cv2.inRange(hsv, np.array([0, 0, 225]), np.array([179, 80, 255]))
    return float(((yellow > 0) | (sparkle > 0)).mean())


def state_for_frame(frame, decision: ActionDecision, show_noop: bool = False,
                    channeling_threshold: float = 0.18, show_channeling: bool = True) -> OverlayState:
    if show_channeling and channeling_score(frame) >= channeling_threshold:
        return SKILL_STATE
    return state_for_action(decision.action, show_noop)


class WarningLatch:
    """Hold a shown prompt for hold_ms so a human has time to react."""
    def __init__(self, hold_ms: int = 220):
        self._hold_s = max(0, hold_ms) / 1000.0
        self._state = state_for_action(0)
        self._until = 0.0

    def update(self, candidate: OverlayState, now: float | None = None) -> OverlayState:
        now = time.monotonic() if now is None else now
        if candidate.visible:
            self._state = candidate
            self._until = now + self._hold_s
            return candidate
        if self._state.visible and now < self._until:
            return self._state
        self._state = candidate
        return candidate


def make_clickthrough(root) -> None:
    try:
        import ctypes
        hwnd = root.winfo_id()
        user32 = ctypes.windll.user32
        get_style = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_style = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        style = get_style(hwnd, -20)                               # GWL_EXSTYLE
        set_style(hwnd, -20, style | 0x00080000 | 0x00000020 | 0x00000008)  # layered|transparent|topmost
    except Exception:
        pass


def run_overlay(settings, log=print, interval_ms: int = 100, hold_ms: int = 220,
                show_noop: bool = False, geometry: str = "360x120+80+80",
                channeling_threshold: float = 0.18, show_channeling: bool = True,
                seconds: float | None = None) -> None:
    import tkinter as tk
    from .bot import Bot

    bot = Bot(settings, log=log)
    dev = bot.connect()
    bot._start_fastcap()
    cap = bot.cap
    if cap is None:
        dev.stop()
        raise RuntimeError("จับภาพหน้าต่าง MuMu ไม่ได้ — ให้หน้าต่าง MuMu มองเห็นได้แล้วลองใหม่")
    try:
        from .learn.model import make_policy
        agent, _kind = make_policy(settings, log=log, explore=0.0)
    except Exception:
        agent = StreamingRuleBasedAgent(SimpleNamespace(decision_hz=settings.ai.decision_hz))
    latch = WarningLatch(hold_ms)
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.82)
    root.geometry(geometry)
    root.configure(bg="#000000")
    label = tk.Label(root, text="STARTING", font=("Segoe UI", 42, "bold"), bd=0, padx=24, pady=16)
    label.pack(expand=True, fill="both")
    make_clickthrough(root)
    t0 = time.monotonic()

    def on_error(exc, val, tb):
        if issubclass(exc, KeyboardInterrupt):
            root.destroy()
        else:
            traceback.print_exception(exc, val, tb)
    root.report_callback_exception = on_error

    def set_state(state: OverlayState) -> None:
        if not state.visible:
            root.withdraw()
            return
        root.deiconify()
        label.configure(text=state.text, bg=state.bg, fg=state.fg)
        root.configure(bg=state.bg)

    def tick() -> None:
        if seconds is not None and time.monotonic() - t0 >= seconds:
            root.destroy()
            return
        raw = cap.frame()
        if raw is None:
            set_state(OverlayState("NO FRAME", "#7f1d1d", "#ffffff", True))
        else:
            frame = cv2.resize(raw, POLICY_SIZE, interpolation=cv2.INTER_LINEAR)
            decision = agent.decide(frame)
            set_state(latch.update(state_for_frame(frame, decision, show_noop,
                                                   channeling_threshold, show_channeling)))
        root.after(interval_ms, tick)

    log("🪟 เปิดป้าย JUMP/SLIDE แล้ว (ไม่กดอะไรในเกม) — กด Ctrl+C ในคอนโซลเพื่อปิด")
    try:
        tick()
        root.mainloop()
    finally:
        cap.stop()
        dev.stop()
