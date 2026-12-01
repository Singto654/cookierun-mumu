"""Jump/slide gestures for the in-run AI (from cookierun-classic/gestures.py).

Positions and hold lengths come from Humanizer, so jump/slide presses also never repeat a
pixel or an exact duration. They do NOT get the 1-2 s menu pause: a dodge that waits a
second lands on the obstacle.
"""
from __future__ import annotations
import time

ACTION_NOOP = 0
ACTION_JUMP = 1
ACTION_SLIDE = 2
N_ACTIONS = 3


def jump(dev, human, ai) -> int:
    """Press jump; returns the hold length used (ms)."""
    x, y = human.point("jump", ai.jump_button[0], ai.jump_button[1],
                       ai.button_half_px, ai.button_half_px)
    ms = human.hold_ms(ai.jump_hold_ms) if ai.jump_hold_ms > 0 else human.press_ms()
    dev.hold(x, y, ms)
    return ms


class SlideHold:
    """Variable-length slide: DOWN when the policy starts wanting slide, held while it keeps
    wanting it (+grace_s for one-frame flickers, >= min_hold_s once started), UP after."""

    def __init__(self, grace_s: float = 0.40, min_hold_s: float = 0.0,
                 max_hold_s: float = 3.0, regrip_s: float = 0.25):
        self._grace = grace_s
        self._min_hold = min_hold_s
        self._max_hold = max(max_hold_s, min_hold_s)
        self._regrip = regrip_s
        self._cool_until = 0.0
        self.held = False
        self._deadline = 0.0
        self._start = 0.0
        self._pt = (0, 0)

    def update(self, dev, human, ai, want_slide: bool, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.held and now - self._start >= self._max_hold:
            # a weak model can want slide forever (user's video): lift so a jump is possible
            self.release(dev, human)
            self._cool_until = now + self._regrip
            return
        if want_slide and now >= self._cool_until:
            if not self.held:
                self.held = True
                self._start = now
                self._pt = human.point("slide", ai.slide_button[0], ai.slide_button[1],
                                       ai.button_half_px, ai.button_half_px)
                dev.press(*self._pt)
            self._deadline = now + self._grace
        if self.held and now >= self._deadline and now >= self._start + self._min_hold:
            self.release(dev, human)

    def release(self, dev, human) -> None:
        if not self.held:
            return
        self.held = False
        # a real finger never lifts on the exact landing pixel
        dx = int(round(human.value("slide-lift-x", -4, 4, 1)))
        dy = int(round(human.value("slide-lift-y", -4, 4, 1)))
        dev.release(self._pt[0] + dx, self._pt[1] + dy)

    def protecting(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return self.held and now < self._start + self._min_hold

    def force_release(self, dev, ai) -> None:
        """Always lift at a run boundary — a stray UP is harmless, a stuck DOWN is not."""
        self.held = False
        x, y = self._pt if self._pt != (0, 0) else ai.slide_button
        try:
            dev.release(x, y)
        except Exception:
            pass
