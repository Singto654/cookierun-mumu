"""Fresh tap points and fresh pause lengths — the core rule of this merged build.

User rule: "every round, press a different point — never the same point as last round —
and wait at least 1-2 s, never the same wait twice".

* point(key, ...): truncated Gaussian inside the button box (dense near the centre like a
  thumb, never outside the box). A candidate closer than `min_point_gap_px` to ANY of the
  last `history` taps of the same button is rejected, so a button is never pressed on the
  same pixel round after round.
* pause()/value(): uniform inside [lo, hi] with a hard floor of delay_min_s (>= 1 s) and
  at least `min_delay_gap_s` away from the previous value of the same kind, so two pauses
  in a row never match.
* press_ms()/hold_ms()/swipe(): the finger contact time, hold length and swipe path are
  varied the same way (project cookierun-classic already did this for jump/slide holds).
"""
from __future__ import annotations
from collections import deque
import math
import random
import time

from .coords import CANON_W, CANON_H


class Humanizer:
    def __init__(self, hs, rng: random.Random | None = None, sleep=time.sleep,
                 clock=time.monotonic):
        self._hs = hs
        self._rng = rng if rng is not None else random.SystemRandom()
        self._sleep = sleep
        self._clock = clock
        self._points: dict[str, deque] = {}
        self._last_values: dict[str, float] = {}

    # ------------------------------------------------------------------ points
    def _trunc_gauss(self, half: float) -> float:
        sigma = max(half / 2.0, 0.5)
        for _ in range(20):
            v = self._rng.gauss(0.0, sigma)
            if -half <= v <= half:
                return v
        return self._rng.uniform(-half, half)

    def point(self, key: str, cx: float, cy: float, half_w: float | None = None,
              half_h: float | None = None, bounds=(CANON_W, CANON_H)) -> tuple[int, int]:
        """A fresh tap point for button `key` around (cx, cy)."""
        hw = self._hs.tap_half_px if half_w is None else max(1, int(half_w))
        hh = self._hs.tap_half_px if half_h is None else max(1, int(half_h))
        hist = self._points.get(key)
        if hist is None or hist.maxlen != max(1, self._hs.history):
            hist = deque(hist or (), maxlen=max(1, self._hs.history))
            self._points[key] = hist
        gap2 = self._hs.min_point_gap_px ** 2
        bw, bh = bounds

        def clamp(x, y):
            return min(max(int(round(x)), 0), bw - 1), min(max(int(round(y)), 0), bh - 1)

        best, best_d = None, -1.0
        for _ in range(80):
            cand = clamp(cx + self._trunc_gauss(hw), cy + self._trunc_gauss(hh))
            d = min(((cand[0] - px) ** 2 + (cand[1] - py) ** 2 for px, py in hist),
                    default=math.inf)
            if d >= gap2:
                best = cand
                break
            if d > best_d:
                best, best_d = cand, d
        # Tiny box fallback: still never reuse the exact last pixel.
        if hist and best == hist[-1]:
            nx = best[0] + (1 if best[0] < cx + hw else -1)
            best = clamp(nx, best[1])
        hist.append(best)
        return best

    def recent_points(self, key: str) -> list[tuple[int, int]]:
        return list(self._points.get(key, ()))

    # ------------------------------------------------------------------ values
    def value(self, key: str, lo: float, hi: float, gap: float) -> float:
        """Uniform in [lo, hi], at least `gap` away from the previous value for `key`."""
        if hi < lo:
            lo, hi = hi, lo
        last = self._last_values.get(key)
        v = self._rng.uniform(lo, hi)
        if last is not None and hi - lo > 2 * gap:
            for _ in range(60):
                if abs(v - last) >= gap:
                    break
                v = self._rng.uniform(lo, hi)
            else:
                v = last + gap if last + gap <= hi else last - gap
        self._last_values[key] = v
        return v

    def pause_seconds(self, lo: float | None = None, hi: float | None = None,
                      key: str = "tap-delay") -> float:
        """Pick (without sleeping) a pause that respects the >= delay_min_s floor."""
        hs = self._hs
        lo = hs.delay_min_s if lo is None else max(hs.delay_min_s, lo)
        hi = hs.delay_max_s if hi is None else hi
        if hi < lo + 2.5 * hs.min_delay_gap_s:
            hi = lo + max(0.5, 2.5 * hs.min_delay_gap_s)
        return self.value(key, lo, hi, hs.min_delay_gap_s)

    def now(self) -> float:
        """The clock pauses run on (monotonic in production, fake in tests)."""
        return self._clock()

    def sleep(self, seconds: float, should_stop=None, step_s: float = 0.2) -> None:
        end = self._clock() + seconds
        while not (should_stop and should_stop()):
            left = end - self._clock()
            if left <= 0:
                break
            self._sleep(min(step_s, left))

    def pause(self, lo: float | None = None, hi: float | None = None,
              key: str = "tap-delay", should_stop=None) -> float:
        secs = self.pause_seconds(lo, hi, key)
        self.sleep(secs, should_stop)
        return secs

    def poll_interval(self, lo: float = 0.25, hi: float = 0.45) -> float:
        """Short screen-poll wait (NOT a tap pause, so no 1 s floor)."""
        return self.value("poll", lo, hi, 0.01)

    # ------------------------------------------------------------------ finger timing
    def press_ms(self) -> int:
        lo, hi = self._hs.press_ms
        return int(round(self.value("press-ms", lo, hi, 6)))

    def hold_ms(self, base_ms: int, frac: float = 0.15) -> int:
        base_ms = max(1, int(base_ms))
        v = self.value(f"hold-{base_ms}", base_ms * (1 - frac), base_ms * (1 + frac),
                       max(2.0, base_ms * 0.03))
        return max(1, int(round(v)))

    def swipe(self, key: str, x1: float, y1: float, x2: float, y2: float,
              duration_ms: int) -> tuple[int, int, int, int, int]:
        """Fresh swipe: new start point, +/-10% length, small sideways drift, new duration."""
        sx, sy = self.point(key, x1, y1)
        scale = self.value(f"{key}:len", 0.90, 1.10, 0.02)
        drift = self.value(f"{key}:drift", -6.0, 6.0, 1.0)
        dx, dy = (x2 - x1) * scale, (y2 - y1) * scale
        length = math.hypot(dx, dy) or 1.0
        px, py = -dy / length, dx / length          # unit vector perpendicular to the swipe
        ex = min(max(int(round(sx + dx + px * drift)), 0), CANON_W - 1)
        ey = min(max(int(round(sy + dy + py * drift)), 0), CANON_H - 1)
        dur = int(round(self.value(f"{key}:dur", duration_ms * 0.8, duration_ms * 1.25, 4)))
        return sx, sy, ex, ey, max(60, dur)
