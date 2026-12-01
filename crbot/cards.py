"""'Surprise! Find the jumping card!' solver — the full pipeline from both projects.

Board: 6 cards = 4 identical decoys + 2 identical answer cards.

Per round (cookierun-classic scripts/monitor.py, the tuned version):
  1. settle gate — the card screen must show on 2 consecutive captures, and a main-menu /
     purchase screen on the same frame vetoes it (mis-detect => never tap),
  2. median of 5 captures — removes the animated sparkles,
  3. pair similarity (card_pair) — the 2 answers have the lowest mean NCC to the other
     cards; `margin` = gap between the 2-card and 4-card clusters; margin >= margin_ok -> tap,
  4. temporal frame-diff (jumping_pick) — the cards animate in two synced groups and the
     minority group of 2 is the answer (pair similarity cannot read this variant),
  5. otherwise wait for a human up to `manual_wait_s`, then tap the best guess (boards after
     the first unblock wait at most 60 s); 0 = wait for a human forever.
From cookierun-classic-bot: the card boxes at 1280x720 and tapping anywhere inside a card
(here a fresh humanized point every time). Its own odd-card similarity is the same idea as
step 3 (A's version adds the median, blur, left-biased crop and margin), so it is not
duplicated.
"""
from __future__ import annotations
import os
import time

import cv2
import numpy as np

from . import coords
from .actions import alert_user

# Pair-similarity crop relative to a card centre, LEFT-biased because the mascot covers a
# right-column card's right edge (cookierun-classic: -158..+78 x, +/-185 y at 2560 -> /2).
_PAIR_DX = (-79, 39)
_PAIR_DY = (-92, 92)
_PAIR_SIZE = (72, 108)
# Frame-diff crop (cookierun-classic: +/-190 x, +/-230 y at 2560 -> /2).
_DIFF_HALF = (95, 115)
_SETTLE_POLLS = 2


def card_centers():
    return [(x + w // 2, y + h // 2) for x, y, w, h in coords.CARD_BOXES]


def _crop(frame, cx, cy, dx, dy):
    h, w = frame.shape[:2]
    return frame[max(0, cy + dy[0]):min(h, cy + dy[1]), max(0, cx + dx[0]):min(w, cx + dx[1])]


def card_pair(frame) -> tuple[int, int, float]:
    """(i, j, margin): the two cards least similar to the group. Feed a median frame."""
    crops = []
    for cx, cy in card_centers():
        c = _crop(frame, cx, cy, _PAIR_DX, _PAIR_DY)
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) if c.ndim == 3 else c.astype(np.float32)
        g = cv2.resize(g, _PAIR_SIZE)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        g -= g.mean()
        crops.append(g / (float(np.linalg.norm(g)) + 1e-6))      # unit-norm: dot == NCC
    n = len(crops)
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = float((crops[i] * crops[j]).sum())
    avg = sim.sum(1) / (n - 1)
    order = np.argsort(avg)
    margin = float((avg[order[2]] - avg[order[1]]) * 20)
    return int(order[0]), int(order[1]), margin


def jumping_pick(frames) -> tuple[int, int] | None:
    """Minority animation group of exactly 2 cards, or None when the split is not clean."""
    if len(frames) < 6:
        return None
    hx, hy = _DIFF_HALF
    peaks = []
    for cx, cy in card_centers():
        crops = [cv2.cvtColor(_crop(f, cx, cy, (-hx, hx), (-hy, hy)), cv2.COLOR_BGR2GRAY)
                 .astype(np.float32) for f in frames]
        diffs = [float(np.abs(crops[k] - crops[k - 1]).mean()) for k in range(1, len(crops))]
        peaks.append(max(diffs) if diffs else 0.0)
    order = sorted(range(len(peaks)), key=lambda i: peaks[i])
    _, at = max(((peaks[order[i + 1]] - peaks[order[i]], i) for i in range(len(order) - 1)),
                default=(0.0, -1))
    low = order[:at + 1]
    if len(low) != 2:
        return None
    if peaks[order[at + 1]] < 1.5 * max(peaks[order[at]], 0.05):
        return None
    return low[0], low[1]


class CardSolver:
    def __init__(self, dev, human, detector, cards, log=print, should_stop=None,
                 save_dir: str | None = None, clock=time.monotonic):
        self.dev = dev
        self.human = human
        self.det = detector
        self.c = cards
        self.log = log
        self.should_stop = should_stop
        self.save_dir = save_dir
        self._clock = clock
        self.unblocks = 0

    # ------------------------------------------------------------------ helpers
    def _stopped(self) -> bool:
        return bool(self.should_stop and self.should_stop())

    def _sleep(self, lo: float, hi: float, key: str = "card-poll") -> None:
        self.human.sleep(self.human.value(key, lo, hi, 0.01), self.should_stop)

    def _is_card(self, f) -> bool:
        return f is not None and self.det.detect_stage(f, ["ANTI_BOT"]) == "ANTI_BOT"

    def _vetoed(self, f) -> bool:
        return self.det.detect_stage(f, ["MAINMENU", "PURCHASE_ITEM"]) is not None

    def _grab(self, n: int, gap: float) -> list:
        out = []
        for _ in range(n):
            if self._stopped():
                break
            f = self.dev.frame()
            if f is not None:
                out.append(f)
            self.human.sleep(gap, self.should_stop)
        return out

    def _save(self, frame, rnd: int) -> None:
        if not (self.c.save_boards and self.save_dir) or frame is None:
            return
        try:
            d = os.path.join(self.save_dir, "cards")
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"card_{time.strftime('%Y%m%d_%H%M%S')}_r{rnd}.png"), frame)
        except Exception:
            pass

    def _tap_pair(self, i: int, j: int) -> None:
        boxes = coords.CARD_BOXES
        for n, idx in enumerate((i, j)):
            x, y, w, h = boxes[idx]
            hw, hh = max(5, w // 2 - coords.CARD_TAP_MARGIN), max(5, h // 2 - coords.CARD_TAP_MARGIN)
            pt = self.dev.tap(f"card{idx + 1}", x + w // 2, y + h // 2, hw, hh)
            if n == 0:
                secs = self.human.pause(*self.c.between_taps_s, key="card-between",
                                        should_stop=self.should_stop)
            else:
                secs = self.human.pause(*self.c.after_round_s, key="card-round",
                                        should_stop=self.should_stop)
            self.log(f"   🃏 กดการ์ด {idx + 1} @ {pt[0]},{pt[1]}  ⏳ {secs:.2f}s")

    def _settled(self) -> bool:
        seen = 0
        for _ in range(_SETTLE_POLLS + 2):
            if self._stopped():
                return False
            f = self.dev.frame()
            if self._is_card(f) and not self._vetoed(f):
                seen += 1
                if seen >= _SETTLE_POLLS:
                    return True
            else:
                seen = 0
            self._sleep(0.4, 0.8)
        return False

    # ------------------------------------------------------------------ public
    def handle(self) -> bool:
        """Deal with a card screen. Returns True when the board is gone."""
        alert_user()
        if not self.c.auto_solve:
            self.log("🃏 หน้า 'Find the jumping card' — ปิดแก้อัตโนมัติไว้ รอคุณเลือกเองใน MuMu")
            return self.wait_manual(guess=None, wait_s=0)
        self.log("🃏 หน้า 'Find the jumping card' — เริ่มแก้อัตโนมัติ")
        if not self._settled():
            self.log("🃏 หน้าการ์ดไม่นิ่ง/ตรวจผิด — ไม่กด")
            return False
        for rnd in range(1, self.c.max_rounds + 1):
            if self._stopped():
                return False
            f = self.dev.frame()
            if f is None:
                self._sleep(0.8, 1.2)
                continue
            if not self._is_card(f):
                self.log("✅ หน้าการ์ดหายแล้ว — ทำงานต่อ")
                return True
            if self._vetoed(f):
                self.log("🃏 เห็นหน้าหลักซ้อนอยู่ = ตรวจผิด — ไม่กด")
                return False
            frames = self._grab(5, 0.10)
            if not frames:
                continue
            med = np.median(np.stack(frames), axis=0).astype(np.uint8) if len(frames) > 1 else frames[0]
            self._save(med, rnd)
            i, j, margin = card_pair(med)
            if margin >= self.c.margin_ok:
                self.log(f"🃏 รอบ {rnd}: คู่คำตอบ = การ์ด {i + 1} กับ {j + 1} (margin {margin:.1f})")
                self._tap_pair(i, j)
                continue
            pick = jumping_pick(self._grab(14, 0.30))
            if pick is not None:
                pi, pj = pick
                self.log(f"🃏 รอบ {rnd}: margin {margin:.1f} ต่ำ แต่ดูการขยับแยกกลุ่มได้ชัด "
                         f"→ การ์ด {pi + 1} กับ {pj + 1}")
                self._tap_pair(pi, pj)
                continue
            self.log(f"🃏 รอบ {rnd}: margin {margin:.1f} ต่ำ และดูการขยับแยกไม่ชัด — รอคน "
                     f"(เดาไว้: การ์ด {i + 1} กับ {j + 1})")
            return self.wait_manual(guess=(i, j))
        self.log(f"🃏 ครบ {self.c.max_rounds} รอบแล้วหน้าการ์ดยังอยู่ — หยุดกด รอคุณเลือกเอง")
        return self.wait_manual(guess=None, wait_s=0)

    def wait_manual(self, guess=None, wait_s: float | None = None) -> bool:
        """Wait for the user to clear the board; after `wait_s` (0 = never) tap `guess`."""
        if wait_s is None:
            wait_s = self.c.manual_wait_s
            if wait_s > 0 and self.unblocks >= 1:
                wait_s = min(wait_s, 60.0)
        t0 = last_ping = self._clock()
        clear = 0
        while not self._stopped():
            now = self._clock()
            if wait_s > 0 and guess is not None and now - t0 >= wait_s:
                self.unblocks += 1
                self.log(f"🃏 รอครบ {wait_s:.0f}s ไม่มีคนเลือก — กดตัวที่เดาไว้ "
                         f"(การ์ด {guess[0] + 1} กับ {guess[1] + 1}) ถ้าผิดแค่เสียโบนัสรอบนี้")
                self._tap_pair(*guess)
                return False                 # main loop re-checks the screen
            f = self.dev.frame()
            if f is None:                    # a failed capture is NOT a cleared screen
                self._sleep(0.8, 1.4)
                continue
            if not self._is_card(f):
                clear += 1
                if clear >= 2:
                    self.log("✅ หน้าการ์ดหายแล้ว — ทำงานต่อ")
                    return True
            else:
                clear = 0
            if now - last_ping >= 20.0:
                last_ping = now
                alert_user()
                self.log(f"🃏 รอคุณเลือกการ์ดอยู่ ({(now - t0) / 60:.1f} นาที)")
            self._sleep(0.8, 1.4)
        return False
