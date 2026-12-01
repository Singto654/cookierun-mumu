"""Number and mystery-box readouts (from the user's CookieRun_Bot_Ready_To_Share detection.py).

  result_coins / result_xp — digits on the Result (GAME_COMPLETE) screen
  item_stock               — the white count badge on the Fast Start / Cookie Relay tiles
  box_grades               — mystery boxes on screen classified wood / silver / gold / rainbow
All work on the canonical 1280x720 frame with templates/digits/0-9.png.
"""
from __future__ import annotations
from functools import lru_cache
import os

import cv2
import numpy as np

from .settings import TEMPLATE_DIR

BOX_GRADES = {"wood": "BOX_WOOD.png", "silver": "BOX_SILVER.png", "gold": "BOX_GOLD.png",
              "rainbow": "BOX_RAINBOW.png"}
STOCK_CROPS = {"fast_start": (235, 525, 310, 565), "cookie_relay": (385, 525, 460, 565)}
RESULT_COINS_CROP = (750, 360, 1150, 450)
RESULT_XP_CROP = (750, 440, 1150, 520)


@lru_cache(maxsize=1)
def _digits() -> dict:
    out = {}
    for d in "0123456789":
        p = os.path.join(str(TEMPLATE_DIR), "digits", f"{d}.png")
        if os.path.isfile(p):
            out[d] = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return out


@lru_cache(maxsize=8)
def _tpl(name: str, gray: bool = False):
    p = os.path.join(str(TEMPLATE_DIR), name)
    return cv2.imread(p, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR) if os.path.isfile(p) else None


def _read_digits(binary, min_h, max_h, min_w, max_w, min_x=0) -> int | None:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = sorted(b for b in (cv2.boundingRect(c) for c in contours)
                   if min_h <= b[3] <= max_h and min_w <= b[2] <= max_w and b[0] >= min_x)
    digits = _digits()
    if not boxes or not digits:
        return None
    s = ""
    for x, y, w, h in boxes:
        ch = binary[y:y + h, x:x + w]
        s += max(digits, key=lambda d: float(cv2.matchTemplate(
            ch, cv2.resize(digits[d], (w, h)), cv2.TM_CCOEFF_NORMED)[0][0]))
    return int(s) if s else None


def _result_number(frame, crop) -> int | None:
    x0, y0, x1, y1 = crop
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 125, 255, cv2.THRESH_BINARY_INV)
    return _read_digits(th, 16, 38, 4, 34, min_x=180)


def result_coins(frame) -> int | None:
    return _result_number(frame, RESULT_COINS_CROP)


def result_xp(frame) -> int | None:
    return _result_number(frame, RESULT_XP_CROP)


def item_stock(frame, item: str) -> int:
    """Count badge on the tile (0 when there is no badge = price tag shown)."""
    x0, y0, x1, y1 = STOCK_CROPS[item]
    mask = cv2.inRange(frame[y0:y1, x0:x1], (215, 215, 215), (255, 255, 255))
    return _read_digits(mask, 14, 30, 4, 25) or 0


def box_grades(frame) -> list[str]:
    """Mystery boxes visible on screen, left to right, by grade."""
    h, w = frame.shape[:2]
    y1, y2, x1, x2 = int(h * 0.20), int(h * 0.75), int(w * 0.15), int(w * 0.85)
    area = frame[y1:y2, x1:x2]
    tpls = {g: t for g, f in BOX_GRADES.items() if (t := _tpl(f)) is not None}
    matches = []
    for g, t in tpls.items():
        for s in (0.95, 1.0, 1.05, 1.1, 1.15):
            ts = t if s == 1.0 else cv2.resize(t, None, fx=s, fy=s)
            if ts.shape[0] > area.shape[0] or ts.shape[1] > area.shape[1]:
                continue
            res = cv2.matchTemplate(area, ts, cv2.TM_CCOEFF_NORMED)
            for yy, xx in zip(*np.where(res >= 0.60)):
                matches.append((float(res[yy, xx]), int(xx + x1), int(yy + y1), ts.shape[1], ts.shape[0]))
    kept = []
    for score, x, y, bw, bh in sorted(matches, reverse=True):
        if any(abs(x - k[0]) < 120 and abs(y - k[1]) < 120 for k in kept):
            continue
        crop = frame[y:y + bh, x:x + bw]
        if crop.size == 0:
            continue
        grade = max(tpls, key=lambda g: float(cv2.matchTemplate(
            crop, cv2.resize(tpls[g], (crop.shape[1], crop.shape[0])), cv2.TM_CCOEFF_NORMED)[0][0]))
        kept.append((x, y, grade))
    return [g for _, _, g in sorted(kept)]


def result_has_box(frame) -> bool:
    """Result screen shows the 'mystery box obtained' badge."""
    t = _tpl("RESULT_BOX_BADGE.png", gray=True)
    if t is None:
        return False
    h, w = frame.shape[:2]
    area = cv2.cvtColor(frame[int(h * 0.35):int(h * 0.55), int(w * 0.55):int(w * 0.85)], cv2.COLOR_BGR2GRAY)
    if area.shape[0] < t.shape[0] or area.shape[1] < t.shape[1]:
        return False
    return float(cv2.minMaxLoc(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED))[1]) >= 0.8
