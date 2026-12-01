"""OpenCV template matching on the canonical 1280x720 frame (from cookierun-classic-bot).

The original odd-card solver (detect_anti_bot_odd_cards) is deliberately NOT ported.
"""
from __future__ import annotations
import os

import cv2
import numpy as np

from . import coords
from .settings import TEMPLATE_DIR


def _normalize_gray(img):
    if img is None or img.dtype != np.uint8:
        return None
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return None


def _crop(img, region):
    if region is None:
        return img
    x1, y1, x2, y2 = region
    return img[y1:y2, x1:x2]


class Detector:
    def __init__(self, template_dir=TEMPLATE_DIR, threshold: float = coords.MATCH_THRESHOLD):
        self.template_dir = str(template_dir)
        self.threshold = threshold
        self._gray: dict[str, np.ndarray | None] = {}

    def _template(self, filename: str):
        if filename not in self._gray:
            path = os.path.join(self.template_dir, filename)
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED) if os.path.isfile(path) else None
            self._gray[filename] = _normalize_gray(img)
        return self._gray[filename]

    def all_template_files(self) -> list[str]:
        files: list[str] = []
        for group in (list(coords.STAGE_TEMPLATES.values()) + list(coords.BOOSTS.values())
                      + list(coords.HELPER_TEMPLATES)):
            for f in group:
                if f not in files:
                    files.append(f)
        return files

    def load(self) -> list[str]:
        """Pre-warm the cache; return the template files that are missing/unreadable."""
        return [f for f in self.all_template_files() if self._template(f) is None]

    def best_score(self, screen, template_files, region=None) -> float:
        gray = _normalize_gray(screen)
        if gray is None:
            return 0.0
        area = _crop(gray, region)
        best = 0.0
        for f in template_files:
            tpl = self._template(f)
            if tpl is None or area.shape[0] < tpl.shape[0] or area.shape[1] < tpl.shape[1]:
                continue
            _, mx, _, _ = cv2.minMaxLoc(cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED))
            best = max(best, float(mx))
        return best

    def detect_templates(self, screen, template_files, region=None):
        """[(x, y, w, h)] of each template that matches (best location per template)."""
        gray = _normalize_gray(screen)
        if gray is None:
            return []
        area = _crop(gray, region)
        ox, oy = (region[0], region[1]) if region is not None else (0, 0)
        out = []
        for f in template_files:
            tpl = self._template(f)
            if tpl is None or area.shape[0] < tpl.shape[0] or area.shape[1] < tpl.shape[1]:
                continue
            _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED))
            if mx >= self.threshold:
                th, tw = tpl.shape[:2]
                out.append((loc[0] + ox, loc[1] + oy, tw, th))
        return out

    def detect_stage(self, screen, stage_names=None, exclude=None):
        gray = _normalize_gray(screen)
        if gray is None:
            return None
        names = list(coords.STAGE_TEMPLATES) if stage_names is None else list(stage_names)
        if exclude:
            names = [s for s in names if s not in exclude]
        for name in names:
            files = coords.STAGE_TEMPLATES.get(name)
            if not files:
                continue
            area = _crop(gray, coords.STAGE_REGIONS.get(name))
            for f in files:
                tpl = self._template(f)
                if tpl is None or area.shape[0] < tpl.shape[0] or area.shape[1] < tpl.shape[1]:
                    continue
                _, mx, _, _ = cv2.minMaxLoc(cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED))
                if mx >= self.threshold:
                    return name
        return None


def radio_is_empty(detector, frame, name: str) -> bool:
    """Pick-desired-Boosts radio for `name` is NOT selected."""
    x, y = coords.BOOST_RADIOS[name]
    score = detector.best_score(frame, coords.BOOST_RADIO_EMPTY_TEMPLATE, (x - 24, y - 24, x + 24, y + 24))
    return score >= coords.BOOST_RADIO_EMPTY_MIN


def multi_buy_enabled(frame) -> bool:
    x1, y1, x2, y2 = coords.MULTI_BUY_BOX
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean()) > coords.MULTI_BUY_MIN_SATURATION


def tile_yellow_share(frame, name: str) -> float:
    x, y, w, h = coords.BOOST_TILES[name]
    hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(((hh >= 18) & (hh <= 34) & (ss > 120) & (vv > 170)).mean())


def tile_checked(frame, name: str) -> bool:
    """'Buy some Boosts!' tile is ticked (yellow background + green check)."""
    return tile_yellow_share(frame, name) > coords.BOOST_TILE_CHECKED_MIN_YELLOW


def tile_has_price(detector, frame, box) -> bool:
    """A shop tile shows a price tag (= no stock left) rather than a count badge."""
    x, y, w, h = box
    score = detector.best_score(frame, coords.PRICE_COIN_TEMPLATE, (x, y + 95, x + 80, y + h))
    return score >= coords.PRICE_COIN_MIN


def snapshot(frame, max_w: int = 160, max_h: int = 90):
    """Cheap downsample for 'did the screen change?' checks (cookierun-classic farm_common)."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    return frame[::max(1, h // max_h), ::max(1, w // max_w)].copy()


def frame_diff(a, b) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 255.0
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


def stage_names_for(group: str, exclude=None) -> list[str]:
    """Grouped detection order (cookierun-classic-bot): always-stages first, except in-game
    where they go last."""
    names: list[str] = []
    if group != "IN_GAME":
        names += [s for s in coords.DETECTION_ALWAYS_STAGES if s not in names]
    names += [s for s in coords.DETECTION_GROUPS[group] if s not in names]
    if group == "IN_GAME":
        names += [s for s in coords.DETECTION_ALWAYS_STAGES if s not in names]
    if exclude:
        names = [s for s in names if s not in exclude]
    return names
