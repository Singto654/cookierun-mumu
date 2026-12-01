"""Purchase page speed: the Multi-Buy result banner must be seen at once (user's real screen)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from crbot import coords
from crbot.actions import Actions
from crbot.bot import Bot, LoopState
from crbot.detection import Detector
from crbot.settings import build_settings

FIX = Path(__file__).parent / "fixtures"


def _pad1280(img):
    h, w = img.shape[:2]
    return np.pad(img, ((0, 0), (0, 1280 - w), (0, 0))) if w < 1280 else img


RESULT = _pad1280(cv2.imread(str(FIX / "random_boost_double_coins.png")))   # after Multi-Buy
DIALOG = cv2.imread(str(FIX / "pick_boosts_double_coins.png"))              # Double Coins ticked


@pytest.fixture(scope="module")
def det():
    return Detector()


def test_banner_found_with_new_region_not_with_original(det):
    tpl = coords.BOOSTS["Double Coins"]
    assert det.detect_templates(RESULT, tpl, coords.RANDOM_BOOST_REGION)
    assert not det.detect_templates(RESULT, tpl, (701, 505, 1091, 578))   # the old bug


class ShopDevice:
    def __init__(self):
        self.state = "shop"
        self.taps = []

    def frame(self):
        return {"shop": RESULT * 0, "dialog": DIALOG, "result": RESULT}[self.state]

    def tap(self, key, x, y, hw=None, hh=None):
        self.taps.append(key)
        if key == "multi_purchase":
            self.state = "dialog"
        elif key == "multi_buy":
            self.state = "result"
        return (x, y)


def test_multi_buy_returns_as_soon_as_boost_is_shown(human, settings, det, clock):
    dev = ShopDevice()
    act = Actions(dev, human, det, settings, log=lambda *_: None)
    t0 = clock.now()
    ok = act.purchase_desired_random_boost(coords.BOOSTS["Double Coins"], "Double Coins")
    assert ok is True
    assert dev.taps == ["random_boost_item", "multi_purchase", "multi_buy"]
    assert clock.now() - t0 < 3 * 2.5 + 3          # 3 tap pauses + a poll or two, not 30 s


class NoStage:
    def detect_stage(self, *a, **k):
        return None

    def detect_templates(self, *a, **k):
        return []


def test_use_only_skips_buying(fake_device, human):
    s = build_settings({"features": {"fast_start": True, "fast_start_buy": False,
                                     "cookie_relay": True, "cookie_relay_buy": False}})
    bot = Bot(s, log=lambda *_: None, human=human)
    bot.dev = fake_device
    bot.act = Actions(fake_device, human, NoStage(), s, log=lambda *_: None)
    bot._on_purchase_item(LoopState(), None)
    assert [t[0] for t in fake_device.taps] == ["play"]


def test_buy_modes_parse_and_default_to_buy_when_empty():
    f = build_settings({}).features
    assert f.fast_start_buy == "auto" and f.cookie_relay_buy == "auto"
    f = build_settings({"features": {"fast_start_buy": True, "cookie_relay_buy": "never"}}).features
    assert f.fast_start_buy == "always" and f.cookie_relay_buy == "never"
