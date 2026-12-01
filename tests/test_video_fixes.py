"""Fixes for what the user's 2026-12-01 recording showed (one test group per finding)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from crbot import coords
from crbot.actions import Actions
from crbot.bot import Bot, LoopState
from crbot.detection import Detector, tile_has_price
from crbot.gestures import SlideHold
from crbot.learn import dataset as ds
from crbot.settings import AiSettings, TEMPLATE_DIR, build_settings

FIX = Path(__file__).parent / "fixtures"
STOCK = cv2.imread(str(FIX / "purchase_stock.png"))   # live: fast start 3, relay 7, random 1,200


@pytest.fixture(scope="module")
def det():
    return Detector()


def _canvas(stage):
    c = np.random.default_rng(0).integers(0, 40, (720, 1280, 3), dtype=np.uint8)
    tpl = cv2.imread(str(TEMPLATE_DIR / coords.STAGE_TEMPLATES[stage][0]), cv2.IMREAD_COLOR)
    x1, y1, _, _ = coords.STAGE_REGIONS[stage]
    c[y1:y1 + tpl.shape[0], x1:x1 + tpl.shape[1]] = tpl
    return c


MENU, LEVEL_UP = _canvas("MAINMENU"), _canvas("LEVEL_UP")


# ---------------------------------------------------------------- buying with stock left
def test_price_tag_vs_stock_on_real_screen(det):
    assert not tile_has_price(det, STOCK, coords.ITEM_TILES["fast_start"])     # shows "3"
    assert not tile_has_price(det, STOCK, coords.ITEM_TILES["cookie_relay"])   # shows "7"
    assert tile_has_price(det, STOCK, coords.ITEM_TILES["random_boost"])       # 1,200 tag
    for n in coords.BOOST_TILES:                                               # 800 tags
        assert tile_has_price(det, STOCK, coords.BOOST_TILES[n])


class Dev:
    def __init__(self, frames):
        self.frames = list(frames)
        self.taps = []

    def frame(self):
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    def tap(self, key, x, y, hw=None, hh=None):
        self.taps.append(key)
        return (x, y)


def _bot(dev, human, s=None):
    s = s or build_settings({})
    bot = Bot(s, log=lambda *_: None, human=human)
    bot.dev = dev
    bot.act = Actions(dev, human, bot.det, s, log=lambda *_: None)
    return bot


def test_auto_buy_skips_when_stock_left(human):
    dev = Dev([STOCK])
    bot = _bot(dev, human)
    bot._maybe_buy("fast_start", "auto", bot.act.purchase_fast_start)
    bot._maybe_buy("cookie_relay", "auto", bot.act.purchase_cookie_relay)
    assert dev.taps == []
    bot._maybe_buy("fast_start", "always", bot.act.purchase_fast_start)
    assert dev.taps == ["fast_start_item", "purchase"]


# ---------------------------------------------------------------- popups after a run
def test_post_game_group_has_the_popups_that_follow_a_run():
    post = coords.DETECTION_GROUPS["POST_GAME"]
    for s in ("LEVEL_UP", "CONGRATULATIONS", "MYSTERY_BOX", "RELIC_CLAIM"):
        assert s in post
    assert post[-1] == "MAINMENU"
    assert max(coords.DETECTION_RECOVERY_SCAN_INTERVAL.values()) <= 10


# ---------------------------------------------------------------- main menu waits
def test_menu_wait_aborts_when_a_popup_appears(human):
    dev = Dev([MENU, MENU, LEVEL_UP])
    bot = _bot(dev, human)
    st = LoopState(last_stage="MAINMENU")
    assert bot._menu_wait(st, 30.0, "test") is False
    assert st.last_stage is None


def test_menu_wait_completes_on_a_quiet_menu(human, clock):
    bot = _bot(Dev([MENU]), human)
    t0 = clock.now()
    assert bot._menu_wait(LoopState(), 5.0, "test") is True
    assert 5.0 <= clock.now() - t0 < 6.0


def test_back_from_run_switches_group_without_pausing(human, clock):
    bot = _bot(Dev([MENU]), human)
    st = LoopState(group="POST_GAME", last_stage="MAINMENU")
    t0 = clock.now()
    bot._on_mainmenu(st, MENU)
    assert st.group == "PRE_GAME" and st.last_stage is None and clock.now() == t0


def test_start_never_tapped_through_a_popup(human):
    s = build_settings({"features": {"wait_between_games_s": [1, 2], "lives": False,
                                     "session_reset": False}})
    dev = Dev([MENU] * 6 + [LEVEL_UP])       # popup covers the menu right at the end
    bot = _bot(dev, human, s)
    st = LoopState(is_first_game=False, last_lives=1e18, session_start=1e18)
    bot._on_mainmenu(st, MENU)
    assert "start" not in dev.taps


def test_wait_resumes_after_the_popup_instead_of_restarting(human, clock):
    s = build_settings({"features": {"wait_between_games_s": [20, 21], "lives": False,
                                     "session_reset": False}})
    bot = _bot(Dev([MENU]), human, s)
    st = LoopState(is_first_game=False, start_after=clock.now() + 3.0)
    bot._on_mainmenu(st, MENU)                          # only the remaining ~3 s, not 20 s
    assert "start" in bot.dev.taps


# ---------------------------------------------------------------- AI behaviour
def test_slide_is_released_after_max_hold(fake_device, human):
    ai = AiSettings(slide_min_hold_s=0.0)
    sh = SlideHold(0.4, 0.0, max_hold_s=3.0, regrip_s=0.25)
    sh.update(fake_device, human, ai, True, now=0.0)
    sh.update(fake_device, human, ai, True, now=2.9)
    assert sh.held
    sh.update(fake_device, human, ai, True, now=3.1)
    assert not sh.held and len(fake_device.releases) == 1
    sh.update(fake_device, human, ai, True, now=3.2)        # regrip gap: no instant re-press
    assert not sh.held
    sh.update(fake_device, human, ai, True, now=3.5)
    assert sh.held and len(fake_device.presses) == 2


def _run(root, name, source, survival):
    w = ds.RunWriter(root, name, source, 30.0)
    w.add_frame(np.zeros((720, 1280, 3), np.uint8))
    return w.close(survival_s=survival)


def test_short_bot_runs_are_not_learned_from(tmp_path):
    _run(tmp_path, "human_a", "human", 60)
    _run(tmp_path, "self_short", "self", 20)
    _run(tmp_path, "self_good", "self", 55)
    names = {r["name"] for r in ds.training_runs(ds.list_runs(tmp_path), 0.8)}
    assert names == {"human_a", "self_good"}


def test_self_learner_drops_a_short_run_at_once(tmp_path):
    from crbot.learn.record import SelfLearner
    _run(tmp_path, "human_a", "human", 60)
    p = _run(tmp_path, "self_short", "self", 20)
    sl = SelfLearner(build_settings({}), log=lambda *_: None, runs_root=tmp_path)
    sl.on_run_saved(p)
    assert sl.new_runs == 0 and not Path(p).exists()


# ---------------------------------------------------------------- coin spend shown up front
def test_spend_estimate(human):
    s = build_settings({"features": {"fast_start": True, "cookie_relay": True,
                                     "cookie_relay_buy": "always", "desired_boost": "Double Coins",
                                     "boost_tiles": {"pocket_watch": "on", "double_xp": "on"}}})
    lo, hi, parts = _bot(Dev([MENU]), human, s).spend_estimate()
    assert lo == 3000 + 1200 + 800 + 800
    assert hi == lo + 1600
