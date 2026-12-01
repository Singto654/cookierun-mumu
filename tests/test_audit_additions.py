"""Pieces added after the feature audit (things one project had and the merge still lacked)."""
import os
import re

import numpy as np

import main as main_mod
from crbot import coords, gameplay
from crbot import sandbox
from crbot.actions import Actions
from crbot.bot import Bot, LoopState
from crbot.gestures import ACTION_JUMP, ACTION_NOOP, ACTION_SLIDE
from crbot.overlay import SKILL_STATE, WarningLatch, channeling_score, state_for_action, state_for_frame
from crbot.policies.rule_based import ActionDecision
from crbot.settings import AiSettings, build_settings
from crbot.sysutil import LockError, SerialLock, TimestampLog, keep_awake


# ---------------------------------------------------------------- B: timestamps / A: log file
def test_timestamp_log_prefixes_and_writes_file(tmp_path):
    seen = []
    log = TimestampLog(seen.append, str(tmp_path))
    log("hello")
    assert re.match(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] hello$", seen[0])
    with open(log.path, encoding="utf-8") as fh:
        assert fh.read().strip() == seen[0]


# ---------------------------------------------------------------- A: device lock / keep awake
def test_serial_lock_blocks_a_second_live_owner(tmp_path):
    lock = SerialLock("127.0.0.1:16384", str(tmp_path))
    with open(lock.path, "w") as fh:
        fh.write(str(os.getppid()))                    # a live process that is not us
    try:
        lock.acquire()
        raised = False
    except LockError:
        raised = True
    assert raised


def test_serial_lock_takes_over_stale_and_releases(tmp_path):
    lock = SerialLock("127.0.0.1:16384", str(tmp_path))
    with open(lock.path, "w") as fh:
        fh.write("999999")                              # dead PID
    lock.acquire()
    with open(lock.path) as fh:
        assert fh.read() == str(os.getpid())
    lock.release()
    assert not os.path.exists(lock.path)


def test_keep_awake_toggles():
    keep_awake(True)
    keep_awake(False)


# ---------------------------------------------------------------- B: Any boost / Reload first
def _bot(fake_device, human, settings):
    bot = Bot(settings, log=lambda *_: None, human=human)
    bot.dev = fake_device
    bot.act = Actions(fake_device, human, bot.det, settings, log=lambda *_: None)
    return bot


class _NoStage:
    def detect_stage(self, *a, **k):
        return None

    def detect_templates(self, *a, **k):
        return []


def test_any_boost_buys_one_random_boost(fake_device, human):
    s = build_settings({"features": {"desired_boost": "any"}})
    assert s.buy_any_boost and s.desired_boost_templates is None
    bot = _bot(fake_device, human, s)
    bot.act.det = _NoStage()
    bot._on_purchase_item(LoopState(), None)
    assert [t[0] for t in fake_device.taps] == ["random_boost_item", "purchase", "play"]


def test_connection_lost_tries_reload_before_restart(fake_device, human, settings):
    bot = _bot(fake_device, human, settings)
    bot.act.det = _NoStage()                            # reload worked: screen gone
    restarts = []
    bot._restart_game = lambda st, reason: restarts.append(reason)
    bot._on_connection_lost(LoopState(), None)
    assert [t[0] for t in fake_device.taps] == ["connection_lost_reload"]
    assert restarts == []


def test_connection_lost_restarts_when_reload_fails(fake_device, human, settings):
    class Still:
        def detect_stage(self, f, names=None, exclude=None):
            return "CONNECTION_LOST"
    fake_device.frames = [np.zeros((720, 1280, 3), np.uint8)] * 4
    bot = _bot(fake_device, human, settings)
    bot.act.det = Still()
    restarts = []
    bot._restart_game = lambda st, reason: restarts.append(reason)
    bot._on_connection_lost(LoopState(), None)
    assert len(restarts) == 1


# ---------------------------------------------------------------- A: unknown settled -> BACK
NOISE = np.random.default_rng(3).integers(0, 255, (720, 1280, 3), dtype=np.uint8)


def test_unknown_settled_screen_gets_back_max_three(fake_device, human, settings):
    bot = _bot(fake_device, human, settings)
    st = LoopState(group="POST_GAME")
    t = 1000.0
    for _ in range(12):
        bot._maybe_back_unknown(st, NOISE, t)
        t += 45.0
    assert fake_device.backs == 3


def test_no_unknown_back_in_run_or_after_restart(fake_device, human, settings):
    bot = _bot(fake_device, human, settings)
    st = LoopState(group="IN_GAME")
    for k in range(6):
        bot._maybe_back_unknown(st, NOISE, 1000.0 + 45 * k)
    st = LoopState(group="PRE_GAME", quiet_until=5000.0)
    for k in range(6):
        bot._maybe_back_unknown(st, NOISE, 1000.0 + 45 * k)
    assert fake_device.backs == 0


def test_no_unknown_back_on_blank_capture(fake_device, human, settings):
    bot = _bot(fake_device, human, settings)
    st = LoopState(group="PRE_GAME")
    blank = np.zeros((720, 1280, 3), np.uint8)
    for k in range(6):
        bot._maybe_back_unknown(st, blank, 1000.0 + 45 * k)
    assert fake_device.backs == 0


# ---------------------------------------------------------------- A: stall tap in AI runs
def test_frozen_run_gets_stall_taps(fake_device, human, clock, monkeypatch):
    class Agent:
        def __init__(self, cfg):
            pass

        def reset(self):
            pass

        def decide(self, frame):
            return ActionDecision(ACTION_NOOP, "clear")

    class Cap:
        def frame(self):
            return np.full((90, 160, 3), 77, np.uint8)  # never changes

    monkeypatch.setattr(gameplay, "StreamingRuleBasedAgent", Agent)
    monkeypatch.setattr(gameplay, "time", type("T", (), {
        "monotonic": staticmethod(clock.now), "sleep": staticmethod(clock.sleep)}))
    stage, _ = gameplay.play_run(fake_device, Cap(), human, _NoStage(), AiSettings(),
                                 ["GAME_COMPLETE"], log=lambda *_: None, max_s=30.0)
    stalls = [t for t in fake_device.taps if t[0] == "stall"]
    assert stage is None
    assert len(stalls) == gameplay.STALL_MAX_TAPS


# ---------------------------------------------------------------- A: sandbox + overlay
def test_sandbox_policy_collects_all_coins_without_damage():
    stats = sandbox.run(("coin", "low", "coin", "overhead", "coin"))
    assert stats.coins == 3 and stats.damage == 0
    assert stats.actions == (ACTION_NOOP, ACTION_JUMP, ACTION_NOOP, ACTION_SLIDE, ACTION_NOOP)


def test_overlay_states_and_latch():
    assert state_for_action(ACTION_JUMP).text == "JUMP"
    assert state_for_action(ACTION_SLIDE).text == "SLIDE"
    assert state_for_action(ACTION_NOOP).visible is False
    assert state_for_action(ACTION_NOOP, show_noop=True).text == "READY"
    latch = WarningLatch(hold_ms=200)
    assert latch.update(state_for_action(ACTION_JUMP), now=1.0).text == "JUMP"
    assert latch.update(state_for_action(ACTION_NOOP), now=1.1).text == "JUMP"
    assert latch.update(state_for_action(ACTION_NOOP), now=1.3).visible is False


def test_overlay_channeling_suppresses_prompts():
    yellow = np.zeros((100, 100, 3), np.uint8)
    yellow[:, :] = (0, 220, 255)
    assert channeling_score(yellow) > 0.9
    assert state_for_frame(yellow, ActionDecision(ACTION_JUMP, "x")) == SKILL_STATE


# ---------------------------------------------------------------- B: startup questions
def test_ask_options_like_original_bot():
    answers = iter(["y", "n", "y", "1", "y"])
    ov = main_mod.ask_options(ask=lambda _p: next(answers), out=lambda *_: None)
    assert ov["features"] == {"fast_start": True, "cookie_relay": False,
                              "desired_boost": coords.ANY_BOOST, "relic": True}
    answers = iter(["n", "y", "y", "99", "2", "n"])
    ov = main_mod.ask_options(ask=lambda _p: next(answers), out=lambda *_: None)
    assert ov["features"]["desired_boost"] == list(coords.BOOSTS)[0]
    assert build_settings(ov).features.desired_boost == "Double Coins"
