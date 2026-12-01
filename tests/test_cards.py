"""'Find the jumping card' solver on synthetic boards (real ANTI_BOT template + real Detector)."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from crbot import cards as cards_mod
from crbot import coords
from crbot.cards import CardSolver, card_pair, jumping_pick
from crbot.detection import Detector
from crbot.device import AdbDevice
from crbot.settings import CardSettings, TEMPLATE_DIR

DECOY = np.random.default_rng(11).integers(0, 255, (241, 183, 3), dtype=np.uint8)
ANSWER = np.random.default_rng(22).integers(0, 255, (241, 183, 3), dtype=np.uint8)


def _paste(canvas, stage):
    tpl = cv2.imread(str(TEMPLATE_DIR / coords.STAGE_TEMPLATES[stage][0]), cv2.IMREAD_COLOR)
    x1, y1, _, _ = coords.STAGE_REGIONS[stage]
    canvas[y1:y1 + tpl.shape[0], x1:x1 + tpl.shape[1]] = tpl


def board(answers=(1, 4), all_same=False, extra_stage=None):
    canvas = np.random.default_rng(0).integers(0, 40, (720, 1280, 3), dtype=np.uint8)
    _paste(canvas, "ANTI_BOT")
    if extra_stage:
        _paste(canvas, extra_stage)
    for k, (x, y, w, h) in enumerate(coords.CARD_BOXES):
        canvas[y:y + h, x:x + w] = ANSWER if (k in answers and not all_same) else DECOY
    return canvas


def test_card_pair_finds_the_two_answers():
    i, j, margin = card_pair(board((1, 4)))
    assert {i, j} == {1, 4}
    assert margin >= 3.0


def test_card_pair_low_margin_when_all_cards_match():
    _, _, margin = card_pair(board(all_same=True))
    assert margin < 3.0


def _animated(low=(2, 5), n=10, big=60, small=4):
    rng = np.random.default_rng(5)
    base = board(all_same=True)
    frames = []
    for _ in range(n):
        f = base.copy()
        for k, (x, y, w, h) in enumerate(coords.CARD_BOXES):
            amp = small if k in low else big
            noise = rng.integers(-amp, amp + 1, (h, w, 3))
            f[y:y + h, x:x + w] = np.clip(f[y:y + h, x:x + w].astype(int) + noise, 0, 255)
        frames.append(f)
    return frames


def test_jumping_pick_finds_minority_animation_group():
    assert set(jumping_pick(_animated(low=(2, 5)))) == {2, 5}


def test_jumping_pick_refuses_unclean_split():
    assert jumping_pick(_animated(low=(0, 1, 2))) is None
    assert jumping_pick([board(all_same=True)] * 10) is None     # nothing moves
    assert jumping_pick([board()] * 3) is None                     # too few frames


class BoardDevice(AdbDevice):
    """Real AdbDevice tap path; screen = a card board until `clear_after` taps."""
    def __init__(self, human, frame, clear_after=2):
        super().__init__("adb", "sim:0", human, log=lambda *_: None)
        self.board = frame
        self.blank = np.random.default_rng(1).integers(0, 40, (720, 1280, 3), dtype=np.uint8)
        self.clear_after = clear_after
        self.taps = []

    def _send(self, line):
        pass

    def frame(self):
        return self.board if len(self.taps) < self.clear_after else self.blank

    def tap(self, key, x, y, hw=None, hh=None):
        pt = super().tap(key, x, y, hw, hh)
        self.taps.append((key, pt))
        return pt


@pytest.fixture(autouse=True)
def no_beep(monkeypatch):
    monkeypatch.setattr(cards_mod, "alert_user", lambda: None)


@pytest.fixture(scope="module")
def det():
    return Detector()


def _solver(dev, human, det, clock, **over):
    return CardSolver(dev, human, det, replace(CardSettings(save_boards=False), **over),
                      log=lambda *_: None, clock=clock.now)


def test_confident_board_taps_both_answers_inside_cards(human, det, clock):
    dev = BoardDevice(human, board((1, 4)))
    s = _solver(dev, human, det, clock)
    assert s.handle() is True
    assert [k for k, _ in dev.taps] == ["card2", "card5"]
    for (key, (px, py)) in dev.taps:
        x, y, w, h = coords.CARD_BOXES[int(key[4:]) - 1]
        m = coords.CARD_TAP_MARGIN
        assert x + m - 1 <= px <= x + w - m + 1 and y + m - 1 <= py <= y + h - m + 1
    assert human._last_values["card-between"] >= 1.2
    assert human._last_values["card-round"] >= 4.0


def test_auto_solve_off_never_taps(human, det, clock):
    dev = BoardDevice(human, board((1, 4)), clear_after=0)
    frames = iter([dev.board] * 3)
    dev.frame = lambda: next(frames, dev.blank)
    s = _solver(dev, human, det, clock, auto_solve=False)
    assert s.handle() is True
    assert dev.taps == []


def test_main_menu_on_same_frame_vetoes_taps(human, det, clock):
    dev = BoardDevice(human, board((1, 4), extra_stage="MAINMENU"))
    s = _solver(dev, human, det, clock)
    assert s.handle() is False
    assert dev.taps == []


def test_unclear_board_waits_then_taps_best_guess(human, det, clock):
    dev = BoardDevice(human, board(all_same=True))
    s = _solver(dev, human, det, clock, manual_wait_s=20)
    t0 = clock.now()
    assert s.handle() is False                 # tapped the guess; main loop re-checks
    assert len(dev.taps) == 2
    assert clock.now() - t0 >= 20
    assert s.unblocks == 1


def test_later_unblocks_wait_at_most_60s(human, det, clock):
    dev = BoardDevice(human, board(all_same=True), clear_after=99)
    s = _solver(dev, human, det, clock, manual_wait_s=600)
    s.unblocks = 1
    t0 = clock.now()
    s.wait_manual(guess=(0, 1))
    assert 60 <= clock.now() - t0 < 600
