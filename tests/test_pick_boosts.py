"""'Pick desired Boosts!' dialog — checked against two REAL MuMu screenshots:
pick_boosts_none.png (nothing selected, Multi-Buy grey) and
pick_boosts_double_coins.png (Double Coins ticked, Multi-Buy green)."""
from pathlib import Path

import cv2
import pytest

from crbot import coords
from crbot.actions import Actions
from crbot.detection import Detector, multi_buy_enabled, radio_is_empty

FIX = Path(__file__).parent / "fixtures"
NONE = cv2.imread(str(FIX / "pick_boosts_none.png"))
DC = cv2.imread(str(FIX / "pick_boosts_double_coins.png"))


@pytest.fixture(scope="module")
def det():
    return Detector()


def test_dialog_is_detected(det):
    assert det.detect_stage(NONE) == "PICK_BOOSTS"
    assert det.detect_stage(DC) == "PICK_BOOSTS"


def test_radio_states_on_real_screens(det):
    assert all(radio_is_empty(det, NONE, n) for n in coords.BOOST_RADIOS)
    assert not radio_is_empty(det, DC, "Double Coins")
    assert all(radio_is_empty(det, DC, n) for n in coords.BOOST_RADIOS if n != "Double Coins")


def test_multi_buy_enabled_only_after_a_pick():
    assert not multi_buy_enabled(NONE)
    assert multi_buy_enabled(DC)


def test_radio_order_matches_boost_names():
    assert coords.BOOST_RADIOS["Double Coins"] == (284, 175)
    assert coords.BOOST_RADIOS["+15% Score Bonus"] == (666, 175)
    assert coords.BOOST_RADIOS["2 Pit Lifts"] == (284, 422)
    assert coords.BOOST_RADIOS["Magnetic Aura"] == (666, 373)


class DialogDevice:
    """Shows NONE until the Double Coins radio is tapped, then DC."""
    def __init__(self):
        self.taps = []
        self.picked = False

    def frame(self):
        return DC if self.picked else NONE

    def tap(self, key, x, y, hw=None, hh=None):
        self.taps.append(key)
        if key == "radio:Double Coins":
            self.picked = not self.picked
        return (x, y)


def test_select_only_boost_ticks_the_wanted_one(human, settings, det):
    dev = DialogDevice()
    act = Actions(dev, human, det, settings, log=lambda *_: None)
    assert act.select_only_boost("Double Coins") is True
    assert dev.taps == ["radio:Double Coins"]


def test_select_only_boost_unticks_others_first(human, settings, det):
    dev = DialogDevice()
    dev.picked = True                                   # Double Coins already ticked
    act = Actions(dev, human, det, settings, log=lambda *_: None)
    act.select_only_boost("Magnetic Aura", attempts=1)
    assert dev.taps[:2] == ["radio:Double Coins", "radio:Magnetic Aura"]


def test_already_correct_selection_taps_nothing(human, settings, det):
    dev = DialogDevice()
    dev.picked = True
    act = Actions(dev, human, det, settings, log=lambda *_: None)
    assert act.select_only_boost("Double Coins") is True
    assert dev.taps == []


def test_purchase_ticks_then_multi_buys(human, settings, det):
    dev = DialogDevice()
    act = Actions(dev, human, det, settings, log=lambda *_: None)
    act.purchase_desired_random_boost(coords.BOOSTS["Double Coins"], "Double Coins", timeout_s=0.0)
    assert dev.taps[:4] == ["random_boost_item", "multi_purchase", "radio:Double Coins", "multi_buy"]
