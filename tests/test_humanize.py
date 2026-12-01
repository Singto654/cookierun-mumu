"""The user's rule: never the same tap point round to round, pauses >= 1 s that never repeat."""
import math
import random

from crbot.humanize import Humanizer
from crbot.settings import HumanizeSettings


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def test_points_stay_inside_box_and_never_repeat_recent(human):
    hs = HumanizeSettings()
    pts = [human.point("start", 955, 650) for _ in range(500)]
    for x, y in pts:
        assert abs(x - 955) <= hs.tap_half_px and abs(y - 650) <= hs.tap_half_px
    for i, p in enumerate(pts):
        for q in pts[max(0, i - hs.history):i]:
            assert _dist(p, q) >= hs.min_point_gap_px, (i, p, q)


def test_consecutive_points_never_identical_even_in_tiny_box(human):
    pts = [human.point("tiny", 100, 100, 1, 1) for _ in range(200)]
    assert all(a != b for a, b in zip(pts, pts[1:]))


def test_points_are_spread_not_a_fixed_offset(human):
    pts = {human.point("play", 895, 620) for _ in range(200)}
    assert len(pts) > 100


def test_buttons_have_independent_histories(human):
    human.point("a", 500, 300)
    human.point("b", 900, 300)
    assert len(human.recent_points("a")) == 1
    assert len(human.recent_points("b")) == 1


def test_points_clamped_to_screen(human):
    for _ in range(100):
        x, y = human.point("edge", 2, 718)
        assert 0 <= x < 1280 and 0 <= y < 720


def test_tap_pauses_respect_floor_and_never_repeat(human, clock):
    hs = HumanizeSettings()
    vals = [human.pause() for _ in range(300)]
    assert all(hs.delay_min_s <= v <= hs.delay_max_s for v in vals)
    assert all(abs(a - b) >= hs.min_delay_gap_s for a, b in zip(vals, vals[1:]))
    assert len({round(v, 3) for v in vals}) > 250
    assert math.isclose(sum(clock.slept), sum(vals), rel_tol=1e-9)


def test_short_pause_request_still_waits_at_least_one_second(human):
    for _ in range(50):
        assert human.pause(0.1, 0.3) >= 1.0


def test_pause_stops_early_when_asked(human, clock):
    human.sleep(30, should_stop=lambda: len(clock.slept) >= 2)
    assert len(clock.slept) == 2


def test_press_and_hold_durations_vary(human):
    presses = [human.press_ms() for _ in range(100)]
    assert all(45 <= p <= 120 for p in presses)
    assert all(a != b for a, b in zip(presses, presses[1:]))
    holds = [human.hold_ms(100) for _ in range(100)]
    assert all(85 <= h <= 115 for h in holds)


def test_swipes_vary(human):
    s = [human.swipe("lb", 435, 320, 435, 920, 150) for _ in range(30)]
    assert len({(a, b) for a, b, *_ in s}) == 30          # fresh start point every time
    assert len({d for *_, d in s}) > 10                    # fresh duration


def test_value_keeps_gap_from_previous():
    h = Humanizer(HumanizeSettings(), rng=random.Random(7))
    vals = [h.value("k", 30, 60, 0.5) for _ in range(200)]
    assert all(30 <= v <= 60 for v in vals)
    assert all(abs(a - b) >= 0.5 for a, b in zip(vals, vals[1:]))
