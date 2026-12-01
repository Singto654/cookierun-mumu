from crbot.gestures import SlideHold, jump
from crbot.settings import AiSettings


def test_jump_uses_fresh_point_and_hold(fake_device, human):
    ai = AiSettings()
    for _ in range(20):
        jump(fake_device, human, ai)
    pts = [(x, y) for x, y, _ in fake_device.holds]
    assert all(a != b for a, b in zip(pts, pts[1:]))
    assert all(abs(x - ai.jump_button[0]) <= ai.button_half_px for x, _ in pts)
    assert len({ms for *_, ms in fake_device.holds}) > 5


def test_slide_hold_press_and_release(fake_device, human):
    ai = AiSettings(slide_min_hold_s=0.0, slide_grace_s=0.2)
    sh = SlideHold(ai.slide_grace_s, ai.slide_min_hold_s)
    sh.update(fake_device, human, ai, True, now=0.0)
    sh.update(fake_device, human, ai, True, now=0.1)
    assert len(fake_device.presses) == 1 and sh.held
    sh.update(fake_device, human, ai, False, now=0.5)
    assert not sh.held and len(fake_device.releases) == 1


def test_min_hold_protects_slide(fake_device, human):
    ai = AiSettings(slide_min_hold_s=1.5)
    sh = SlideHold(0.1, 1.5)
    sh.update(fake_device, human, ai, True, now=0.0)
    sh.update(fake_device, human, ai, False, now=0.5)
    assert sh.held and sh.protecting(now=0.5)
    sh.update(fake_device, human, ai, False, now=1.6)
    assert not sh.held


def test_force_release_always_lifts(fake_device, human):
    ai = AiSettings()
    sh = SlideHold()
    sh.force_release(fake_device, ai)
    assert fake_device.releases == [ai.slide_button]
