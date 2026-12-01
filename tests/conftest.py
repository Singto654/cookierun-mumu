import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crbot.humanize import Humanizer  # noqa: E402
from crbot.settings import HumanizeSettings, Settings  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def human(clock):
    return Humanizer(HumanizeSettings(), rng=random.Random(1234), sleep=clock.sleep, clock=clock.now)


class FakeDevice:
    """Records every input; frames come from a scripted list."""
    def __init__(self, frames=None):
        self.frames = list(frames or [])
        self.taps, self.holds, self.swipes, self.backs = [], [], [], 0
        self.presses, self.releases = [], []
        self.shell_resets = 0

    def frame(self):
        return self.frames.pop(0) if self.frames else None

    def tap(self, key, x, y, hw=None, hh=None):
        self.taps.append((key, x, y))
        return (x, y)

    def hold(self, x, y, ms):
        self.holds.append((x, y, ms))

    def press(self, x, y):
        self.presses.append((x, y))

    def release(self, x, y):
        self.releases.append((x, y))

    def swipe(self, key, x1, y1, x2, y2, ms):
        self.swipes.append((key, x1, y1, x2, y2, ms))

    def back(self):
        self.backs += 1

    def reset_shell(self):
        self.shell_resets += 1


@pytest.fixture
def fake_device():
    return FakeDevice()


@pytest.fixture
def settings():
    return Settings()
