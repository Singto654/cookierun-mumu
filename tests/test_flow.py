"""End-to-end loop simulation: real templates + real Detector + a simulated MuMu screen.

MAINMENU -start-> PURCHASE_ITEM -play-> (run) -> GAME_COMPLETE -finish-> MYSTERY_BOX
-open-> MAINMENU -> (wait between games) -start-> ...
"""
import cv2
import numpy as np

from crbot import coords
from crbot.actions import Actions
from crbot.bot import Bot
from crbot.device import AdbDevice
from crbot.settings import TEMPLATE_DIR

TRANSITIONS = {
    ("MAINMENU", "start"): "PURCHASE_ITEM",
    ("PURCHASE_ITEM", "play"): "RUN",
    ("GAME_COMPLETE", "complete_finish"): "MYSTERY_BOX",
    ("MYSTERY_BOX", "mystery_box"): "MAINMENU",
}


TAP_CENTRES = {
    "start": coords.START_BUTTON, "play": coords.PLAY_BUTTON,
    "complete_finish": coords.COMPLETE_FINISH_BUTTON, "mystery_box": coords.ACCEPT_MYSTERY_BOX_BUTTON,
}


def _canvas(stage):
    canvas = np.random.default_rng(0).integers(0, 40, (720, 1280, 3), dtype=np.uint8)
    if stage in coords.STAGE_TEMPLATES:
        tpl = cv2.imread(str(TEMPLATE_DIR / coords.STAGE_TEMPLATES[stage][0]), cv2.IMREAD_COLOR)
        x1, y1, _, _ = coords.STAGE_REGIONS[stage]
        canvas[y1:y1 + tpl.shape[0], x1:x1 + tpl.shape[1]] = tpl
    return canvas


class SimDevice(AdbDevice):
    """The REAL AdbDevice tap path (humanize -> scale -> adb command); only the screen and
    the adb pipe are simulated. Real screen is 1920x1080 to exercise the 1280x720 scaling."""
    def __init__(self, human, run_frames=3):
        super().__init__("adb", "sim:0", human, log=lambda *_: None)
        self._real = (1920, 1080)
        self.state = "MAINMENU"
        self.run_left = run_frames
        self.run_frames = run_frames
        self.taps = []
        self.commands = []
        self.cache = {}

    def _send(self, line):
        self.commands.append(line)

    def frame(self):
        if self.state == "RUN":
            self.run_left -= 1
            if self.run_left <= 0:
                self.state = "GAME_COMPLETE"
                self.run_left = self.run_frames
        if self.state not in self.cache:
            self.cache[self.state] = _canvas(self.state)
        return self.cache[self.state]

    def tap(self, key, x, y, hw=None, hh=None):
        px, py = super().tap(key, x, y, hw, hh)
        self.taps.append((key, px, py))
        self.state = TRANSITIONS.get((self.state, key), self.state)
        return (px, py)


def test_full_cycle_twice(human, settings, clock):
    dev = SimDevice(human)
    bot = Bot(settings, log=lambda *_: None, human=human)
    bot.dev = dev
    bot.act = Actions(dev, human, bot.det, settings, log=lambda *_: None)
    from crbot.bot import LoopState
    import time
    now = time.monotonic()
    st = LoopState(last_detected=now, last_known=now, session_start=now, last_lives=now,
                   cycle_t0=now, session_reset_after=1e9, lives_after=1e9)
    for _ in range(60):
        bot._step(st)
        if bot.metrics.runs() >= 2:
            break
    keys = [k for k, *_ in dev.taps]
    assert bot.metrics.runs() == 2
    assert keys[:4] == ["start", "play", "complete_finish", "mystery_box"]
    assert keys.count("start") >= 2
    # no repeated tap point for any button across the two rounds
    by_key = {}
    for k, x, y in dev.taps:
        by_key.setdefault(k, []).append((x, y))
    for k, pts in by_key.items():
        assert all(a != b for a, b in zip(pts, pts[1:])), k
        for x, y in pts:                      # always inside the +/-15 px button box
            cx, cy = TAP_CENTRES[k]
            assert abs(x - cx) <= 15 and abs(y - cy) <= 15, (k, x, y)
    # adb commands: scaled to 1920x1080, fresh contact time
    assert len(dev.commands) == len(dev.taps)
    for line, (k, x, y) in zip(dev.commands, dev.taps):
        parts = line.split()
        assert parts[:3] == ["input", "touchscreen", "swipe"]
        assert (int(parts[3]), int(parts[4])) == (round(x * 1.5), round(y * 1.5))
        assert 45 <= int(parts[7]) <= 120
    # the 30-60 s wait between games was picked and slept (sleep is sliced into <=0.2 s
    # steps so Stop reacts at once, hence the total)
    assert 30 <= human._last_values["between-games"] <= 60
    assert sum(clock.slept) >= 30 + len(dev.taps) * 1.0
