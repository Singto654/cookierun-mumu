"""In-run jump/slide AI (from cookierun-classic's play_until_death + rule-based policy).

The original stage bot never pressed anything during a run (the cookie ran until it died).
With features.ai_play on, the bot dodges with cookierun-classic's StreamingRuleBasedAgent on
fast window frames, while a background thread checks the sharp adb screen every ~1 s for
the screens that end or pause the run.
"""
from __future__ import annotations
import threading
import time
from types import SimpleNamespace

import cv2

from .detection import frame_diff, snapshot
from .gestures import ACTION_JUMP, ACTION_SLIDE, SlideHold, jump
from .policies.rule_based import StreamingRuleBasedAgent

# The hazard detectors were tuned with a ~720 px wide hazard region (45% of the frame);
# feeding 1600x900 keeps them at that scale whatever the MuMu window size is.
POLICY_SIZE = (1600, 900)
# Stall tap (cookierun-classic play_until_death): a run that freezes is usually paused on a
# "Tap to activate ... Boost!" prompt; tap mid-screen to continue. Canonical 1280x720.
STALL_TAP = (640, 320, 40, 30)
STALL_STATIC_S = 2.0      # must be frozen this long (end screens get caught by the watcher first)
STALL_MIN_RUN_S = 8.0     # ignore the static run start
STALL_MAX_TAPS = 4
_ACTION_NAMES = {ACTION_JUMP: "jump", ACTION_SLIDE: "slide"}


class StageWatcher(threading.Thread):
    def __init__(self, dev, detector, stages, human, should_stop):
        super().__init__(daemon=True)
        self._dev = dev
        self._det = detector
        self._stages = list(stages)
        self._human = human
        self._should_stop = should_stop
        self._halt = threading.Event()
        self.found = None
        self.frame = None
        self.error = None

    def run(self) -> None:
        try:
            while not self._halt.is_set() and not (self._should_stop and self._should_stop()):
                f = self._dev.frame()
                if f is not None:
                    s = self._det.detect_stage(f, self._stages)
                    if s:
                        self.frame, self.found = f, s
                        return
                self._halt.wait(self._human.poll_interval(0.7, 1.2))
        except Exception as exc:          # surface to the caller instead of dying silently
            self.error = exc

    def halt(self) -> None:
        self._halt.set()


def play_run(dev, cap, human, detector, ai, exit_stages, should_stop=None, log=print,
             max_s: float = 1800.0, agent=None, rec=None):
    """Dodge until one of `exit_stages` appears. Returns (stage, frame) or (None, None).
    agent: rule-based (default) or LearnedAgent. rec: RunWriter that records frames and the
    agent's own jumps/slides for self-learning."""
    if agent is None:
        agent = StreamingRuleBasedAgent(SimpleNamespace(decision_hz=ai.decision_hz))
    agent.reset()
    slide = SlideHold(ai.slide_grace_s, ai.slide_min_hold_s, ai.slide_max_hold_s)
    watcher = StageWatcher(dev, detector, exit_stages, human, should_stop)
    watcher.start()
    tick = 1.0 / ai.decision_hz
    t0 = time.monotonic()
    last_reason, last_log = None, 0.0
    prev_snap, static_since, stall_taps = None, None, 0
    log("🤖 AI เริ่มกระโดด/สไลด์")
    try:
        while (watcher.found is None and watcher.error is None
               and not (should_stop and should_stop()) and time.monotonic() - t0 < max_s):
            ts = time.monotonic()
            raw = cap.frame()
            if raw is None:
                time.sleep(tick)
                continue
            if rec is not None:
                rec.add_frame(raw, ts)
            was_sliding = slide.held
            snap = snapshot(raw)
            if prev_snap is not None and frame_diff(snap, prev_snap) < 2.5:
                static_since = ts if static_since is None else static_since
            else:
                static_since, stall_taps = None, 0       # motion => alive, reset budget
            prev_snap = snap
            if (static_since is not None and ts - static_since >= STALL_STATIC_S
                    and ts - t0 >= STALL_MIN_RUN_S and stall_taps < STALL_MAX_TAPS):
                slide.release(dev, human)                 # one finger: lift a slide first
                if rec is not None and was_sliding:
                    rec.key_up("slide", ts)
                pt = dev.tap("stall", *STALL_TAP)
                stall_taps += 1
                log(f"   🤖 จอนิ่ง {ts - static_since:.1f}s — แตะกลางจอ @ {pt[0]},{pt[1]} "
                    f"({stall_taps}/{STALL_MAX_TAPS})")
                human.pause(should_stop=should_stop)
                static_since = None
                continue
            frame = cv2.resize(raw, POLICY_SIZE, interpolation=cv2.INTER_LINEAR)
            d = agent.decide(frame)
            slide.update(dev, human, ai, d.action == ACTION_SLIDE)
            jumped_ms = None
            if d.action == ACTION_JUMP and not slide.protecting():
                if slide.held:
                    slide.release(dev, human)
                jumped_ms = jump(dev, human, ai)
            if rec is not None:
                if not was_sliding and slide.held:
                    rec.key_down("slide", ts)
                elif was_sliding and not slide.held:
                    rec.key_up("slide", ts)
                if jumped_ms is not None:
                    rec.add_key("jump", ts, jumped_ms / 1000.0)
            # one line per action CHANGE (or every 1.5 s while it repeats) — the probability in
            # the reason changes every frame, which flooded the log in the user's video
            key = (d.action, d.reason.split(":")[0])
            if d.action in _ACTION_NAMES and (key != last_reason or ts - last_log >= 1.5):
                log(f"   🤖 {_ACTION_NAMES[d.action]} ({d.reason})")
                last_reason, last_log = key, ts
            left = tick - (time.monotonic() - ts)
            if left > 0:
                time.sleep(left)
    finally:
        if rec is not None and slide.held:
            rec.key_up("slide", time.monotonic())
        slide.force_release(dev, ai)
        watcher.halt()
    if watcher.error is not None:
        raise watcher.error
    log(f"🤖 AI หยุด ({time.monotonic() - t0:.0f}s) — เจอ {watcher.found or '-'}")
    return watcher.found, watcher.frame
