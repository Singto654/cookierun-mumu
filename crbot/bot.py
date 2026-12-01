"""Merged main loop.

Base flow (cookierun-classic-bot): grouped stage detection PRE_GAME -> IN_GAME -> POST_GAME,
a handler per screen, full-scan fallback, lives every 25-35 min, session reset, waits
between games.

Added from cookierun-classic:
  * crash containment — an error in one step recovers (reconnect + restart game) instead of
    killing the bot; N consecutive errors stop it,
  * lost-tap recovery — if a screen ignores a tap, re-tap it, then respawn the input shell /
    send BACK (never on the main menu), then restart the game,
  * wedge watchdog — no known screen for N minutes -> restart the game,
  * "Find the jumping card" solver from both projects (crbot/cards.py),
  * optional in-run jump/slide AI, run metrics, max_runs, clean stop via stop_event.
"""
from __future__ import annotations
from dataclasses import dataclass
import os
import threading
import time
import traceback

import cv2
import numpy as np

from . import coords
from .actions import Actions
from .cards import CardSolver
from .detection import Detector, frame_diff, snapshot, stage_names_for
from .device import AdbDevice, DeviceError
from .humanize import Humanizer
from .metrics import Metrics
from .mumu import discover_serial, find_adb, instance_name
from .settings import ROOT
from .sysutil import SerialLock, TimestampLog, keep_awake

# stage -> Actions method to re-run when the screen ignored the first tap.
# PURCHASE_ITEM re-taps ONLY Play (re-running its handler would buy boosts twice) and
# MAINMENU re-taps ONLY Start. ANTI_BOT and CONNECTION_LOST are never re-tapped.
RETAP_ACTIONS = {
    "MAINMENU": "start_game",
    "PURCHASE_ITEM": "play_game",
    "GAME_START": "using_fast_start",
    "GAME_RELAY": "using_cookie_relay",
    "GAME_COMPLETE": "complete_finish",
    "MYSTERY_BOX": "accept_mystery_box",
    "CONGRATULATIONS": "accept_congratulations",
    "LEVEL_UP": "accept_level_up",
    "DAILY_CHECKIN": "accept_daily_checkin",
    "DAILY_CHECKIN_BOOST_SET": "accept_daily_checkin_boost_set",
    "DAILY_TREASURE": "accept_daily_treasure",
    "DAILY_NEW": "accept_daily_new",
    "ENTER_LEAGUE": "accept_enter_league",
    "LEAGUE_RESULTS": "accept_league_results",
    "PREVIOUS_RANK_RESULTS": "accept_previous_rank_results",
    "OVERTAKE_BREAK_SCORE": "accept_overtake_break_score",
    "TOO_MANY_TREASURES": "accept_too_many_treasures",
    "RELIC_COMPLETE": "open_relic_complete",
    "RELIC_CLAIM": "accept_relic_claim",
    "PARTY_RUN": "close_party_run_mode",
    "GAME_SETTINGS": "close_game_settings",
    "PICK_BOOSTS": "close_pick_boosts",
    "REVIEW": "dismiss_review",
    "INACTIVE": "handle_inactive",
}
# BACK closes most modals but opens the quit-game dialog on the main menu.
NO_BACK_STAGES = {"MAINMENU", "PURCHASE_ITEM", "GAME_START", "GAME_RELAY", "ANTI_BOT",
                  "CONNECTION_LOST"}

# simple "tap the dialog button" screens: stage -> (icon, action, next group, re-handle at once)
SIMPLE_DIALOGS = {
    "CONGRATULATIONS":         ("🎉", "accept_congratulations", "POST_GAME", True),
    "OVERTAKE_BREAK_SCORE":    ("🏆", "accept_overtake_break_score", "POST_GAME", True),
    "LEVEL_UP":                ("⬆️", "accept_level_up", "PRE_GAME", False),
    "DAILY_CHECKIN":           ("📅", "accept_daily_checkin", "PRE_GAME", False),
    "DAILY_CHECKIN_BOOST_SET": ("📅", "accept_daily_checkin_boost_set", "PRE_GAME", False),
    "DAILY_TREASURE":          ("💎", "accept_daily_treasure", "PRE_GAME", False),
    "DAILY_NEW":               ("📰", "accept_daily_new", "PRE_GAME", False),
    "ENTER_LEAGUE":            ("🏆", "accept_enter_league", "PRE_GAME", False),
    "LEAGUE_RESULTS":          ("🏆", "accept_league_results", "PRE_GAME", False),
    "PREVIOUS_RANK_RESULTS":   ("🏆", "accept_previous_rank_results", "PRE_GAME", False),
    "TOO_MANY_TREASURES":      ("💎", "accept_too_many_treasures", "PRE_GAME", False),
    "RELIC_COMPLETE":          ("🏺", "open_relic_complete", "PRE_GAME", False),
    "RELIC_CLAIM":             ("🏺", "accept_relic_claim", "PRE_GAME", False),
    "PARTY_RUN":               ("🖱️", "close_party_run_mode", "PRE_GAME", False),
    "GAME_SETTINGS":           ("🖱️", "close_game_settings", "PRE_GAME", False),
    "PICK_BOOSTS":             ("🎲", "close_pick_boosts", "PRE_GAME", False),
    "REVIEW":                  ("⭐", "dismiss_review", None, False),
    "INACTIVE":                ("💤", "handle_inactive", None, True),
}


@dataclass
class LoopState:
    group: str = "PRE_GAME"
    last_stage: str | None = None
    stage_since: float = 0.0
    retaps: int = 0
    retap_after: float = 10.0
    last_detected: float = 0.0       # recovery-scan clock (cookierun-classic-bot)
    last_known: float = 0.0          # wedge watchdog clock (cookierun-classic)
    is_first_game: bool = True
    session_start: float = 0.0
    session_reset_after: float = 0.0
    last_lives: float = 0.0
    lives_after: float = 0.0
    pending_friend_lives: bool = False
    bought_this_cycle: bool = False
    run_counted: bool = False
    cycle_t0: float = 0.0
    capture_failures: int = 0
    crashes: int = 0
    unknown_since: float | None = None   # unknown-settled BACK (cookierun-classic farm.py)
    unknown_prev: object = None
    unknown_back_after: float = 30.0
    unknown_backs: int = 0
    quiet_until: float = 0.0             # no unknown-BACK right after a restart (splash)
    rec: object = None                   # RunWriter of the current AI run (self-learning)
    start_after: float | None = None     # when the between-games wait ends (human clock)


class Bot:
    def __init__(self, settings, log=print, stop_event: threading.Event | None = None,
                 on_stats=None, human: Humanizer | None = None):
        self.s = settings
        self.log = log
        self.stop_event = stop_event or threading.Event()
        self.on_stats = on_stats
        self.human = human or Humanizer(settings.humanize)
        self.metrics = Metrics()
        self.det = Detector()
        self.dev = None
        self.act = None
        self.cards = None
        self.cap = None
        self.policy = None                # rule-based or learned agent for the in-run AI
        self.policy_kind = "rule"
        self.learner = None
        self._relic_exclude = None if settings.features.relic else {"RELIC_COMPLETE", "RELIC_CLAIM"}
        self._boost_templates = settings.desired_boost_templates
        self.state = {"running": False, "stage": None, "group": None, "crashes": 0,
                      "capture": None, "serial": None}
        try:
            from .notify import Notifier
            self.notifier = Notifier.load()
        except Exception:
            self.notifier = None

    def _notify(self, kind: str, msg: str) -> None:
        if self.notifier is not None:
            self.notifier.send(kind, msg, log=self.log)

    def status(self) -> dict:
        lo, hi, parts = self.spend_estimate()
        return {**self.state, "metrics": self.metrics.as_dict(), "policy": self.policy_kind,
                "ai": self.cap is not None, "spend_per_round": [lo, hi],
                "history": self.metrics.history[-50:]}

    # ------------------------------------------------------------------ control
    def should_stop(self) -> bool:
        return self.stop_event.is_set()

    def stop(self) -> None:
        self.stop_event.set()

    def _emit_stats(self) -> None:
        if self.on_stats is not None:
            try:
                self.on_stats(self.metrics)
            except Exception:
                pass

    # ------------------------------------------------------------------ setup
    def connect(self):
        adb = find_adb(self.s.device.adb_path)
        self.log(f"🔧 adb: {adb}")
        serial = discover_serial(adb, self.s.device.serial, self.s.device.mumu_index, log=self.log)
        dev = AdbDevice(adb, serial, self.human, self.s.device.package, log=self.log,
                        capture=self.s.device.capture, mumu_index=self.s.device.mumu_index)
        w, h = dev.start()
        note = "" if (w, h) == (coords.CANON_W, coords.CANON_H) else " (ปรับเป็น 1280x720 ให้อัตโนมัติ)"
        self.log(f"📱 เชื่อมต่อ {serial} — จอ {w}x{h}{note} — จับภาพด้วย {dev.capture_label}")
        if self.dev is not None:
            try:
                self.dev.stop()
            except Exception:
                pass
        self.dev = dev
        self.act = Actions(dev, self.human, self.det, self.s, log=self.log,
                           should_stop=self.should_stop)
        unblocks = self.cards.unblocks if self.cards is not None else 0
        self.cards = CardSolver(dev, self.human, self.det, self.s.cards, log=self.log,
                                should_stop=self.should_stop,
                                save_dir=os.path.join(str(ROOT), self.s.debug_dir))
        self.cards.unblocks = unblocks
        return dev

    def _start_fastcap(self) -> None:
        if self.cap is not None:
            self.cap.stop()
            self.cap = None
        if getattr(self.dev, "ipc", None) is not None:
            from .mumu_ipc import IpcFrames
            self.cap = IpcFrames(self.dev.ipc)
            self.log("🎥 AI: จับภาพเร็วผ่าน MuMu IPC — หน้าต่าง MuMu ถูกบังได้ ไม่ต้องอยู่ข้างหน้า")
            return
        self.log("⚠️ AI: ใช้ DLL ของ MuMu ไม่ได้ — ต้องจับภาพจากหน้าต่าง (หน้าต่าง MuMu ห้ามถูกบัง/ย่อ)")
        try:
            from .fastcap import WindowCapture
            titles = [self.s.device.window_title, instance_name(self.s.device.mumu_index),
                      "MuMu", "Android Device"]
            cap = WindowCapture(titles, self.dev.screenshot_raw, log=self.log)
            ok = cap.start()
        except Exception as exc:
            self.log(f"⚠️ AI: เริ่มจับภาพเร็วไม่ได้ ({type(exc).__name__}: {exc})")
            ok, cap = False, None
        if ok:
            self.cap = cap
        else:
            self.log("⚠️ ปิดโหมด AI รอบนี้ — ปล่อยคุกกี้วิ่งเองเหมือนบอทเดิม")

    def spend_estimate(self) -> tuple[int, int, list[str]]:
        """(min, max, items) coins per round from the enabled purchases."""
        f, p = self.s.features, coords.PRICES
        lo = hi = 0
        parts: list[str] = []
        for item, on, mode in (("fast_start", f.fast_start, f.fast_start_buy),
                               ("cookie_relay", f.cookie_relay, f.cookie_relay_buy)):
            if on and mode != "never":
                hi += p[item]
                lo += p[item] if mode == "always" else 0
                parts.append(f"{item} {p[item]:,}" + (" เมื่อหมด" if mode == "auto" else ""))
        if f.desired_boost:
            lo += p["random_boost"]
            hi += p["random_boost"]
            parts.append(f"random boost {p['random_boost']:,}+")
        for n, s in f.tile_states.items():
            if s == "on":
                hi += p[n]
                lo += 0 if n == "hp_potion" else p[n]
                parts.append(f"{n} {p[n]:,}" + (" เมื่อหมด" if n == "hp_potion" else ""))
        return lo, hi, parts

    def _load_policy(self) -> None:
        try:
            from .learn.model import make_policy
            self.policy, self.policy_kind = make_policy(self.s, log=self.log)
        except Exception as exc:              # e.g. torch not installed -> rule-based
            from types import SimpleNamespace
            from .policies.rule_based import StreamingRuleBasedAgent
            if self.s.learn.policy != "rule":
                self.log(f"⚠️ ใช้ AI แบบเรียนรู้ไม่ได้ ({type(exc).__name__}: {exc}) — ใช้แบบกฎ")
            self.policy = StreamingRuleBasedAgent(SimpleNamespace(decision_hz=self.s.ai.decision_hz))
            self.policy_kind = "rule"

    def _start_recording(self, st: "LoopState") -> None:
        from .learn import RUNS_DIR
        from .learn.dataset import RunWriter
        from .learn.record import run_name
        source = "self" if self.policy_kind == "learned" else "rule"
        try:
            st.rec = RunWriter(RUNS_DIR, run_name(source), source, self.s.learn.record_fps)
        except OSError as exc:
            self.log(f"⚠️ บันทึกรอบนี้ไม่ได้: {exc}")
            st.rec = None

    def _discard_recording(self, st: "LoopState") -> None:
        if st.rec is not None:
            st.rec.close(keep=False)
            st.rec = None

    def _finish_recording(self, st: "LoopState") -> None:
        if st.rec is None:
            return
        rec, st.rec = st.rec, None
        survival = time.monotonic() - rec.t0
        keep = len(rec.frames) >= 60                  # ~2 s of frames minimum
        path = rec.close(keep=keep, survival_s=survival)
        if path:
            self.log(f"🧠 บันทึกรอบนี้ไว้เรียนรู้ ({len(rec.frames)} เฟรม, รอด {survival:.0f}s)")
        if self.learner is not None:
            self.learner.on_run_saved(path)
            if self.learner.due() and not self.should_stop():
                if self.learner.retrain(self.should_stop):
                    self._load_policy()

    def _log_options(self) -> None:
        f, h = self.s.features, self.s.humanize
        on = lambda b: "เปิด" if b else "ปิด"  # noqa: E731
        self.log(f"⚙️ Fast Start={on(f.fast_start)}  Cookie Relay={on(f.cookie_relay)}  "
                 f"Boost={f.desired_boost or 'ไม่ซื้อ'}  Relic={on(f.relic)}  หัวใจ={on(f.lives)}  "
                 f"รีเซ็ตเซสชัน={on(f.session_reset)}  AI={on(self.cap is not None)}"
                 f"{' (' + ('เรียนรู้' if self.policy_kind == 'learned' else 'กฎ') + ')' if self.cap else ''}  "
                 f"แก้การ์ดอัตโนมัติ={on(self.s.cards.auto_solve)}")
        lo, hi, parts = self.spend_estimate()
        if hi:
            self.log(f"💰 ใช้เหรียญต่อรอบประมาณ {lo:,}–{hi:,} ({', '.join(parts)}) "
                     f"— ราคาจากวิดีโอของคุณ, Multi-Buy อาจสุ่มซ้ำ +600/ครั้ง")
        if self.learner is not None:
            n = self.s.learn.retrain_every
            self.log("🧠 เรียนรู้เอง: บันทึกทุกรอบที่ AI วิ่ง"
                     + (f", เทรนใหม่ทุก {n} รอบ" if n else ", เทรนเองด้วยปุ่ม/คำสั่ง --train"))
        self.log(f"🎲 สุ่มจุดกด ±{h.tap_half_px}px (ไม่ซ้ำ {h.history} จุดล่าสุดของแต่ละปุ่ม)  "
                 f"หน่วงหลังกด {h.delay_min_s:.1f}-{h.delay_max_s:.1f}s (ไม่ซ้ำค่าก่อนหน้า)")

    def run(self) -> None:
        if not isinstance(self.log, TimestampLog):
            self.log = TimestampLog(self.log, os.path.join(str(ROOT), self.s.log_dir))
        self.log("🚀 เริ่มบอท CookieRun Classic (MuMuPlayer)")
        if self.log.path:
            self.log(f"📝 log ไฟล์: {self.log.path}")
        for w in self.s.warnings:
            self.log("⚠️ " + w)
        lock = None
        awake = keep_awake(True)
        self.state["running"] = True
        try:
            self.connect()
            self.state.update(capture=self.dev.capture_label, serial=self.dev.serial)
            self._notify("status", "บอทเริ่มทำงาน")
            lock = SerialLock(self.dev.serial)
            lock.acquire()
            background = self.dev.ipc is not None
            awake = keep_awake(True, display=not background)   # IPC needs no visible screen
            if awake:
                self.log("☕ กันเครื่องหลับระหว่างบอททำงาน" + ("" if background else " (และจอดับ)"))
            if background:
                self.log("🪟 ทำงานเบื้องหลังได้: ใช้แอปอื่นได้ตามปกติ ไม่ต้องเปิดหน้าต่าง MuMu ไว้ข้างหน้า")
            missing = self.det.load()
            if missing:
                self.log("⚠️ ไม่พบ template: " + ", ".join(missing))
            if self.s.features.ai_play:
                self._start_fastcap()
                if self.cap is not None:
                    self._load_policy()
                    if self.s.learn.record_self:
                        from .learn.record import SelfLearner
                        self.learner = SelfLearner(self.s, log=self.log)
            self._log_options()
            self._loop()
        except Exception as exc:
            self.log(f"❌ บอทหยุดเพราะ error: {type(exc).__name__}: {exc}")
            tail = traceback.format_exc().strip().splitlines()[-3:]
            for line in tail:
                self.log("   " + line)
        finally:
            if self.cap is not None:
                self.cap.stop()
            if self.dev is not None:
                self.dev.stop()
            if lock is not None:
                lock.release()
            keep_awake(False)
            self.state["running"] = False
            self._notify("status", f"บอทหยุด | {self.metrics.summary()}")
            self.log(f"🛑 หยุดบอทแล้ว | {self.metrics.summary()}")
            self._emit_stats()

    # ------------------------------------------------------------------ helpers
    def _new_session_interval(self) -> float:
        a, b = self.s.features.session_reset_hours
        return self.human.value("session", a * 3600, b * 3600, 60)

    def _new_lives_interval(self) -> float:
        a, b = self.s.features.lives_every_min
        return self.human.value("lives", a * 60, b * 60, 20)

    def _save_debug(self, frame, tag: str) -> None:
        if frame is None:
            return
        try:
            d = os.path.join(str(ROOT), self.s.debug_dir)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(path, frame)
            self.log(f"🖼️ บันทึกภาพไว้ที่ {path}")
        except Exception:
            pass

    def _run_exit_stages(self) -> list[str]:
        f = self.s.features
        stages = ["ANTI_BOT", "CONNECTION_LOST", "INACTIVE", "GAME_COMPLETE"]
        if f.fast_start:
            stages.append("GAME_START")
        if f.cookie_relay:
            stages.append("GAME_RELAY")
        return stages + ["PURCHASE_ITEM", "MAINMENU", "MYSTERY_BOX"]

    # ------------------------------------------------------------------ loop
    def _loop(self) -> None:
        now = time.monotonic()
        st = LoopState(last_detected=now, last_known=now, session_start=now, last_lives=now,
                       cycle_t0=now)
        st.session_reset_after = self._new_session_interval()
        st.lives_after = self._new_lives_interval()
        rec = self.s.recovery
        try:
            while not self.should_stop():
                mx = self.s.features.max_runs
                if mx and self.metrics.runs() >= mx:
                    self.log(f"🏁 ครบ {mx} รอบตามที่ตั้งไว้")
                    self._notify("status", f"หยุด: ครบ {mx} รอบ")
                    break
                mh = self.s.features.max_hours
                if mh and self.metrics.uptime_s() >= mh * 3600 and st.group != "IN_GAME":
                    self.log(f"🏁 ครบ {mh:g} ชั่วโมงตามที่ตั้งไว้")
                    self._notify("status", f"หยุด: ครบ {mh:g} ชั่วโมง")
                    break
                self.state.update(stage=st.last_stage, group=st.group, crashes=st.crashes)
                try:
                    self._step(st)
                except Exception as exc:
                    if self.should_stop():
                        break
                    st.crashes += 1
                    self.log(f"!! error: {type(exc).__name__}: {exc} — กู้ระบบ "
                             f"({st.crashes}/{rec.max_cycle_crashes})")
                    if st.crashes >= rec.max_cycle_crashes:
                        raise
                    try:
                        self._recover(st)
                    except Exception as exc2:
                        self.log(f"!! กู้ระบบไม่สำเร็จ: {type(exc2).__name__}: {exc2}")
        finally:
            self._discard_recording(st)               # an unfinished run is not training data

    def _step(self, st: LoopState) -> None:
        frame = self.dev.frame()
        if frame is None:
            st.capture_failures += 1
            if st.capture_failures >= 3:
                st.capture_failures = 0
                raise DeviceError("จับภาพหน้าจอไม่ได้ 3 ครั้งติด")
            self.human.sleep(1.0, self.should_stop)
            return
        st.capture_failures = 0
        now = time.monotonic()
        stage = self.det.detect_stage(frame, stage_names_for(st.group, self._relic_exclude))
        if stage is None and now - st.last_detected >= coords.DETECTION_RECOVERY_SCAN_INTERVAL[st.group]:
            stage = self.det.detect_stage(frame, exclude=self._relic_exclude)
            st.last_detected = now
            if stage:
                self.log(f"🔎 สแกนเต็มจอเจอ {stage}")
        if stage is None and st.group == "IN_GAME" and self.cap is not None:
            from .gameplay import play_run
            if self.learner is not None and st.rec is None:
                self._start_recording(st)
            stage, f2 = play_run(self.dev, self.cap, self.human, self.det, self.s.ai,
                                 self._run_exit_stages(), self.should_stop, self.log,
                                 agent=self.policy, rec=st.rec)
            if stage is None:
                return
            frame = f2 if f2 is not None else frame
            now = time.monotonic()

        if stage is None:
            rec = self.s.recovery
            limit = rec.in_game_restart_min if st.group == "IN_GAME" else rec.no_stage_restart_min
            if now - st.last_known >= limit * 60:
                self.log(f"⚠️ ไม่เจอหน้าจอที่รู้จักนาน {limit:.0f} นาที — รีสตาร์ทเกม")
                self._save_debug(frame, "unknown")
                self._restart_game(st, "ค้างที่หน้าจอที่ไม่รู้จัก")
                return
            self._maybe_back_unknown(st, frame, now)
            st.last_stage = None
            self.human.sleep(self.human.poll_interval(), self.should_stop)
            return

        st.last_detected = st.last_known = now
        st.unknown_since, st.unknown_prev, st.unknown_backs = None, None, 0
        if stage == st.last_stage:
            self._maybe_retap(stage, st, frame, now)
            return

        st.last_stage = stage
        st.retaps = 0
        self._handle(stage, st, frame)
        done = time.monotonic()
        st.stage_since = done
        st.last_known = st.last_detected = done       # long handlers must not trip the watchdog
        st.retap_after = self.human.value("retap-after", *self.s.recovery.stage_retap_s, 0.5)
        self.human.sleep(self.human.poll_interval(), self.should_stop)

    def _handle(self, stage: str, st: LoopState, frame) -> None:
        if stage in SIMPLE_DIALOGS:
            icon, method, group, rehandle = SIMPLE_DIALOGS[stage]
            self.log(f"{icon} {stage}")
            getattr(self.act, method)()
            if group:
                st.group = group
            if rehandle:
                st.last_stage = None
            return
        handler = getattr(self, "_on_" + stage.lower(), None)
        if handler is None:
            self.log(f"(ไม่มีตัวจัดการหน้าจอ {stage})")
            return
        handler(st, frame)

    def _maybe_back_unknown(self, st: LoopState, frame, now: float) -> None:
        """A settled screen that matches nothing is usually a stray popup (friend info, medal
        shop ...); BACK closes it (cookierun-classic). Never during a run, never within 60 s
        of a restart (splash/loading), never on a blank/broken capture, max 3 per wedge —
        after that the 10-minute watchdog restarts the game."""
        snap = snapshot(frame)
        settled = frame_diff(snap, st.unknown_prev) < 2.5
        st.unknown_prev = snap
        if st.group == "IN_GAME" or now < st.quiet_until:
            st.unknown_since = None
            return
        if st.unknown_since is None:
            st.unknown_since = now
            st.unknown_back_after = self.human.value("unknown-back", 25.0, 40.0, 1.0)
            return
        if (settled and st.unknown_backs < 3 and now - st.unknown_since >= st.unknown_back_after
                and float(np.std(frame)) >= 12.0):
            st.unknown_backs += 1
            self.log(f"↩️ หน้าจอไม่รู้จักนิ่งค้าง {now - st.unknown_since:.0f}s — ส่ง BACK "
                     f"({st.unknown_backs}/3)")
            self._save_debug(frame, "unknown_back")
            self.dev.back()
            self.human.pause(should_stop=self.should_stop)
            st.unknown_since = None

    def _maybe_retap(self, stage: str, st: LoopState, frame, now: float) -> None:
        f, rec = self.s.features, self.s.recovery
        method = RETAP_ACTIONS.get(stage)
        if stage == "GAME_START" and not f.fast_start:
            method = None                   # the prompt times out by itself
        if stage == "GAME_RELAY" and not f.cookie_relay:
            method = None
        if method is None or now - st.stage_since < st.retap_after:
            self.human.sleep(self.human.poll_interval(0.15, 0.3), self.should_stop)
            return
        waited = now - st.stage_since
        if st.retaps < rec.max_retaps:
            st.retaps += 1
            self.log(f"🔁 {stage} ค้าง {waited:.0f}s หลังกด — กดซ้ำ ({st.retaps}/{rec.max_retaps})")
            getattr(self.act, method)()
        elif st.retaps == rec.max_retaps:
            st.retaps += 1
            self.log(f"⚠️ {stage} กดซ้ำ {rec.max_retaps} ครั้งแล้วไม่ขยับ — รีเซ็ต input shell")
            self.dev.reset_shell()
            if stage not in NO_BACK_STAGES:
                self.log("↩️ ส่งปุ่ม BACK เพื่อปิดหน้าต่างที่ไม่รับการกด")
                self.dev.back()
                self.human.pause(should_stop=self.should_stop)
            else:
                getattr(self.act, method)()
        else:
            self._save_debug(frame, f"stuck_{stage.lower()}")
            self._restart_game(st, f"{stage} ค้าง")
            return
        st.stage_since = time.monotonic()
        st.retap_after = self.human.value("retap-after", *rec.stage_retap_s, 0.5)

    # ------------------------------------------------------------------ handlers
    def _on_mainmenu(self, st: LoopState, frame) -> None:
        f = self.s.features
        self.log("🎮 หน้าหลัก (MAINMENU)")
        if st.group == "POST_GAME":
            # back from a run: switch group at once (the old code paused 4-6.5 s here AND again
            # on the re-detect — ~5 s lost per round, visible in the user's video)
            st.group = "PRE_GAME"
            st.last_stage = None
            return
        # popups (rewards, level-up gifts) slide in a moment after the menu: watch, don't sleep
        if not self._menu_wait(st, self.human.pause_seconds(4.0, 6.5, key="menu-refresh"),
                               "รอหน้าหลักนิ่ง"):
            return
        now = time.monotonic()
        if st.pending_friend_lives:
            st.pending_friend_lives = False
            self.act.handle_send_friend_life()
            st.last_lives = time.monotonic()
            st.last_stage = None
            return
        if f.session_reset and now - st.session_start >= st.session_reset_after:
            self.log(f"🔄 ครบรอบรีสตาร์ทเซสชัน ({(now - st.session_start) / 3600:.2f} ชม.)")
            self._restart_game(st, "รอบเซสชัน")
            st.pending_friend_lives = f.lives
            return
        if f.lives and now - st.last_lives >= st.lives_after:
            self.log(f"💌 ครบ {(now - st.last_lives) / 60:.1f} นาที — รับ/ส่งหัวใจ")
            self.act.handle_quick_receive_and_send_lives()
            st.last_lives = time.monotonic()
            st.lives_after = self._new_lives_interval()
            st.last_stage = None
            return
        if not st.is_first_game:
            if st.start_after is None:
                secs = self.human.pause_seconds(*f.wait_between_games_s, key="between-games")
                st.start_after = self.human.now() + secs
                self.log(f"⏳ พัก {secs:.1f}s ก่อนเริ่มเกมถัดไป (ดูจอไปด้วย)")
            left = st.start_after - self.human.now()
            if left > 0 and not self._menu_wait(st, left, "พักระหว่างเกม"):
                return                                  # a popup came up: handle it, then resume
            if self.should_stop():
                return
        st.start_after = None
        check = self.dev.frame()                        # never tap Start through a popup
        if check is not None and self.det.detect_stage(check, ["MAINMENU"]) != "MAINMENU":
            self.log("   หน้าหลักถูกบัง — ยังไม่กด Start")
            st.last_stage = None
            return
        st.is_first_game = False
        st.cycle_t0 = time.monotonic()
        st.run_counted = False
        st.bought_this_cycle = False
        self.act.start_game()
        st.group = "PRE_GAME"

    def _menu_wait(self, st: LoopState, secs: float, why: str) -> bool:
        """Wait `secs` on the main menu while watching it. Returns False (abort) as soon as
        another screen (popup) shows, so the loop handles it instead of tapping through it."""
        end = self.human.now() + secs
        while not self.should_stop():
            left = end - self.human.now()
            if left <= 0:
                return True
            self.human.sleep(min(left, self.human.value("menu-watch", 0.8, 1.4, 0.05)),
                             self.should_stop)
            f = self.dev.frame()
            if f is None:
                continue
            s = self.det.detect_stage(f, exclude=self._relic_exclude)
            if s is not None and s != "MAINMENU":
                self.log(f"   ระหว่าง{why} เจอ {s} — จัดการก่อน")
                st.last_stage = None
                return False
        return False

    def _maybe_buy(self, item: str, mode: str, buy) -> None:
        """auto = buy only when the tile shows a price tag (stock 0)."""
        from .detection import tile_has_price
        label = {"fast_start": "Fast Start", "cookie_relay": "Cookie Relay"}[item]
        if mode == "never":
            return
        if mode == "auto":
            f = self.dev.frame()
            if f is not None:
                from .readout import item_stock
                need = max(1, getattr(self.s.features, f"{item}_min_stock", 1))
                stock = item_stock(f, item)
                if stock >= need or (stock == 0 and not tile_has_price(self.det, f, coords.ITEM_TILES[item])):
                    self.log(f"   มี {label} เหลือ {stock or '?'} (ขั้นต่ำ {need}) — ไม่ซื้อเพิ่ม")
                    return
                self.log(f"   {label} เหลือ {stock} < {need} — ซื้อ 1")
        buy()

    def _on_purchase_item(self, st: LoopState, frame) -> None:
        f = self.s.features
        t_page = time.monotonic()
        self.log("🛒 หน้าซื้อไอเท็ม (PURCHASE_ITEM)")
        if not st.bought_this_cycle:
            if any(s != "leave" for s in f.tile_states.values()):
                self.act.ensure_boost_tiles(f.tile_states)
            if f.fast_start:
                self._maybe_buy("fast_start", f.fast_start_buy, self.act.purchase_fast_start)
            if f.cookie_relay:
                self._maybe_buy("cookie_relay", f.cookie_relay_buy, self.act.purchase_cookie_relay)
            if self._boost_templates:
                self.act.purchase_desired_random_boost(self._boost_templates, f.desired_boost)
            elif self.s.buy_any_boost:
                self.act.purchase_random_boost()
            st.bought_this_cycle = True
        else:
            self.log("   รอบนี้ซื้อไอเท็มไปแล้ว — กด Play อย่างเดียว (กันซื้อซ้ำ)")
        self.act.play_game()
        for _ in range(2):                  # verify Play landed instead of assuming it
            if self.should_stop() or not self.act.still_on("PURCHASE_ITEM"):
                break
            self.log("   Play ยังไม่ติด — กดซ้ำ")
            self.act.play_game()
        self.log(f"   ⏱️ หน้าซื้อของใช้เวลา {time.monotonic() - t_page:.1f}s")
        st.group = "IN_GAME"
        st.last_stage = None

    def _on_game_start(self, st: LoopState, frame) -> None:
        self.log("🏁 เริ่มวิ่ง (GAME_START)")
        if self.s.features.fast_start:
            self.act.using_fast_start()
        st.group = "IN_GAME"

    def _on_game_relay(self, st: LoopState, frame) -> None:
        self.log("🔄 ส่งต่อคุกกี้ (GAME_RELAY)")
        if self.s.features.cookie_relay:
            self.act.using_cookie_relay()
        st.group = "IN_GAME"

    def _on_game_complete(self, st: LoopState, frame) -> None:
        self.log("✅ จบรอบ (GAME_COMPLETE)")
        self._finish_recording(st)
        self.act.complete_finish()
        st.group = "POST_GAME"
        if not st.run_counted:
            st.run_counted = True
            from . import readout
            coins = xp = None
            box = False
            try:
                coins, xp = readout.result_coins(frame), readout.result_xp(frame)
                box = readout.result_has_box(frame)
            except Exception:
                pass
            rec = self.metrics.add_run(time.monotonic() - st.cycle_t0 if st.cycle_t0 else 0.0,
                                       coins=coins, xp=xp, extra={"box_badge": box})
            self.log(f"   💰 เหรียญ {coins if coins is not None else '?'}  XP {xp if xp is not None else '?'}"
                     + ("  📦 ได้กล่องสุ่ม" if box else ""))
            self._notify("round", f"จบรอบ {rec['round']}: เหรียญ {coins}, XP {xp}, ใช้เวลา {rec['cycle_s']}s")
            st.crashes = 0
            st.bought_this_cycle = False
            self.log(f"📊 {self.metrics.summary()}")
            self._emit_stats()

    def _on_mystery_box(self, st: LoopState, frame) -> None:
        self.log("🎁 MYSTERY_BOX")
        try:
            from . import readout
            grades = readout.box_grades(frame)
        except Exception:
            grades = []
        if grades:
            self.metrics.add_boxes(grades)
            self.log(f"   📦 กล่อง: {', '.join(grades)}")
            self._notify("boxes", f"ได้กล่องสุ่ม: {', '.join(grades)}")
        self.act.accept_mystery_box()
        self.human.pause(2.5, 3.5, key="after-box", should_stop=self.should_stop)
        st.group = "POST_GAME"
        st.last_stage = None

    def _on_anti_bot(self, st: LoopState, frame) -> None:
        self._notify("card", "เจอหน้า Find the jumping card")
        self.cards.handle()
        st.last_stage = None

    def _on_connection_lost(self, st: LoopState, frame) -> None:
        self.log("🔌 การเชื่อมต่อหลุด (CONNECTION_LOST)")
        self.act.handle_connection_lost()         # cookierun-classic-bot's unused Reload path
        if self.should_stop():
            return
        if self.act.still_on("CONNECTION_LOST"):
            self._restart_game(st, "การเชื่อมต่อหลุด (Reload ไม่หาย)")
        else:
            self.log("✅ Reload แล้วเน็ตกลับมา — ไม่ต้องรีสตาร์ทเกม")
            st.last_stage = None

    # ------------------------------------------------------------------ recovery
    def _restart_game(self, st: LoopState, reason: str) -> None:
        self.log(f"🔄 รีสตาร์ทเกม: {reason}")
        self._discard_recording(st)
        if not self.dev.restart_app(self.should_stop):
            return
        self.human.pause(4.0, 6.5, key="after-restart", should_stop=self.should_stop)
        self.act.close_announcement_dialog()
        now = time.monotonic()
        st.session_start = now
        st.session_reset_after = self._new_session_interval()
        st.last_lives = now
        st.lives_after = self._new_lives_interval()
        st.group = "PRE_GAME"
        st.last_stage = None
        st.is_first_game = True
        st.last_known = st.last_detected = now
        st.bought_this_cycle = False
        st.retaps = 0
        st.quiet_until = now + 60.0
        st.unknown_since, st.unknown_prev, st.unknown_backs = None, None, 0
        st.start_after = None

    def _recover(self, st: LoopState) -> None:
        self.human.sleep(self.human.value("recover-wait", 3, 6, 0.5), self.should_stop)
        if self.should_stop():
            return
        self.connect()
        if self.s.features.ai_play:
            self._start_fastcap()
        self._restart_game(st, "กู้ระบบหลัง error")
