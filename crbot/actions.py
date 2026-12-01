"""Per-screen button actions (from cookierun-classic-bot/actions.py), rebuilt on Humanizer.

Every tap goes through _tap(): a fresh point inside the button box, then a fresh pause of
at least delay_min_s (>= 1 s). Loops that were unbounded in the original (scroll-to-top,
quick send-lives) now have caps so they cannot hang the bot.
"""
from __future__ import annotations
import time

from . import coords


def alert_user() -> None:
    """Audible ping (Windows exclamation); silent no-op elsewhere. From cookierun-classic."""
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except Exception:
        pass


class Actions:
    def __init__(self, dev, human, detector, settings, log=print, should_stop=None):
        self.dev = dev
        self.human = human
        self.det = detector
        self.s = settings
        self.log = log
        self.should_stop = should_stop

    # ------------------------------------------------------------------ helpers
    def stopped(self) -> bool:
        return bool(self.should_stop and self.should_stop())

    def _tap(self, key: str, button, lo: float | None = None, hi: float | None = None,
             pause_key: str = "tap-delay"):
        if self.stopped():
            return None
        x, y = button[0], button[1]
        hw = button[2] if len(button) > 2 else None
        hh = button[3] if len(button) > 3 else None
        pt = self.dev.tap(key, x, y, hw, hh)
        secs = self.human.pause(lo, hi, key=pause_key, should_stop=self.should_stop)
        self.log(f"   👆 {key} @ {pt[0]},{pt[1]}  ⏳ {secs:.2f}s")
        return pt

    def _poll_sleep(self, lo: float = 0.4, hi: float = 0.8) -> None:
        self.human.sleep(self.human.poll_interval(lo, hi), self.should_stop)

    def screen(self):
        return self.dev.frame()

    def still_on(self, stage: str, polls: int = 2) -> bool:
        """True if `stage` is still on screen in each of `polls` fresh captures."""
        for i in range(polls):
            f = self.screen()
            if f is None or self.det.detect_stage(f, [stage]) != stage:
                return False
            if i < polls - 1:
                self._poll_sleep(0.5, 0.9)
        return True

    # ------------------------------------------------------------------ game flow
    def start_game(self):
        self.log("🏁 กด Start")
        self._tap("start", coords.START_BUTTON)

    def play_game(self):
        self.log("🎮 กด Play")
        self._tap("play", coords.PLAY_BUTTON)

    def purchase_fast_start(self):
        self.log("🛒 ซื้อ Fast Start")
        self._tap("fast_start_item", coords.FAST_START_ITEM)
        self._tap("purchase", coords.PURCHASE_BUTTON)

    def purchase_cookie_relay(self):
        self.log("🛒 ซื้อ Cookie Relay")
        self._tap("cookie_relay_item", coords.COOKIE_RELAY_ITEM)
        self._tap("purchase", coords.PURCHASE_BUTTON)

    def purchase_random_boost(self):
        self.log("🛒 ซื้อ Random Boost 1 ครั้ง (ได้อะไรก็ใช้อันนั้น)")
        self._tap("random_boost_item", coords.RANDOM_BOOST_ITEM)
        self._tap("purchase", coords.PURCHASE_BUTTON)

    def _wait_stage(self, stage: str, timeout_s: float = 6.0):
        """First frame showing `stage` within timeout_s, else None."""
        t0 = time.monotonic()
        while not self.stopped() and time.monotonic() - t0 < timeout_s:
            f = self.screen()
            if f is not None and self.det.detect_stage(f, [stage]) == stage:
                return f
            self._poll_sleep(0.4, 0.7)
        return None

    def ensure_boost_tiles(self, wanted: dict, attempts: int = 3) -> bool:
        """Tick / untick the 'Buy some Boosts!' top-row tiles to match `wanted`
        ({name: 'on'|'off'|'leave'}). Taps only tiles in the wrong state, re-checks after
        every pass. Returns True when every on/off tile is verified."""
        from .detection import tile_checked
        targets = {n: s for n, s in wanted.items() if s in ("on", "off")}
        if not targets:
            return True
        h = coords.BOOST_TILE_TAP_HALF
        for _ in range(attempts):
            if self.stopped():
                return False
            f = self.screen()
            if f is None or self.det.detect_stage(f, ["PURCHASE_ITEM"]) != "PURCHASE_ITEM":
                self.log("⚠️ ไม่เห็นหน้าซื้อของ — ข้ามการติ๊กช่องบูสต์")
                return False
            wrong = [n for n, s in targets.items() if tile_checked(f, n) != (s == "on")]
            if not wrong:
                return True
            for n in wrong:
                x, y, w, hh = coords.BOOST_TILES[n]
                verb = "ติ๊ก" if targets[n] == "on" else "เอาติ๊กออก"
                self.log(f"   ✅ {verb} {coords.BOOST_TILE_LABELS[n]}")
                self._tap(f"tile:{n}", (x + w // 2, y + hh // 2 - 10, h, h))
        f = self.screen()
        ok = f is not None and all(tile_checked(f, n) == (s == "on") for n, s in targets.items())
        if not ok:
            self.log("⚠️ ติ๊กช่องบูสต์ไม่ตรงตามที่ตั้งไว้หลังลอง 3 รอบ — เล่นต่อแบบที่เป็นอยู่")
        return ok

    def close_pick_boosts(self):
        self.log("🎲 ปิดหน้า Pick desired Boosts")
        self._tap("pick_boosts_close", coords.PICK_BOOSTS_CLOSE_BUTTON)

    def select_only_boost(self, name: str, attempts: int = 3) -> bool:
        """In the Pick-desired-Boosts dialog: make `name` the ONLY selected radio (the game
        stops Multi-Buy on ANY selected boost). Returns True once verified on screen."""
        from .detection import radio_is_empty
        h = coords.BOOST_RADIO_HALF
        for _ in range(attempts):
            if self.stopped():
                return False
            f = self.screen()
            if f is None or self.det.detect_stage(f, ["PICK_BOOSTS"]) != "PICK_BOOSTS":
                return False
            empty = {n: radio_is_empty(self.det, f, n) for n in coords.BOOST_RADIOS}
            wrong = [n for n, e in empty.items() if n != name and not e]
            if not wrong and not empty[name]:
                return True
            for n in wrong:
                self.log(f"   🎲 เอาติ๊ก {n} ออก")
                x, y = coords.BOOST_RADIOS[n]
                self._tap(f"radio:{n}", (x, y, h, h))
            if empty[name]:
                self.log(f"   🎲 ติ๊ก {name}")
                x, y = coords.BOOST_RADIOS[name]
                self._tap(f"radio:{name}", (x, y, h, h))
        f = self.screen()
        return (f is not None and not radio_is_empty(self.det, f, name)
                and all(radio_is_empty(self.det, f, n) for n in coords.BOOST_RADIOS if n != name))

    def purchase_desired_random_boost(self, templates, name: str, timeout_s: float = 30.0):
        from .detection import multi_buy_enabled
        self.log(f"🛒 ซื้อ Random Boost (Multi-Buy จนได้ {name})")
        self._tap("random_boost_item", coords.RANDOM_BOOST_ITEM)
        self._tap("multi_purchase", coords.MULTI_PURCHASE_BUTTON)
        if self._wait_stage("PICK_BOOSTS") is None:
            self.log("⚠️ หน้า Pick desired Boosts ไม่ขึ้น — ข้ามการซื้อบูสต์")
            return False
        if not self.select_only_boost(name):
            self.log(f"⚠️ ติ๊ก {name} ไม่สำเร็จ — ปิดหน้าและข้ามการซื้อบูสต์")
            self.close_pick_boosts()
            return False
        f = self.screen()
        if f is None or not multi_buy_enabled(f):
            self.log("⚠️ ปุ่ม Multi-Buy ยังเป็นสีเทา — ปิดหน้าและข้ามการซื้อบูสต์")
            self.close_pick_boosts()
            return False
        self._tap("multi_buy", coords.MULTI_BUY_BUTTON)
        start = time.monotonic()
        while not self.stopped():
            if time.monotonic() - start > timeout_s:
                self.log(f"⏰ ไม่เห็น {name} ภายใน {timeout_s:.0f}s — ข้าม")
                f = self.screen()
                if f is not None and self.det.detect_stage(f, ["PICK_BOOSTS"]) == "PICK_BOOSTS":
                    self.close_pick_boosts()
                return False
            f = self.screen()
            if f is not None and self.det.detect_templates(f, templates, coords.RANDOM_BOOST_REGION):
                self.log(f"✅ ได้ {name} แล้ว")
                return True
            self._poll_sleep()
        return False

    def using_fast_start(self):
        self.log("⚡ ใช้ Fast Start")
        self._tap("fast_start_use", coords.FAST_START_USE_BUTTON)

    def using_cookie_relay(self):
        self.log("🍪 ใช้ Cookie Relay")
        self._tap("cookie_relay_use", coords.COOKIE_RELAY_USE_BUTTON)

    def complete_finish(self):
        self.log("🏆 จบเกม — กดปุ่มเสร็จสิ้น")
        self._tap("complete_finish", coords.COMPLETE_FINISH_BUTTON)

    # ------------------------------------------------------------------ dialogs
    def accept_mystery_box(self):
        self._tap("mystery_box", coords.ACCEPT_MYSTERY_BOX_BUTTON)

    def accept_congratulations(self):
        self._tap("congratulations", coords.ACCEPT_CONGRATULATIONS_BUTTON)

    def accept_level_up(self):
        self._tap("level_up", coords.ACCEPT_LEVEL_UP_BUTTON)

    def accept_daily_checkin(self):
        self._tap("daily_checkin", coords.ACCEPT_DAILY_CHECKIN_BUTTON)

    def accept_daily_checkin_boost_set(self):
        self._tap("daily_checkin_boost_set", coords.ACCEPT_DAILY_CHECKIN_BOOST_SET_BUTTON)

    def accept_daily_treasure(self):
        self._tap("daily_treasure", coords.ACCEPT_DAILY_TREASURE_BUTTON)

    def accept_daily_new(self):
        self._tap("daily_new", coords.ACCEPT_DAILY_NEW_BUTTON)

    def accept_enter_league(self):
        self._tap("enter_league", coords.ACCEPT_ENTER_LEAGUE_BUTTON)

    def accept_league_results(self):
        self._tap("league_results", coords.ACCEPT_LEAGUE_RESULTS_BUTTON)

    def accept_previous_rank_results(self):
        self._tap("previous_rank_results", coords.ACCEPT_PREVIOUS_RANK_RESULTS_BUTTON)

    def accept_too_many_treasures(self):
        self._tap("too_many_treasures", coords.ACCEPT_TOO_MANY_TREASURES_BUTTON)

    def accept_overtake_break_score(self):
        self._tap("overtake_break_score", coords.ACCEPT_OVERTAKE_BREAK_SCORE_BUTTON)

    def open_relic_complete(self):
        self._tap("relic_complete", coords.RELIC_COMPLETE_BUTTON)

    def accept_relic_claim(self):
        self._tap("relic_claim", coords.RELIC_CLAIM_BUTTON)
        self._tap("relic_close", coords.RELIC_CLOSE_BUTTON, 10, 15, pause_key="after-relic")

    def handle_connection_lost(self):
        self.log("🔌 เน็ตหลุด — ลองกด Reload ก่อน")
        self._tap("connection_lost_reload", coords.CONNECTION_LOST_RELOAD_BUTTON, 10, 15,
                  pause_key="after-reload")

    def handle_inactive(self):
        self.log("💤 เกมพักนาน — กด Reload")
        self._tap("inactive_reload", coords.INACTIVE_RELOAD_BUTTON, 10, 15, pause_key="after-reload")

    def dismiss_review(self):
        self.log("⭐ ป้ายขอรีวิว — กด Cancel (ไม่เปิด Store)")
        self._tap("review_cancel", coords.REVIEW_CANCEL_BUTTON)

    def close_party_run_mode(self):
        self._tap("exit_party_run", coords.EXIT_PARTY_RUN_MODE_BUTTON)

    def close_game_settings(self):
        self._tap("exit_game_settings", coords.EXIT_GAME_SETTINGS_BUTTON)

    def close_announcement_dialog(self):
        self.log("🖱️ ปิดประกาศหลังเปิดเกม")
        for i in range(5):
            if self.stopped():
                return
            self._tap("close_announcement", coords.CLOSE_ANNOUNCEMENT_DIALOG_BUTTON)
        self.human.pause(key="after-announcement", should_stop=self.should_stop)
        f = self.screen()
        if f is None:
            return
        if self.det.detect_stage(f, ["PARTY_RUN"]) == "PARTY_RUN":
            self.close_party_run_mode()
        elif self.det.detect_stage(f, ["GAME_SETTINGS"]) == "GAME_SETTINGS":
            self.close_game_settings()

    # ------------------------------------------------------------------ lives
    def handle_send_friend_life(self, max_scrolls: int = 40, max_empty: int = 30):
        self.log("💌 ส่งหัวใจให้เพื่อนทีละคนจากกระดานอันดับ")
        # 1) scroll the leaderboard to the top
        for _ in range(max_scrolls):
            if self.stopped():
                return
            f = self.screen()
            if f is not None and self.det.detect_templates(
                    f, coords.FRIEND_TOP_LEADERBOARD_TEMPLATE, coords.FRIEND_TOP_LEADERBOARD_REGION):
                self.log("✅ ถึงบนสุดแล้ว")
                break
            x, y = coords.LEADERBOARD_BOTTOM_POSITION
            self.dev.swipe("leaderboard_up", x, y - 300, x, y + 300, 150)
            self.human.pause(key="scroll", should_stop=self.should_stop)
        else:
            self.log("⚠️ เลื่อนหาบนสุดไม่เจอ — ข้ามการส่งหัวใจรอบนี้")
            return
        # 2) walk down, tapping every send-life button, until the bottom marker
        empty = 0
        for _ in range(max_scrolls * 4):
            if self.stopped():
                return
            f = self.screen()
            if f is None:
                self._poll_sleep()
                continue
            if self.det.detect_templates(f, coords.FRIEND_BOTTOM_LEADERBOARD_TEMPLATE,
                                         coords.FRIEND_BOTTOM_LEADERBOARD_REGION):
                self.log("✅ ถึงล่างสุด ส่งหัวใจครบแล้ว")
                return
            buttons = self.det.detect_templates(f, coords.FRIEND_SEND_LIFE_TEMPLATE,
                                                coords.FRIEND_SEND_LIFE_REGION)
            if buttons:
                empty = 0
                for bx, by, bw, bh in buttons:
                    self.log("💌 ส่งหัวใจ")
                    self._tap("friend_send_life",
                              (bx + bw // 2, by + bh // 2, max(3, bw // 2 - 4), max(3, bh // 2 - 4)))
                    self._tap("confirm_send_life", coords.CONFIRM_SEND_LIFE_BUTTON)
                    self._tap("close_send_life", coords.CLOSE_SEND_LIFE_DIALOG_BUTTON)
            else:
                empty += 1
                if empty >= max_empty:
                    self.log(f"⚠️ ไม่เจอปุ่มส่งหัวใจ {max_empty} ครั้งติด — เลิก")
                    return
                x, y = coords.LEADERBOARD_TOP_POSITION
                self.dev.swipe("leaderboard_down", x, y + 70, x, y - 70, 150)
                self.human.pause(key="scroll", should_stop=self.should_stop)

    def handle_quick_receive_and_send_lives(self, timeout_s: float = 90.0):
        self.log("✉️ รับ/ส่งหัวใจในกล่องจดหมาย")
        self.human.pause(should_stop=self.should_stop)
        self._tap("mail_box", coords.MAIL_BOX_BUTTON)
        self._tap("mail_lives_tab", coords.MAIL_BOX_LIVES_TAB_BUTTON)
        f = self.screen()
        if f is not None and self.det.detect_templates(
                f, coords.NO_LIVES_TO_RECEIVE_TEMPLATE, coords.NO_LIVES_TO_RECEIVE_REGION):
            self.log("✉️ ไม่มีหัวใจให้รับ — ปิดกล่องจดหมาย")
            self._tap("mail_close", coords.MAIL_BOX_CLOSE_BUTTON)
            return
        self._tap("quick_receive_send", coords.QUICK_RECEIVE_AND_SEND_LIVES_BUTTON)
        t0 = time.monotonic()
        while not self.stopped():
            if time.monotonic() - t0 > timeout_s:
                self.log("⚠️ รับ/ส่งหัวใจนานเกิน — ปิดกล่องจดหมาย")
                self._tap("mail_close", coords.MAIL_BOX_CLOSE_BUTTON)
                return
            f = self.screen()
            if f is None:
                self._poll_sleep()
                continue
            if self.det.detect_templates(f, coords.ALL_LIVES_RECEIVED_AND_SENT_TEMPLATE,
                                         coords.ALL_LIVES_RECEIVED_AND_SENT_REGION):
                self.log("✉️ รับและส่งครบแล้ว")
                self._tap("accept_all_lives", coords.ACCEPT_ALL_LIVES_RECEIVED_AND_SENT_BUTTON)
                self._tap("mail_close", coords.MAIL_BOX_CLOSE_BUTTON)
                return
            if self.det.detect_templates(f, coords.CONFIRM_SEND_LIFE_TEMPLATE,
                                         coords.CONFIRM_SEND_LIFE_REGION):
                self._tap("confirm_send_life", coords.CONFIRM_SEND_LIFE_BUTTON)
            else:
                self._poll_sleep()
