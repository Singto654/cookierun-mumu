import time

import numpy as np

from crbot import coords
from crbot.actions import Actions
from crbot.bot import NO_BACK_STAGES, RETAP_ACTIONS, Bot, LoopState
from crbot.mumu import candidate_serials, install_dir, mumu_dirs, parse_info, registry_roots


class ScriptedDetector:
    """detect_stage returns scripted answers in order (then None)."""
    def __init__(self, answers):
        self.answers = list(answers)

    def detect_stage(self, frame, names=None, exclude=None):
        return self.answers.pop(0) if self.answers else None

    def detect_templates(self, *a, **k):
        return []


FRAME = np.zeros((720, 1280, 3), np.uint8)


def test_every_tap_is_followed_by_a_floor_pause(fake_device, human, settings, clock):
    act = Actions(fake_device, human, ScriptedDetector([]), settings, log=lambda *_: None)
    act.purchase_fast_start()
    assert [t[0] for t in fake_device.taps] == ["fast_start_item", "purchase"]
    assert len(clock.slept) > 0 and sum(clock.slept) >= 2 * 1.0


def test_retap_table_is_safe():
    assert RETAP_ACTIONS["PURCHASE_ITEM"] == "play_game"     # never re-buys
    assert RETAP_ACTIONS["MAINMENU"] == "start_game"
    assert "ANTI_BOT" not in RETAP_ACTIONS
    assert "CONNECTION_LOST" not in RETAP_ACTIONS
    assert {"MAINMENU", "ANTI_BOT"} <= NO_BACK_STAGES


def _bot_with(fake_device, human, settings):
    bot = Bot(settings, log=lambda *_: None, human=human)
    bot.dev = fake_device
    bot.act = Actions(fake_device, human, bot.det, settings, log=lambda *_: None)
    return bot


def test_stuck_dialog_retaps_then_resets_then_back(fake_device, human, settings):
    bot = _bot_with(fake_device, human, settings)
    st = LoopState(last_stage="LEVEL_UP", stage_since=0.0, retap_after=1.0)
    for _ in range(settings.recovery.max_retaps):
        bot._maybe_retap("LEVEL_UP", st, FRAME, time.monotonic() + 999)
    assert [t[0] for t in fake_device.taps] == ["level_up"] * settings.recovery.max_retaps
    bot._maybe_retap("LEVEL_UP", st, FRAME, time.monotonic() + 999)
    assert fake_device.shell_resets == 1 and fake_device.backs == 1


def test_stuck_main_menu_never_sends_back(fake_device, human, settings):
    bot = _bot_with(fake_device, human, settings)
    st = LoopState(last_stage="MAINMENU", stage_since=0.0, retap_after=1.0,
                   retaps=settings.recovery.max_retaps)
    bot._maybe_retap("MAINMENU", st, FRAME, time.monotonic() + 999)
    assert fake_device.backs == 0 and fake_device.shell_resets == 1
    assert [t[0] for t in fake_device.taps] == ["start"]


def test_purchase_screen_does_not_rebuy_in_same_cycle(fake_device, human, settings):
    from dataclasses import replace
    s = replace(settings, features=replace(settings.features, fast_start=True))
    bot = _bot_with(fake_device, human, s)
    bot.det = ScriptedDetector([])                 # Play "landed": PURCHASE_ITEM gone
    bot.act.det = bot.det
    st = LoopState()
    bot._on_purchase_item(st, FRAME)
    first = [t[0] for t in fake_device.taps]
    assert first == ["fast_start_item", "purchase", "play"]
    fake_device.taps.clear()
    bot._on_purchase_item(st, FRAME)
    assert [t[0] for t in fake_device.taps] == ["play"]
    assert st.group == "IN_GAME"


def test_game_complete_counts_run_once(fake_device, human, settings):
    bot = _bot_with(fake_device, human, settings)
    st = LoopState(cycle_t0=time.monotonic() - 100)
    bot._on_game_complete(st, FRAME)
    bot._on_game_complete(st, FRAME)
    assert bot.metrics.runs() == 1


def test_mumu_serial_candidates_and_info_parsing():
    info = parse_info('{"0": {"adb_host_ip": "127.0.0.1", "adb_port": 16416, "name": "X"}}', 0)
    assert info["adb_port"] == 16416
    c = candidate_serials(0, info)
    assert c[0] == "127.0.0.1:16416"
    assert "127.0.0.1:16384" in c and "127.0.0.1:7555" in c
    assert candidate_serials(2)[0] == "127.0.0.1:16448"
    assert parse_info("not json", 0) == {}


def test_install_dir_from_uninstall_entry():
    """MuMu installed anywhere (other drive/folder): the folder comes from Windows' uninstall
    entry instead of a fixed list of paths."""
    assert install_dir(r"D:\Games\MuMuPlayer", "") == r"D:\Games\MuMuPlayer"
    assert install_dir(r'"D:\Games\MuMu"', "") == r"D:\Games\MuMu"
    assert install_dir("", r'"E:\Apps\MuMuPlayer\uninstall.exe" /S') == r"E:\Apps\MuMuPlayer"
    assert install_dir("", r"E:\Apps\MuMu\uninst.exe") == r"E:\Apps\MuMu"
    assert install_dir("", "") == ""


def test_registry_roots_feed_mumu_dirs():
    roots = registry_roots()
    if not roots:
        import pytest
        pytest.skip("MuMuPlayer is not installed on this machine")
    dirs = mumu_dirs()
    assert any(r in d.parents or d == r for r in roots for d in dirs)


def test_buttons_inside_screen():
    for name in dir(coords):
        if name.endswith(("_BUTTON", "_ITEM", "_POSITION")):
            x, y = getattr(coords, name)[:2]
            assert 0 <= x < coords.CANON_W and 0 <= y < coords.CANON_H, name
