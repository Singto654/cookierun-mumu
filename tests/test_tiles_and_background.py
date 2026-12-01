"""Boost tiles (real screenshots), selectable wait, background capture via MuMu IPC."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from crbot import coords
from crbot.actions import Actions
from crbot.detection import tile_checked, tile_yellow_share
from crbot.device import AdbDevice
from crbot.mumu_ipc import IpcFrames, find_mumu_root_and_dll
from crbot.settings import MIN_TAP_DELAY_S, SettingsError, build_settings
from crbot.sysutil import keep_awake

FIX = Path(__file__).parent / "fixtures"
CHECKED = cv2.imread(str(FIX / "purchase_tiles_checked.png"))   # live MuMu, all 3 ticked


def _unchecked_frame():
    """The live screen with the user's own UNTICKED tile crop pasted over the tile row."""
    f = CHECKED.copy()
    crop = cv2.imread(str(FIX / "tiles_unchecked_crop.png"))
    x0, y0 = coords.BOOST_TILES["hp_potion"][:2]
    x1 = coords.BOOST_TILES["double_xp"][0] + coords.BOOST_TILES["double_xp"][2]
    y1 = y0 + coords.BOOST_TILES["hp_potion"][3]
    f[y0:y1, x0:x1] = cv2.resize(crop, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return f


UNCHECKED = _unchecked_frame()


def test_tile_states_on_real_screens():
    for n in coords.BOOST_TILES:
        assert tile_checked(CHECKED, n), (n, tile_yellow_share(CHECKED, n))
        assert not tile_checked(UNCHECKED, n), (n, tile_yellow_share(UNCHECKED, n))


class TileDevice:
    """Purchase screen whose tiles toggle when tapped."""
    def __init__(self, checked):
        self.state = dict(checked)
        self.taps = []

    def frame(self):
        f = CHECKED.copy()
        for n, on in self.state.items():
            if not on:
                x, y, w, h = coords.BOOST_TILES[n]
                f[y:y + h, x:x + w] = UNCHECKED[y:y + h, x:x + w]
        return f

    def tap(self, key, x, y, hw=None, hh=None):
        self.taps.append(key)
        if key.startswith("tile:"):
            n = key[5:]
            self.state[n] = not self.state[n]
        return (x, y)


class PurchaseDet:
    def detect_stage(self, f, names=None, exclude=None):
        return "PURCHASE_ITEM"


def test_ensure_tiles_ticks_and_unticks_only_what_differs(human, settings):
    dev = TileDevice({"hp_potion": False, "pocket_watch": True, "double_xp": True})
    act = Actions(dev, human, PurchaseDet(), settings, log=lambda *_: None)
    ok = act.ensure_boost_tiles({"hp_potion": "on", "pocket_watch": "off", "double_xp": "leave"})
    assert ok
    assert sorted(dev.taps) == ["tile:hp_potion", "tile:pocket_watch"]
    assert dev.state == {"hp_potion": True, "pocket_watch": False, "double_xp": True}


def test_ensure_tiles_leave_all_taps_nothing(human, settings):
    dev = TileDevice({n: False for n in coords.BOOST_TILES})
    act = Actions(dev, human, PurchaseDet(), settings, log=lambda *_: None)
    assert act.ensure_boost_tiles({n: "leave" for n in coords.BOOST_TILES})
    assert dev.taps == []


def test_ensure_tiles_gives_up_when_taps_do_nothing(human, settings):
    class Deaf(TileDevice):
        def tap(self, key, x, y, hw=None, hh=None):
            self.taps.append(key)
            return (x, y)
    dev = Deaf({n: False for n in coords.BOOST_TILES})
    act = Actions(dev, human, PurchaseDet(), settings, log=lambda *_: None)
    assert act.ensure_boost_tiles({"hp_potion": "on"}) is False
    assert dev.taps.count("tile:hp_potion") == 3          # bounded retries, no spam


def test_settings_tiles_wait_and_capture():
    s = build_settings({"features": {"boost_tiles": {"hp_potion": True, "double_xp": "off"},
                                     "wait_between_games_s": [5, 8]},
                        "device": {"capture": "IPC"}})
    assert s.features.tile_states == {"hp_potion": "on", "pocket_watch": "leave", "double_xp": "off"}
    assert s.features.wait_between_games_s == (5.0, 8.0)
    assert s.device.capture == "ipc"
    assert build_settings({}).features.tile_states == {n: "leave" for n in coords.BOOST_TILES}
    assert build_settings({"features": {"wait_between_games_s": [0, 0]}}).features.wait_between_games_s[0] >= MIN_TAP_DELAY_S
    with pytest.raises(SettingsError):
        build_settings({"features": {"boost_tiles": {"rocket": "on"}}})
    with pytest.raises(SettingsError):
        build_settings({"features": {"boost_tiles": {"hp_potion": "maybe"}}})
    with pytest.raises(SettingsError):
        build_settings({"device": {"capture": "webcam"}})


class FakeIpc:
    def __init__(self, frame):
        self.f = frame
        self.connected = True

    def capture(self):
        return self.f

    def close(self):
        pass


def test_device_frame_prefers_ipc_and_falls_back_to_adb(human, monkeypatch):
    dev = AdbDevice("adb", "sim:0", human, log=lambda *_: None)
    dev.ipc = FakeIpc(np.full((1080, 1920, 3), 7, np.uint8))
    monkeypatch.setattr(dev, "screenshot_raw", lambda: (_ for _ in ()).throw(AssertionError("adb used")))
    f = dev.frame()
    assert f.shape == (720, 1280, 3) and int(f[0, 0, 0]) == 7      # canonicalised IPC frame
    dev.ipc = FakeIpc(None)                                          # IPC hiccup -> adb
    monkeypatch.setattr(dev, "screenshot_raw", lambda: np.full((720, 1280, 3), 9, np.uint8))
    assert int(dev.frame()[0, 0, 0]) == 9
    assert dev.capture_label.startswith("MuMu IPC")


def test_ipc_frames_wrapper():
    frames = IpcFrames(FakeIpc(np.zeros((720, 1280, 3), np.uint8)))
    assert frames.start() and frames.frame().shape == (720, 1280, 3)
    frames.stop()
    assert frames.ok is False


def test_keep_awake_without_display():
    keep_awake(True, display=False)
    keep_awake(False)


def test_mumu_dll_found_on_this_machine():
    root, dll = find_mumu_root_and_dll()
    if dll is None:
        pytest.skip("MuMu not installed here")
    assert dll.endswith("external_renderer_ipc.dll") and Path(root).is_dir()
