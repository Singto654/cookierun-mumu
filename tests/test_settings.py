import pytest

from crbot import coords
from crbot.settings import (DEFAULT_CONFIG, MIN_TAP_DELAY_S, SettingsError, build_settings,
                            load_settings)


def test_shipped_config_loads_without_warnings():
    s = load_settings(DEFAULT_CONFIG)
    assert s.warnings == ()
    assert s.humanize.delay_min_s >= MIN_TAP_DELAY_S
    assert s.humanize.delay_max_s > s.humanize.delay_min_s


def test_delay_below_one_second_is_raised_to_floor():
    s = build_settings({"humanize": {"delay_min_s": 0.2, "delay_max_s": 0.4}})
    assert s.humanize.delay_min_s == MIN_TAP_DELAY_S
    assert s.humanize.delay_max_s >= MIN_TAP_DELAY_S + 0.5
    assert len(s.warnings) == 2


def test_desired_boost_is_case_insensitive_and_validated():
    s = build_settings({"features": {"desired_boost": "double coins"}})
    assert s.features.desired_boost == "Double Coins"
    assert s.desired_boost_templates == coords.BOOSTS["Double Coins"]
    with pytest.raises(SettingsError):
        build_settings({"features": {"desired_boost": "Infinite Coins"}})


def test_overrides_merge_into_file_values():
    s = load_settings(DEFAULT_CONFIG, {"features": {"fast_start": True},
                                       "device": {"serial": "127.0.0.1:16384"}})
    assert s.features.fast_start is True
    assert s.device.serial == "127.0.0.1:16384"
    assert s.features.relic is True                     # untouched value kept


def test_bad_values_raise():
    with pytest.raises(SettingsError):
        build_settings({"features": {"fast_start": "maybe"}})
    with pytest.raises(SettingsError):
        build_settings({"ai": {"jump_button": [5000, 10]}})


def test_wait_between_games_respects_floor():
    s = build_settings({"features": {"wait_between_games_s": [0, 0.2]}})
    assert s.features.wait_between_games_s[0] >= MIN_TAP_DELAY_S
