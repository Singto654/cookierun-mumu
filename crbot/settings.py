"""Load config.yaml into frozen dataclasses (pattern from cookierun-classic's config.py).

The user's rule is enforced here, not just documented: every tap pause is at least
MIN_TAP_DELAY_S and the pause range is always wide enough for consecutive pauses to differ.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import coords

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"
TEMPLATE_DIR = ROOT / "templates"

MIN_TAP_DELAY_S = 1.0      # user rule: wait at least 1 s after every tap
MIN_DELAY_SPREAD_S = 0.5   # keep a real range so consecutive pauses never repeat


class SettingsError(Exception):
    pass


@dataclass(frozen=True)
class DeviceSettings:
    adb_path: str = ""
    serial: str = ""
    mumu_index: int = 0
    package: str = "com.devsisters.crg"
    window_title: str = ""
    capture: str = "auto"           # auto = MuMu IPC (background) then adb | ipc | adb


@dataclass(frozen=True)
class HumanizeSettings:
    delay_min_s: float = 1.0
    delay_max_s: float = 2.0
    min_delay_gap_s: float = 0.08
    tap_half_px: int = 15
    min_point_gap_px: int = 4
    history: int = 8
    press_ms: tuple[int, int] = (45, 120)


@dataclass(frozen=True)
class FeatureSettings:
    fast_start: bool = False
    cookie_relay: bool = False
    fast_start_buy: str = "auto"     # auto = buy only when stock is 0 | always | never
    cookie_relay_buy: str = "auto"
    desired_boost: str = ""
    relic: bool = True
    lives: bool = True
    lives_every_min: tuple[float, float] = (25.0, 35.0)
    wait_between_games_s: tuple[float, float] = (30.0, 60.0)
    session_reset: bool = True
    session_reset_hours: tuple[float, float] = (1.5, 3.0)
    ai_play: bool = False
    max_runs: int = 0
    max_hours: float = 0.0            # stop after this many hours (0 = no limit)
    fast_start_min_stock: int = 1     # auto buying: buy when the stock badge is below this
    cookie_relay_min_stock: int = 1
    # "Buy some Boosts!" top-row tiles: on = keep ticked, off = keep unticked, leave = don't touch
    boost_tiles: tuple = (("hp_potion", "leave"), ("pocket_watch", "leave"), ("double_xp", "leave"))

    @property
    def tile_states(self) -> dict:
        return dict(self.boost_tiles)


TILE_STATES = ("on", "off", "leave")
BUY_MODES = ("auto", "always", "never")


def _buy_mode(value, name: str) -> str:
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "always" if value else "never"
    v = str(value).strip().lower()
    v = {"when_empty": "auto", "true": "always", "false": "never", "": "auto"}.get(v, v)
    if v not in BUY_MODES:
        raise SettingsError(f"features.{name}: ใช้ได้ auto, always, never (ได้ {value!r})")
    return v


def _tile_state(value, name: str) -> str:
    if value is None:
        return "leave"
    if isinstance(value, bool):
        return "on" if value else "off"
    v = str(value).strip().lower()
    alias = {"true": "on", "yes": "on", "ติ๊ก": "on", "false": "off", "no": "off",
             "ไม่ติ๊ก": "off", "": "leave", "ไม่แตะ": "leave", "none": "leave"}
    v = alias.get(v, v)
    if v not in TILE_STATES:
        raise SettingsError(f"features.boost_tiles.{name}: ใช้ได้ on, off, leave (ได้ {value!r})")
    return v


@dataclass(frozen=True)
class AiSettings:
    jump_button: tuple[int, int] = (158, 588)      # where the user's MuMu Space key sits
    slide_button: tuple[int, int] = (1092, 583)    # where the user's MuMu Shift key sits
    button_half_px: int = 40
    jump_hold_ms: int = 100
    slide_grace_s: float = 0.40
    slide_min_hold_s: float = 1.5
    slide_max_hold_s: float = 3.0   # never hold slide longer than this (labels cap at 3 s too)
    decision_hz: int = 30


@dataclass(frozen=True)
class RecoverySettings:
    stage_retap_s: tuple[float, float] = (8.0, 14.0)
    max_retaps: int = 3
    no_stage_restart_min: float = 10.0
    in_game_restart_min: float = 20.0
    max_cycle_crashes: int = 3


@dataclass(frozen=True)
class CardSettings:
    auto_solve: bool = True
    margin_ok: float = 3.0
    manual_wait_s: float = 120.0          # 0 = wait for a human forever on unclear boards
    between_taps_s: tuple[float, float] = (1.2, 2.5)
    after_round_s: tuple[float, float] = (4.0, 6.0)
    max_rounds: int = 6
    save_boards: bool = True


POLICIES = ("auto", "rule", "learned")


@dataclass(frozen=True)
class LearnSettings:
    policy: str = "auto"            # auto = learned model if one exists, else rule-based
    device: str = "auto"            # auto / cpu / nvidia / amd (training + running the model)
    jump_key: str = "space"         # keys you press in MuMu while recording a demo
    slide_key: str = "shift"
    stop_key: str = "f10"
    record_fps: float = 30.0
    record_self: bool = True        # bot records its own AI runs (self-learning data)
    retrain_every: int = 10         # retrain after this many new self runs (0 = manual only)
    keep_best_runs: int = 30        # self runs kept, longest survival first (human runs: all)
    epochs: int = 20
    explore: float = 0.05           # try a non-greedy action on UNSURE frames during self-play
    conf_jump: float = 0.60
    conf_slide: float = 0.50
    jump_cooldown_s: float = 0.30
    max_train_frames: int = 80000
    min_model_score: float = 0.55   # auto policy ignores a model that validated below this
    self_keep_ratio: float = 0.8    # bot runs must survive >= ratio x your demos to be learned from


@dataclass(frozen=True)
class Settings:
    device: DeviceSettings = field(default_factory=DeviceSettings)
    humanize: HumanizeSettings = field(default_factory=HumanizeSettings)
    features: FeatureSettings = field(default_factory=FeatureSettings)
    ai: AiSettings = field(default_factory=AiSettings)
    recovery: RecoverySettings = field(default_factory=RecoverySettings)
    cards: CardSettings = field(default_factory=CardSettings)
    learn: LearnSettings = field(default_factory=LearnSettings)
    debug_dir: str = "debug_screens"
    log_dir: str = "logs"
    warnings: tuple[str, ...] = ()

    @property
    def desired_boost_templates(self):
        name = self.features.desired_boost
        return coords.BOOSTS.get(name) if name else None

    @property
    def buy_any_boost(self) -> bool:
        return self.features.desired_boost == coords.ANY_BOOST


# ---------------------------------------------------------------- parsing helpers
def _bool(value, default: bool, name: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "on"}:
            return True
        if v in {"0", "false", "no", "off", ""}:
            return False
    raise SettingsError(f"{name}: ต้องเป็น true/false (ได้ {value!r})")


def _num(value, default, name: str, cast=float):
    if value is None:
        return default
    try:
        return cast(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"{name}: ต้องเป็นตัวเลข (ได้ {value!r})") from exc


def _pair(value, default, name: str, cast=float) -> tuple:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        value = [value, value]
    try:
        a, b = (cast(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"{name}: ต้องเป็น [ต่ำสุด, สูงสุด] (ได้ {value!r})") from exc
    return (a, b) if a <= b else (b, a)


def _point(value, default, name: str) -> tuple[int, int]:
    if value is None:
        return default
    try:
        x, y = (int(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"{name}: ต้องเป็น [x, y] (ได้ {value!r})") from exc
    if not (0 <= x < coords.CANON_W and 0 <= y < coords.CANON_H):
        raise SettingsError(f"{name}: ({x}, {y}) อยู่นอกจอ 1280x720")
    return (x, y)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_boost(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return ""
    if name.lower() == coords.ANY_BOOST.lower():
        return coords.ANY_BOOST
    for known in coords.BOOSTS:
        if known.lower() == name.lower():
            return known
    raise SettingsError(
        f"features.desired_boost: ไม่รู้จัก {name!r} — ใช้ได้: "
        + ", ".join([coords.ANY_BOOST, *coords.BOOSTS]))


# ---------------------------------------------------------------- public API
def load_raw(path=None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError as exc:
        raise SettingsError(f"ไม่พบไฟล์ตั้งค่า: {path}") from exc
    except yaml.YAMLError as exc:
        raise SettingsError(f"config.yaml อ่านไม่ได้: {exc}") from exc


def build_settings(raw: dict) -> Settings:
    warnings: list[str] = []
    d = raw.get("device") or {}
    h = raw.get("humanize") or {}
    f = raw.get("features") or {}
    a = raw.get("ai") or {}
    r = raw.get("recovery") or {}

    device = DeviceSettings(
        adb_path=str(d.get("adb_path") or ""),
        serial=str(d.get("serial") or ""),
        mumu_index=_num(d.get("mumu_index"), 0, "device.mumu_index", int),
        package=str(d.get("package") or "com.devsisters.crg"),
        window_title=str(d.get("window_title") or ""),
        capture=str(d.get("capture") or "auto").strip().lower(),
    )
    if device.capture not in ("auto", "ipc", "adb"):
        raise SettingsError(f"device.capture: ใช้ได้ auto, ipc, adb (ได้ {device.capture!r})")

    dmin = _num(h.get("delay_min_s"), 1.0, "humanize.delay_min_s")
    dmax = _num(h.get("delay_max_s"), 2.0, "humanize.delay_max_s")
    if dmin < MIN_TAP_DELAY_S:
        warnings.append(f"humanize.delay_min_s={dmin} ต่ำกว่ากฎ — ปรับเป็น {MIN_TAP_DELAY_S}")
        dmin = MIN_TAP_DELAY_S
    if dmax < dmin + MIN_DELAY_SPREAD_S:
        new_max = round(dmin + max(MIN_DELAY_SPREAD_S, 1.0), 2)
        warnings.append(f"humanize.delay_max_s={dmax} แคบเกินไป — ปรับเป็น {new_max}")
        dmax = new_max
    press = _pair(h.get("press_ms"), (45, 120), "humanize.press_ms", int)
    if press[0] < 20 or press[1] - press[0] < 20:
        warnings.append(f"humanize.press_ms={list(press)} แคบ/สั้นเกินไป — ใช้ [45, 120]")
        press = (45, 120)
    humanize = HumanizeSettings(
        delay_min_s=dmin,
        delay_max_s=dmax,
        min_delay_gap_s=max(0.02, _num(h.get("min_delay_gap_s"), 0.08, "humanize.min_delay_gap_s")),
        tap_half_px=max(3, _num(h.get("tap_half_px"), 15, "humanize.tap_half_px", int)),
        min_point_gap_px=max(1, _num(h.get("min_point_gap_px"), 4, "humanize.min_point_gap_px", int)),
        history=max(1, _num(h.get("history"), 8, "humanize.history", int)),
        press_ms=press,
    )
    # A box of (2*half+1)^2 pixels must comfortably hold `history` points `gap` apart.
    box_area = (2 * humanize.tap_half_px + 1) ** 2
    if humanize.history * humanize.min_point_gap_px ** 2 * 2 > box_area:
        warnings.append("humanize: กรอบสุ่มเล็กเกินกับ history/min_point_gap — บอทจะเลือกจุดที่ห่างที่สุดแทน")

    features = FeatureSettings(
        fast_start=_bool(f.get("fast_start"), False, "features.fast_start"),
        cookie_relay=_bool(f.get("cookie_relay"), False, "features.cookie_relay"),
        fast_start_buy=_buy_mode(f.get("fast_start_buy"), "fast_start_buy"),
        cookie_relay_buy=_buy_mode(f.get("cookie_relay_buy"), "cookie_relay_buy"),
        desired_boost=_resolve_boost(f.get("desired_boost")),
        relic=_bool(f.get("relic"), True, "features.relic"),
        lives=_bool(f.get("lives"), True, "features.lives"),
        lives_every_min=_pair(f.get("lives_every_min"), (25.0, 35.0), "features.lives_every_min"),
        wait_between_games_s=_pair(f.get("wait_between_games_s"), (30.0, 60.0),
                                   "features.wait_between_games_s"),
        session_reset=_bool(f.get("session_reset"), True, "features.session_reset"),
        session_reset_hours=_pair(f.get("session_reset_hours"), (1.5, 3.0),
                                  "features.session_reset_hours"),
        ai_play=_bool(f.get("ai_play"), False, "features.ai_play"),
        max_runs=max(0, _num(f.get("max_runs"), 0, "features.max_runs", int)),
        max_hours=max(0.0, _num(f.get("max_hours"), 0.0, "features.max_hours")),
        fast_start_min_stock=max(1, _num(f.get("fast_start_min_stock"), 1, "features.fast_start_min_stock", int)),
        cookie_relay_min_stock=max(1, _num(f.get("cookie_relay_min_stock"), 1, "features.cookie_relay_min_stock", int)),
        boost_tiles=tuple((n, _tile_state((f.get("boost_tiles") or {}).get(n), n))
                          for n in coords.BOOST_TILES),
    )
    unknown = set((f.get("boost_tiles") or {})) - set(coords.BOOST_TILES)
    if unknown:
        raise SettingsError("features.boost_tiles: ไม่รู้จัก " + ", ".join(sorted(unknown))
                            + " — ใช้ได้ " + ", ".join(coords.BOOST_TILES))
    if features.wait_between_games_s[0] < MIN_TAP_DELAY_S:
        features = _replace(features, wait_between_games_s=(
            MIN_TAP_DELAY_S, max(MIN_TAP_DELAY_S + MIN_DELAY_SPREAD_S, features.wait_between_games_s[1])))

    ai = AiSettings(
        jump_button=_point(a.get("jump_button"), (158, 588), "ai.jump_button"),
        slide_button=_point(a.get("slide_button"), (1092, 583), "ai.slide_button"),
        button_half_px=max(5, _num(a.get("button_half_px"), 40, "ai.button_half_px", int)),
        jump_hold_ms=max(0, _num(a.get("jump_hold_ms"), 100, "ai.jump_hold_ms", int)),
        slide_grace_s=max(0.0, _num(a.get("slide_grace_s"), 0.40, "ai.slide_grace_s")),
        slide_min_hold_s=max(0.0, _num(a.get("slide_min_hold_s"), 1.5, "ai.slide_min_hold_s")),
        slide_max_hold_s=max(0.5, _num(a.get("slide_max_hold_s"), 3.0, "ai.slide_max_hold_s")),
        decision_hz=min(120, max(5, _num(a.get("decision_hz"), 30, "ai.decision_hz", int))),
    )

    recovery = RecoverySettings(
        stage_retap_s=_pair(r.get("stage_retap_s"), (8.0, 14.0), "recovery.stage_retap_s"),
        max_retaps=max(1, _num(r.get("max_retaps"), 3, "recovery.max_retaps", int)),
        no_stage_restart_min=max(2.0, _num(r.get("no_stage_restart_min"), 10.0,
                                           "recovery.no_stage_restart_min")),
        in_game_restart_min=max(5.0, _num(r.get("in_game_restart_min"), 20.0,
                                          "recovery.in_game_restart_min")),
        max_cycle_crashes=max(1, _num(r.get("max_cycle_crashes"), 3,
                                      "recovery.max_cycle_crashes", int)),
    )

    c = raw.get("cards") or {}

    def _floor_pair(value, default, name):
        lo, hi = _pair(value, default, name)
        if lo < MIN_TAP_DELAY_S:
            warnings.append(f"{name}={[lo, hi]} ต่ำกว่ากฎ 1 วิ — ปรับขึ้น")
            lo = MIN_TAP_DELAY_S
        return (lo, max(hi, lo + MIN_DELAY_SPREAD_S))

    cards = CardSettings(
        auto_solve=_bool(c.get("auto_solve"), True, "cards.auto_solve"),
        margin_ok=max(0.5, _num(c.get("margin_ok"), 3.0, "cards.margin_ok")),
        manual_wait_s=max(0.0, _num(c.get("manual_wait_s"), 120.0, "cards.manual_wait_s")),
        between_taps_s=_floor_pair(c.get("between_taps_s"), (1.2, 2.5), "cards.between_taps_s"),
        after_round_s=_floor_pair(c.get("after_round_s"), (4.0, 6.0), "cards.after_round_s"),
        max_rounds=max(1, _num(c.get("max_rounds"), 6, "cards.max_rounds", int)),
        save_boards=_bool(c.get("save_boards"), True, "cards.save_boards"),
    )

    lr = raw.get("learn") or {}
    policy = str(lr.get("policy") or "auto").strip().lower()
    if policy not in POLICIES:
        raise SettingsError(f"learn.policy: ใช้ได้ {', '.join(POLICIES)} (ได้ {policy!r})")
    from .learn.device import DEVICES
    from .learn.keys import VK_CODES
    device_choice = str(lr.get("device") or "auto").strip().lower()
    if device_choice not in DEVICES:
        raise SettingsError(f"learn.device: ใช้ได้ {', '.join(DEVICES)} (ได้ {device_choice!r})")
    keys = {}
    for k, default in (("jump_key", "space"), ("slide_key", "shift"), ("stop_key", "f10")):
        name = str(lr.get(k) or default).strip().lower()
        if name not in VK_CODES:
            raise SettingsError(f"learn.{k}: ไม่รู้จักปุ่ม {name!r} — ใช้ได้ เช่น space, shift, w, s, up, down, f10")
        keys[k] = name
    learn = LearnSettings(
        policy=policy, device=device_choice, **keys,
        record_fps=min(60.0, max(10.0, _num(lr.get("record_fps"), 30.0, "learn.record_fps"))),
        record_self=_bool(lr.get("record_self"), True, "learn.record_self"),
        retrain_every=max(0, _num(lr.get("retrain_every"), 10, "learn.retrain_every", int)),
        keep_best_runs=max(1, _num(lr.get("keep_best_runs"), 30, "learn.keep_best_runs", int)),
        epochs=max(1, _num(lr.get("epochs"), 20, "learn.epochs", int)),
        explore=min(0.5, max(0.0, _num(lr.get("explore"), 0.05, "learn.explore"))),
        conf_jump=min(0.99, max(0.34, _num(lr.get("conf_jump"), 0.60, "learn.conf_jump"))),
        conf_slide=min(0.99, max(0.34, _num(lr.get("conf_slide"), 0.50, "learn.conf_slide"))),
        jump_cooldown_s=max(0.0, _num(lr.get("jump_cooldown_s"), 0.30, "learn.jump_cooldown_s")),
        max_train_frames=max(1000, _num(lr.get("max_train_frames"), 80000,
                                        "learn.max_train_frames", int)),
        min_model_score=min(1.0, max(0.0, _num(lr.get("min_model_score"), 0.55, "learn.min_model_score"))),
        self_keep_ratio=min(2.0, max(0.0, _num(lr.get("self_keep_ratio"), 0.8, "learn.self_keep_ratio"))),
    )

    return Settings(device=device, humanize=humanize, features=features, ai=ai,
                    recovery=recovery, cards=cards, learn=learn,
                    debug_dir=str(raw.get("debug_dir") or "debug_screens"),
                    log_dir=str(raw.get("log_dir") or "logs"),
                    warnings=tuple(warnings))


def load_settings(path=None, overrides: dict | None = None) -> Settings:
    raw = load_raw(path)
    if overrides:
        raw = _deep_merge(raw, overrides)
    return build_settings(raw)


def _replace(obj, **changes):
    from dataclasses import replace
    return replace(obj, **changes)
