"""Read-only helpers: connection check and calibration screenshot."""
from __future__ import annotations
import os
import time

import cv2

from . import coords
from .bot import Bot
from .settings import ROOT


def check(settings, log=print) -> str | None:
    """Connect, report resolution / missing templates / current screen. Taps nothing."""
    bot = Bot(settings, log=log)
    dev = bot.connect()
    try:
        missing = bot.det.load()
        log("✅ template ครบ" if not missing else "⚠️ template ขาด: " + ", ".join(missing))
        frame = dev.frame()
        stage = bot.det.detect_stage(frame) if frame is not None else None
        log(f"🔎 หน้าจอตอนนี้: {stage or 'ไม่รู้จัก (ปกติถ้าอยู่ระหว่างวิ่งหรือหน้าที่บอทไม่ต้องกด)'}")
        return stage
    finally:
        dev.stop()


def ai_watch(settings, log=print, seconds: float | None = 20.0, should_stop=None) -> dict:
    """Read-only jump/slide advisor (cookierun-classic agents/action_watch): run the AI on
    fast MuMu frames and print what it WOULD press. Sends no input."""
    from types import SimpleNamespace
    from .gameplay import POLICY_SIZE
    from .gestures import ACTION_JUMP, ACTION_NOOP, ACTION_SLIDE
    from .policies.rule_based import StreamingRuleBasedAgent

    names = {ACTION_NOOP: "noop", ACTION_JUMP: "jump", ACTION_SLIDE: "slide"}
    bot = Bot(settings, log=log)
    dev = bot.connect()
    bot._start_fastcap()
    cap = bot.cap
    if cap is None:
        dev.stop()
        raise RuntimeError("จับภาพหน้าต่าง MuMu ไม่ได้ — ให้หน้าต่าง MuMu มองเห็นได้แล้วลองใหม่")
    try:
        from .learn.model import make_policy
        agent, _kind = make_policy(settings, log=log, explore=0.0)
    except Exception:
        agent = StreamingRuleBasedAgent(SimpleNamespace(decision_hz=settings.ai.decision_hz))
    tick = 1.0 / settings.ai.decision_hz
    counts = {"noop": 0, "jump": 0, "slide": 0}
    frames = 0
    t0 = last = time.monotonic()
    log(f"👀 ตรวจ AI แบบไม่กด {'ไม่จำกัดเวลา' if seconds is None else f'{seconds:.0f}s'} — เล่นเกมเองได้ตามปกติ")
    try:
        while (seconds is None or time.monotonic() - t0 < seconds) and not (should_stop and should_stop()):
            ts = time.monotonic()
            raw = cap.frame()
            if raw is None:
                time.sleep(tick)
                continue
            frames += 1
            d = agent.decide(cv2.resize(raw, POLICY_SIZE, interpolation=cv2.INTER_LINEAR))
            name = names.get(d.action, "noop")
            counts[name] += 1
            if d.action != ACTION_NOOP or ts - last >= 1.0:
                f = d.features
                feat = (f"pit={f.pit_ahead} hazard={f.hazard} low={f.low_obstacle} "
                        f"overhead={f.overhead_obstacle} coins={f.coins_ahead}") if f else ""
                log(f"   t={ts - t0:5.1f}s {name:5s} ({d.reason}) {feat}")
                last = ts
            left = tick - (time.monotonic() - ts)
            if left > 0:
                time.sleep(left)
    finally:
        cap.stop()
        dev.stop()
    fps = frames / max(1e-6, time.monotonic() - t0)
    log(f"👀 สรุป: {frames} เฟรม ({fps:.1f} fps)  jump={counts['jump']}  slide={counts['slide']}")
    return counts


def record(settings, log=print, should_stop=None):
    """Record your own play as training data (you press the keys; the bot taps nothing)."""
    from .learn.record import record_human
    return record_human(settings, log=log, should_stop=should_stop)


def train_model(settings, log=print, should_stop=None, epochs: int | None = None) -> dict:
    """Train on everything in data/runs and deploy if it is no worse than the current model."""
    from .learn.dataset import list_runs
    from .learn.train import retrain_and_maybe_deploy
    from .learn import RUNS_DIR
    runs = list_runs(RUNS_DIR)
    human = sum(r["source"] == "human" for r in runs)
    log(f"📚 ข้อมูล: {len(runs)} รอบ (ของคุณ {human}, ของบอท {len(runs) - human})")
    lr = settings.learn
    return retrain_and_maybe_deploy(RUNS_DIR, epochs=epochs or lr.epochs,
                                    max_frames=lr.max_train_frames, device=lr.device,
                                    log=log, should_stop=should_stop,
                                    keep_ratio=lr.self_keep_ratio)


def bg_test(settings, log=print, seconds: float = 10.0, should_stop=None) -> dict:
    """Does MuMu keep drawing while covered / minimised? Minimise MuMu, run this, and see
    whether captured frames still change. Taps nothing."""
    from .detection import frame_diff, snapshot
    bot = Bot(settings, log=log)
    dev = bot.connect()
    try:
        if dev.ipc is None:
            log("❌ จับภาพผ่าน MuMu IPC ไม่ได้ — โหมดเบื้องหลังใช้ไม่ได้บนเครื่องนี้")
            return {"ipc": False}
        log(f"🔬 เก็บภาพ {seconds:.0f} วิ — ย่อหรือบังหน้าต่าง MuMu ได้เลย")
        prev, changes, n = None, 0, 0
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds and not (should_stop and should_stop()):
            f = dev.frame()
            if f is not None:
                n += 1
                snap = snapshot(f)
                if prev is not None and frame_diff(snap, prev) > 0.3:
                    changes += 1
                prev = snap
            time.sleep(0.5)
    finally:
        dev.stop()
    moving = changes >= 2
    log(f"🔬 ได้ {n} ภาพ เปลี่ยน {changes} ครั้ง → "
        + ("MuMu ยังทำงานเบื้องหลังได้" if moving else
           "ภาพนิ่ง: ถ้าเกมควรขยับอยู่ แปลว่า MuMu หยุดวาดตอนย่อ — ให้บังหน้าต่างแทนการย่อ"))
    return {"ipc": True, "frames": n, "changes": changes, "moving": moving}


def gpu_info(settings, log=print) -> dict:
    from .learn.device import available, resolve
    av = available()
    if not av["torch"]:
        log("❌ ยังไม่ได้ติดตั้ง PyTorch — รัน install.ps1 -Gpu cpu|nvidia|amd")
        return av
    log(f"PyTorch {av['torch']}")
    log(f"  NVIDIA CUDA : {av['nvidia'] or 'ไม่มี'}")
    log(f"  AMD ROCm    : {av['amd_rocm'] or 'ไม่มี'}")
    log(f"  AMD DirectML: {av['amd_directml'] or 'ไม่มี'}")
    _dev, label = resolve(settings.learn.device, log)
    log(f"learn.device = {settings.learn.device} → จะใช้ {label}")
    return av


def _all_buttons():
    for name in dir(coords):
        if name.endswith(("_BUTTON", "_ITEM", "_POSITION")):
            val = getattr(coords, name)
            if isinstance(val, tuple) and len(val) >= 2:
                yield name, val


def screenshot(settings, log=print) -> tuple[str, str]:
    """Save the screen (1280x720) plus a copy with every button's random-tap box drawn,
    for checking coordinates (e.g. ai.jump_button / ai.slide_button)."""
    bot = Bot(settings, log=log)
    dev = bot.connect()
    try:
        frame = dev.frame()
    finally:
        dev.stop()
    if frame is None:
        raise RuntimeError("จับภาพหน้าจอไม่ได้")
    out_dir = os.path.join(str(ROOT), settings.debug_dir)
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw_path = os.path.join(out_dir, f"screen_{stamp}.png")
    cv2.imwrite(raw_path, frame)
    ann = frame.copy()
    half = settings.humanize.tap_half_px
    for name, b in _all_buttons():
        hw = b[2] if len(b) > 2 else half
        hh = b[3] if len(b) > 3 else half
        cv2.rectangle(ann, (b[0] - hw, b[1] - hh), (b[0] + hw, b[1] + hh), (0, 255, 255), 1)
        cv2.putText(ann, name.replace("_BUTTON", "").lower()[:18], (b[0] - hw, b[1] - hh - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1, cv2.LINE_AA)
    ai = settings.ai
    for label, (x, y) in (("ai jump", ai.jump_button), ("ai slide", ai.slide_button)):
        h = ai.button_half_px
        cv2.rectangle(ann, (x - h, y - h), (x + h, y + h), (255, 0, 255), 2)
        cv2.putText(ann, label, (x - h, y - h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 0, 255), 1, cv2.LINE_AA)
    ann_path = os.path.join(out_dir, f"screen_{stamp}_buttons.png")
    cv2.imwrite(ann_path, ann)
    log(f"🖼️ บันทึก {raw_path}")
    log(f"🖼️ บันทึก {ann_path} (กรอบเหลือง = พื้นที่สุ่มกดของแต่ละปุ่ม, ม่วง = ปุ่ม AI)")
    return raw_path, ann_path
