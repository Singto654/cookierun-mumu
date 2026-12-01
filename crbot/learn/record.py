"""Recording for the learning AI.

record_human(): YOU play in MuMu (e.g. Space = jump, Shift = slide via MuMu key mapping).
  The bot sends no input; it saves the play band of every frame (fast window capture) plus
  each key press with its hold length. Stops on the game's result screen, the stop key
  (F10) or after 30 min. (cookierun-classic scripts/recorder.py)
SelfLearner: the bot's own AI runs are recorded too; every `retrain_every` runs it retrains
  on the longest-surviving ones (cookierun-classic self_farm idea) and reloads the model.
"""
from __future__ import annotations
import threading
import time

from . import RUNS_DIR
from .dataset import RunWriter, list_runs, prune_self_runs
from .keys import KeyPoller


def run_name(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"


def record_human(settings, log=print, should_stop=None, max_s: float = 1800.0,
                 runs_root=RUNS_DIR) -> str | None:
    from ..bot import Bot
    from ..gameplay import StageWatcher

    lr = settings.learn
    bot = Bot(settings, log=log)
    dev = bot.connect()
    bot.det.load()
    bot._start_fastcap()
    cap = bot.cap
    if cap is None:
        dev.stop()
        raise RuntimeError("จับภาพหน้าต่าง MuMu ไม่ได้ — ให้หน้าต่าง MuMu มองเห็นได้แล้วลองใหม่")
    writer = RunWriter(runs_root, run_name("human"), "human", lr.record_fps)
    stop = threading.Event()
    poller = KeyPoller(lr.jump_key, lr.slide_key, lr.stop_key,
                       on_down=lambda a, t: writer.key_down(a, t),
                       on_up=lambda a, t: writer.key_up(a, t),
                       on_stop=stop.set)
    watcher = StageWatcher(dev, bot.det, ["GAME_COMPLETE"], bot.human,
                           lambda: stop.is_set() or bool(should_stop and should_stop()))
    log(f"🎬 เริ่มบันทึก — เล่นเองใน MuMu: {lr.jump_key.upper()} = กระโดด, "
        f"{lr.slide_key.upper()} = สไลด์ | หยุดด้วย {lr.stop_key.upper()} หรือจบรอบเอง")
    poller.start()
    t0 = time.monotonic()
    last_log = t0
    watcher_started = False
    try:
        while not stop.is_set() and not (should_stop and should_stop()):
            now = time.monotonic()
            if now - t0 > max_s:
                log("⏰ ครบเวลาสูงสุดของการบันทึก")
                break
            if writer.keys and not watcher_started:
                watcher.start()                      # only look for the result screen once
                watcher_started = True               # you have actually started playing
            if watcher_started and watcher.found:
                log("🏁 เจอหน้าจบรอบ — หยุดบันทึก")
                break
            frame = cap.frame()
            if frame is not None:
                writer.add_frame(frame, now)
            if now - last_log >= 10:
                j = sum(k["action"] == "jump" for k in writer.keys)
                log(f"   บันทึกแล้ว {len(writer.frames)} เฟรม, กระโดด {j}, สไลด์ {len(writer.keys) - j}")
                last_log = now
            time.sleep(0.002)
    finally:
        poller.halt()
        watcher.halt()
        cap.stop()
        dev.stop()
    if not writer.keys:
        writer.close(keep=False)
        log("⚠️ ไม่มีการกดกระโดด/สไลด์เลย — ไม่บันทึกรอบนี้")
        return None
    first = writer.keys[0]["t"]
    path = writer.close(trim_before=first - 5.0)    # drop menu frames before you started
    j = sum(k["action"] == "jump" for k in writer.keys)
    log(f"💾 บันทึกแล้ว {path} — {len(writer.frames)} เฟรม, กระโดด {j}, สไลด์ {len(writer.keys) - j}")
    return path


class SelfLearner:
    """Counts the bot's recorded runs and retrains every `retrain_every` of them."""
    def __init__(self, settings, log=print, runs_root=RUNS_DIR, retrain_fn=None):
        self.s = settings
        self.log = log
        self.runs_root = runs_root
        self.new_runs = 0
        self._retrain = retrain_fn

    def on_run_saved(self, path: str | None) -> None:
        if not path:
            return
        import os
        import shutil
        from .dataset import baseline_survival, good_enough
        runs = list_runs(self.runs_root)
        run = next((r for r in runs if os.path.normpath(r["path"]) == os.path.normpath(path)), None)
        ratio = self.s.learn.self_keep_ratio
        if run is not None and not good_enough(run, runs, ratio):
            shutil.rmtree(path, ignore_errors=True)
            self.log(f"🧠 รอบนี้รอด {run['survival_s']:.0f}s สั้นกว่าเกณฑ์ "
                     f"{ratio * baseline_survival(runs):.0f}s — ไม่เก็บไว้เรียนรู้ (กันเรียนท่าที่ผิด)")
            return
        self.new_runs += 1
        removed = prune_self_runs(self.runs_root, self.s.learn.keep_best_runs)
        if removed:
            self.log(f"🧹 ลบรอบของบอทที่รอดสั้น {len(removed)} รอบ (เก็บ {self.s.learn.keep_best_runs} รอบที่ดีที่สุด)")

    def due(self) -> bool:
        n = self.s.learn.retrain_every
        return n > 0 and self.new_runs >= n

    def retrain(self, should_stop=None) -> bool:
        """Returns True when a new model was deployed."""
        lr = self.s.learn
        runs = list_runs(self.runs_root)
        self.log(f"🧠 เรียนรู้เอง: เทรนใหม่จาก {len(runs)} รอบ "
                 f"(ของคุณ {sum(r['source'] == 'human' for r in runs)} รอบ)")
        self.new_runs = 0
        if self._retrain is not None:
            return bool(self._retrain())
        from .train import retrain_and_maybe_deploy
        try:
            rep = retrain_and_maybe_deploy(self.runs_root, epochs=lr.epochs,
                                           max_frames=lr.max_train_frames, device=lr.device,
                                           log=self.log, should_stop=should_stop,
                                           keep_ratio=lr.self_keep_ratio)
        except Exception as exc:
            self.log(f"⚠️ เทรนไม่สำเร็จ: {type(exc).__name__}: {exc}")
            return False
        return bool(rep["deployed"])
