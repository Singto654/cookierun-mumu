"""Run folders, labelling and loading (from cookierun-classic scripts/recorder.py + train2.py).

data/runs/<name>/
  frames/000000.jpg  grayscale MODEL BAND (crop BAND_CROP of the game frame), 448x192
  frames.json        {"frames":[{"idx","t"}], "duration_s", "survival_s", "fps", "source", "band_crop"}
  keys.json          [{"t", "action": "jump"|"slide", "dur"}]
source = "human" (you played), "self" (learned model played), "rule" (rule-based AI played).
"""
from __future__ import annotations
import json
import os
import queue
import shutil
import threading
import time

import cv2
import numpy as np

CLASSES = ["none", "jump", "slide"]
BAND_CROP = (0.10, 0.20, 1.00, 0.90)      # cookierun-classic model crop (fractions of W, H)
STORE_SIZE = (448, 192)                   # (W, H) saved per frame = 2x the model input
DEFAULT_META = {
    "classes": CLASSES, "arch": "small_cnn",
    "K": 4, "H": 96, "W": 224,             # 4 stacked frames of 224x96 grayscale
    "band_crop": list(BAND_CROP),
    "fps": 30.0,
    "conv": [[24, 5, 2], [48, 3, 2], [64, 3, 2], [64, 3, 2]],
    "fc": 256,
    "win_pre": 0.25, "win_post": 0.03,     # label frames from 0.25 s before a press
    "slide_span_cap": 3.0,                 # a held slide labels its whole hold (<= 3 s)
}
SELF_SOURCES = ("self", "rule")


def band_gray(frame, crop=BAND_CROP):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = crop
    band = frame[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    return cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band


def to_store(frame):
    return cv2.resize(band_gray(frame), STORE_SIZE, interpolation=cv2.INTER_AREA)


def label_run(ts, keys, meta=DEFAULT_META) -> np.ndarray:
    """Per-frame class: frames in [t - win_pre, t + span + win_post] get the key's action;
    a slide's span is its hold length (capped), so the model learns to keep sliding."""
    ts = np.asarray(ts, dtype=float)
    y = np.zeros(len(ts), np.int64)
    for k in keys:
        cls = CLASSES.index(k["action"])
        dur = float(k.get("dur") or 0.0)
        span = min(dur, meta["slide_span_cap"]) if (k["action"] == "slide" and dur > 0) else 0.0
        lo = np.searchsorted(ts, k["t"] - meta["win_pre"])
        hi = np.searchsorted(ts, k["t"] + span + meta["win_post"])
        y[lo:hi] = cls
    return y


class RunWriter:
    """Writes one run folder. Frames are throttled to `fps` on a fixed cadence grid."""
    def __init__(self, root, name: str, source: str, fps: float = 30.0, clock=time.monotonic):
        self.path = os.path.join(str(root), name)
        self.frames_dir = os.path.join(self.path, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)
        self.source = source
        self._gap = 1.0 / fps
        self._next = None
        self._clock = clock
        self.t0 = clock()
        self.frames: list[dict] = []
        self.keys: list[dict] = []
        self._open: dict[str, int] = {}
        self._idx = 0
        self._q: queue.Queue = queue.Queue(maxsize=600)
        self._writer = threading.Thread(target=self._write_loop, daemon=True)
        self._writer.start()
        self.closed = False

    def _write_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            idx, img = item
            cv2.imwrite(os.path.join(self.frames_dir, f"{idx:06d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])

    def add_frame(self, frame, t: float | None = None) -> bool:
        if self.closed or frame is None:
            return False
        t = self._clock() if t is None else t
        if self._next is not None and t < self._next:
            return False
        self._next = (t if self._next is None else self._next) + self._gap
        if self._next < t:
            self._next = t + self._gap                 # fell behind: resync, no burst
        try:
            self._q.put_nowait((self._idx, to_store(frame)))
        except queue.Full:
            return False                               # dropped frames are never listed
        self.frames.append({"idx": self._idx, "t": t})
        self._idx += 1
        return True

    def key_down(self, action: str, t: float | None = None) -> None:
        if action in self._open:
            return
        self._open[action] = len(self.keys)
        self.keys.append({"t": self._clock() if t is None else t, "action": action, "dur": 0.0})

    def key_up(self, action: str, t: float | None = None) -> None:
        i = self._open.pop(action, None)
        if i is not None:
            t = self._clock() if t is None else t
            self.keys[i]["dur"] = round(max(0.0, t - self.keys[i]["t"]), 4)

    def add_key(self, action: str, t: float, dur: float) -> None:
        self.keys.append({"t": t, "action": action, "dur": round(dur, 4)})

    def close(self, keep: bool = True, survival_s: float | None = None,
              trim_before: float | None = None) -> str | None:
        if self.closed:
            return None
        self.closed = True
        now = self._clock()
        for action in list(self._open):
            self.key_up(action, now)
        self._q.put(None)
        self._writer.join(timeout=30)
        if not keep or not self.frames:
            shutil.rmtree(self.path, ignore_errors=True)
            return None
        if trim_before is not None:
            drop = [f for f in self.frames if f["t"] < trim_before]
            for f in drop:
                try:
                    os.remove(os.path.join(self.frames_dir, f"{f['idx']:06d}.jpg"))
                except OSError:
                    pass
            self.frames = [f for f in self.frames if f["t"] >= trim_before]
            if not self.frames:
                shutil.rmtree(self.path, ignore_errors=True)
                return None
        ts = [f["t"] for f in self.frames]
        duration = ts[-1] - ts[0] if len(ts) > 1 else 0.0
        fps = (len(ts) - 1) / duration if duration > 0 else 1.0 / self._gap
        with open(os.path.join(self.path, "frames.json"), "w", encoding="utf-8") as fh:
            json.dump({"frames": self.frames, "duration_s": round(duration, 3),
                       "survival_s": round(survival_s if survival_s is not None else duration, 3),
                       "fps": round(fps, 2), "source": self.source,
                       "band_crop": list(BAND_CROP)}, fh)
        with open(os.path.join(self.path, "keys.json"), "w", encoding="utf-8") as fh:
            json.dump(self.keys, fh)
        return self.path


def list_runs(root) -> list[dict]:
    out = []
    if not os.path.isdir(str(root)):
        return out
    for name in sorted(os.listdir(str(root))):
        p = os.path.join(str(root), name)
        fm = os.path.join(p, "frames.json")
        if not os.path.isfile(fm) or not os.path.isfile(os.path.join(p, "keys.json")):
            continue
        try:
            with open(fm, encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            continue
        out.append({"path": p, "name": name, "source": meta.get("source", "human"),
                    "survival_s": float(meta.get("survival_s") or meta.get("duration_s") or 0.0),
                    "frames": len(meta.get("frames", [])), "fps": float(meta.get("fps") or 30.0)})
    return out


def prune_self_runs(root, keep_best: int) -> list[str]:
    """Keep the `keep_best` longest-surviving bot runs; human demos are never deleted."""
    bot_runs = sorted((r for r in list_runs(root) if r["source"] in SELF_SOURCES),
                      key=lambda r: r["survival_s"], reverse=True)
    removed = []
    for r in bot_runs[keep_best:]:
        shutil.rmtree(r["path"], ignore_errors=True)
        removed.append(r["name"])
    return removed


def baseline_survival(runs) -> float:
    """What a 'good' run lasts: median of YOUR demos, else median of rule-based runs."""
    human = [r["survival_s"] for r in runs if r["source"] == "human"]
    if human:
        return float(np.median(human))
    rule = [r["survival_s"] for r in runs if r["source"] == "rule"]
    return float(np.median(rule)) if rule else 0.0


def good_enough(run: dict, runs, keep_ratio: float) -> bool:
    if run["source"] == "human" or keep_ratio <= 0:
        return True
    base = baseline_survival(runs)
    return base <= 0 or run["survival_s"] >= keep_ratio * base


def training_runs(runs, keep_ratio: float = 0.8) -> list[dict]:
    """Drop bot runs that died much sooner than your demos: imitating them teaches the
    model to repeat its own mistakes (the user's video: 20 s self runs vs a 60 s demo)."""
    return [r for r in runs if good_enough(r, runs, keep_ratio)]


def run_weight(run: dict, median_survival: float) -> float:
    """Survival weighting (cookierun-classic AWR): longer bot runs teach more, clipped
    0.6-1.4; human demos weigh 1.0."""
    if run["source"] not in SELF_SOURCES or median_survival <= 0:
        return 1.0
    return float(np.clip(run["survival_s"] / median_survival, 0.6, 1.4))


def load_dataset(runs, meta=DEFAULT_META, max_frames: int = 80000, val_frac: float = 0.15):
    """Returns dict: imgs (N,H,W) uint8, y, start (run start per frame), w (sample weight),
    train / val index arrays (last 15% of every run is validation)."""
    H, W = meta["H"], meta["W"]
    bot = [r["survival_s"] for r in runs if r["source"] in SELF_SOURCES]
    med = float(np.median(bot)) if bot else 0.0
    order = sorted(runs, key=lambda r: (r["source"] in SELF_SOURCES, -r["survival_s"]))
    imgs, ys, starts, ws, tr, va, dts = [], [], [], [], [], [], []
    offset = 0
    for r in order:
        if offset >= max_frames:
            break
        with open(os.path.join(r["path"], "frames.json"), encoding="utf-8") as fh:
            fm = json.load(fh)
        with open(os.path.join(r["path"], "keys.json"), encoding="utf-8") as fh:
            keys = json.load(fh)
        frames = sorted(fm["frames"], key=lambda f: f["idx"])[:max_frames - offset]
        if len(frames) < meta["K"] + 2:
            continue
        ts = np.array([f["t"] for f in frames])
        dts.append(np.diff(ts))
        y = label_run(ts, keys, meta)
        arr = np.zeros((len(frames), H, W), np.uint8)
        fdir = os.path.join(r["path"], "frames")
        for i, f in enumerate(frames):
            im = cv2.imread(os.path.join(fdir, f"{f['idx']:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                arr[i] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        n = len(frames)
        cut = offset + int(n * (1 - val_frac))
        imgs.append(arr)
        ys.append(y)
        starts.append(np.full(n, offset))
        ws.append(np.full(n, run_weight(r, med), np.float32))
        tr.extend(range(offset, cut))
        va.extend(range(cut, offset + n))
        offset += n
    if not imgs:
        raise ValueError("ยังไม่มีข้อมูลการเล่นให้เทรน — บันทึกการเล่นก่อน (python main.py --record)")
    fps = round(1.0 / float(np.median(np.concatenate(dts))), 1) if dts else meta["fps"]
    return {"imgs": np.concatenate(imgs), "y": np.concatenate(ys), "start": np.concatenate(starts),
            "w": np.concatenate(ws), "train": np.array(tr), "val": np.array(va), "fps": fps}


def stack(imgs, start, ids, K: int) -> np.ndarray:
    """(B, K, H, W) float32 stacks of K consecutive frames ending at each id (clamped to the
    run start), scaled 0..1 — the same K-stack the live agent builds."""
    ids = np.asarray(ids)
    offs = np.arange(-(K - 1), 1)
    idx = np.maximum(ids[:, None] + offs[None, :], start[ids][:, None])
    return imgs[idx].astype(np.float32) / 255.0
