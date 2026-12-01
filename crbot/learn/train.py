"""Behavioural cloning trainer (condensed from cookierun-classic scripts/train2.py, small_cnn).

Class-balanced cross-entropy, survival-weighted runs, light augmentation (brightness,
contrast, small shift), last 15% of each run held out. The best epoch by validation
jump/slide F1 is kept. retrain_and_maybe_deploy() only replaces the live model when the
candidate scores no worse on the SAME validation frames (old model backed up).
"""
from __future__ import annotations
import json
import os
import shutil
import time

import numpy as np

from . import MODEL_DIR, RUNS_DIR
from .dataset import CLASSES, DEFAULT_META, list_runs, load_dataset, stack, training_runs
from .model import build_net, load_weights

BATCH = 128
MAX_STEPS_PER_EPOCH = 150
ACCEPT_SLACK = 0.02


def _f1(pred, y) -> dict:
    out = {}
    for c, name in enumerate(CLASSES):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[name] = 2 * p * r / (p + r) if p + r else 0.0
    present = [n for c, n in enumerate(CLASSES) if c > 0 and (y == c).any()]
    out["score"] = float(np.mean([out[n] for n in present])) if present else 0.0
    return out


def _predict(net, torch, device, data, ids, K) -> np.ndarray:
    preds = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(ids), 256):
            xb = torch.from_numpy(stack(data["imgs"], data["start"], ids[i:i + 256], K)).to(device)
            preds.append(net(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds) if preds else np.zeros(0, np.int64)


def _augment(xb: np.ndarray, rng) -> np.ndarray:
    b = xb.shape[0]
    gain = rng.uniform(0.85, 1.15, (b, 1, 1, 1)).astype(np.float32)
    bias = rng.uniform(-0.08, 0.08, (b, 1, 1, 1)).astype(np.float32)
    xb = np.clip(xb * gain + bias, 0.0, 1.0)
    shift = int(rng.integers(-4, 5))
    if shift:
        xb = np.roll(xb, shift, axis=3)
    return xb


def train(runs_root=RUNS_DIR, out_dir=MODEL_DIR, epochs: int = 20, max_frames: int = 80000,
          device: str = "auto", log=print, should_stop=None, seed: int = 0,
          out_prefix: str = "candidate", keep_ratio: float = 0.8) -> dict:
    import torch
    import torch.nn as nn
    from .device import resolve

    all_runs = list_runs(runs_root)
    runs = training_runs(all_runs, keep_ratio)
    if len(runs) < len(all_runs):
        log(f"   ไม่ใช้ {len(all_runs) - len(runs)} รอบของบอทที่รอดสั้นกว่า {keep_ratio:.0%} ของรอบที่คุณเล่น")
    if not runs:
        raise ValueError("ยังไม่มีข้อมูลการเล่นใน data/runs — บันทึกก่อนด้วย python main.py --record")
    meta = dict(DEFAULT_META)
    data = load_dataset(runs, meta, max_frames)
    meta["fps"] = data["fps"]
    y = data["y"]
    counts = np.bincount(y[data["train"]], minlength=3)
    if counts[1] + counts[2] == 0:
        raise ValueError("ข้อมูลยังไม่มีการกดกระโดด/สไลด์เลย — เล่นแล้วกดปุ่มระหว่างบันทึกด้วย")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev, label = resolve(device, log)
    if dev.type == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    log(f"🏋️ เทรนบน {label}: {len(runs)} รอบ, {len(y)} เฟรม (train {len(data['train'])} / "
        f"val {len(data['val'])}), label none/jump/slide = {counts.tolist()}, fps {meta['fps']}")

    net = build_net(meta).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    cw = np.where(counts > 0, np.sqrt(counts.sum() / np.maximum(counts, 1)), 0.0)
    cw = torch.tensor(cw / cw[counts > 0].mean(), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=cw, reduction="none")
    train_ids = data["train"]
    K = meta["K"]
    steps = int(min(MAX_STEPS_PER_EPOCH, max(1, len(train_ids) // BATCH)))
    best = {"score": -1.0}
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        if should_stop and should_stop():
            log("⏹️ หยุดเทรนกลางคัน")
            break
        net.train()
        total = 0.0
        for _ in range(steps):
            ids = rng.choice(train_ids, size=min(BATCH, len(train_ids)), replace=False)
            xb = torch.from_numpy(_augment(stack(data["imgs"], data["start"], ids, K), rng)).to(dev)
            yb = torch.from_numpy(y[ids]).to(dev)
            wb = torch.from_numpy(data["w"][ids]).to(dev)
            loss = (loss_fn(net(xb), yb) * wb).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu())
        val_ids = data["val"] if len(data["val"]) else train_ids
        f1 = _f1(_predict(net, torch, dev, data, val_ids, K), y[val_ids])
        log(f"   epoch {ep}/{epochs} loss {total / steps:.3f}  val jump F1 {f1['jump']:.2f}  "
            f"slide F1 {f1['slide']:.2f}  score {f1['score']:.3f}  ({time.time() - t0:.0f}s)")
        if f1["score"] > best["score"]:
            best = {**f1, "epoch": ep}
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state is None:
        raise RuntimeError("เทรนไม่สำเร็จ")
    os.makedirs(str(out_dir), exist_ok=True)
    meta.update({"trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": label,
                 "runs": len(runs), "frames": int(len(y)), "val": best})
    model_p = os.path.join(str(out_dir), f"{out_prefix}.pt")
    meta_p = os.path.join(str(out_dir), f"{out_prefix}_meta.json")
    torch.save(best_state, model_p)
    with open(meta_p, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    log(f"✅ เทรนเสร็จ: epoch ที่ดีที่สุด {best['epoch']} score {best['score']:.3f} "
        f"({time.time() - t0:.0f}s) → {model_p}")
    return {"model": model_p, "meta": meta_p, "best": best, "data": data, "meta_obj": meta,
            "device": label}


def score_model(model_path, meta_path, data, device: str = "auto", log=print) -> float:
    """Validation score of an existing model on `data` (from load_dataset)."""
    import torch
    from .device import resolve
    with open(str(meta_path), encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta.get("H") != DEFAULT_META["H"] or meta.get("W") != DEFAULT_META["W"] \
            or meta.get("K") != DEFAULT_META["K"]:
        return -1.0                                   # incompatible -> always replace
    dev, _ = resolve(device, log=lambda *_: None)
    net = build_net(meta)
    net.load_state_dict(load_weights(torch, model_path))
    net.to(dev)
    ids = data["val"] if len(data["val"]) else data["train"]
    return _f1(_predict(net, torch, dev, data, ids, meta["K"]), data["y"][ids])["score"]


def retrain_and_maybe_deploy(runs_root=RUNS_DIR, model_dir=MODEL_DIR, epochs: int = 20,
                             max_frames: int = 80000, device: str = "auto", log=print,
                             should_stop=None, keep_ratio: float = 0.8) -> dict:
    rep = train(runs_root, model_dir, epochs, max_frames, device, log, should_stop,
                keep_ratio=keep_ratio)
    model_p = os.path.join(str(model_dir), "model.pt")
    meta_p = os.path.join(str(model_dir), "model_meta.json")
    new = rep["best"]["score"]
    old = None
    if os.path.isfile(model_p) and os.path.isfile(meta_p):
        try:
            old = score_model(model_p, meta_p, rep["data"], device, log)
        except Exception as exc:
            log(f"⚠️ ให้คะแนนโมเดลเดิมไม่ได้ ({exc}) — ใช้โมเดลใหม่")
            old = -1.0
    deployed = old is None or new >= old - ACCEPT_SLACK
    if deployed:
        if old is not None:
            shutil.copyfile(model_p, os.path.join(str(model_dir), "model_prev.pt"))
            shutil.copyfile(meta_p, os.path.join(str(model_dir), "model_prev_meta.json"))
        shutil.copyfile(rep["model"], model_p)
        shutil.copyfile(rep["meta"], meta_p)
        log(f"🚀 ใช้โมเดลใหม่ (score {new:.3f}" + (f" vs เดิม {old:.3f})" if old is not None else ")"))
    else:
        log(f"↩️ โมเดลใหม่ score {new:.3f} แย่กว่าเดิม {old:.3f} — เก็บโมเดลเดิมไว้")
    report = {"deployed": deployed, "new_score": new, "old_score": old,
              "best": rep["best"], "device": rep["device"],
              "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(str(model_dir), "train_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report
