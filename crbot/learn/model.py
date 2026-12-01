"""The learned jump/slide policy (from cookierun-classic policies/learned.py, small_cnn).

A CNN sees the last K grayscale frames of the play band and predicts none / jump / slide.
Same interface as the rule-based agent: reset() and decide(frame) -> ActionDecision.
Everything that must match training (crop, size, K, frame spacing) comes from
model_meta.json so training and play cannot drift. torch is imported lazily.
"""
from __future__ import annotations
from collections import deque
import json
import os
import time

import cv2
import numpy as np

from ..gestures import ACTION_JUMP, ACTION_NOOP, ACTION_SLIDE
from ..policies.rule_based import ActionDecision
from . import META_PATH, MODEL_PATH

_ACTION = {"none": ACTION_NOOP, "jump": ACTION_JUMP, "slide": ACTION_SLIDE}


def build_net(meta):
    """Conv stack (out_ch, kernel, stride) on K frames, flattened WITH spatial layout
    (obstacle position is the signal), fc -> 3 classes. Shared by training and play."""
    import torch.nn as nn
    layers, in_ch = [], meta["K"]
    h, w = meta["H"], meta["W"]
    for out_ch, k, s in meta["conv"]:
        layers += [nn.Conv2d(in_ch, out_ch, k, s, k // 2), nn.ReLU()]
        in_ch = out_ch
        h, w = (h + s - 1) // s, (w + s - 1) // s
    layers += [nn.Flatten(), nn.Linear(in_ch * h * w, meta["fc"]), nn.ReLU(),
               nn.Dropout(0.3), nn.Linear(meta["fc"], len(meta["classes"]))]
    return nn.Sequential(*layers)


def load_weights(torch, path):
    """State dict only (weights_only=True: a model file can never run code on load)."""
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:                                   # very old torch without the flag
        return torch.load(str(path), map_location="cpu")


def model_available(model_path=MODEL_PATH, meta_path=META_PATH) -> bool:
    return os.path.isfile(str(model_path)) and os.path.isfile(str(meta_path))


class LearnedAgent:
    def __init__(self, model_path=MODEL_PATH, meta_path=META_PATH, conf: float = 0.6,
                 conf_slide: float = 0.5, jump_cooldown_s: float = 0.30, explore: float = 0.0,
                 device: str = "auto", log=print, threads: int = 2):
        import torch
        from .device import resolve
        self._torch = torch
        self.device, self.device_label = resolve(device, log)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, threads))      # leave CPU for capture + adb
        with open(str(meta_path), encoding="utf-8") as fh:
            self.meta = json.load(fh)
        m = self.meta
        self.K, self.H, self.W = m["K"], m["H"], m["W"]
        self.classes = m["classes"]
        self._crop = m.get("band_crop", [0.10, 0.20, 1.00, 0.90])
        self._frame_gap = 1.0 / float(m.get("fps", 30.0))
        self._net = build_net(m)
        self._net.load_state_dict(load_weights(torch, model_path))
        self._net.to(self.device).eval()
        self._conf, self._conf_slide = conf, conf_slide
        self._jump_cd_s = jump_cooldown_s
        self.explore = explore
        self._rng = np.random.default_rng()
        self.reset()

    def reset(self) -> None:
        self._buf: deque = deque(maxlen=self.K)
        self._last_stacked = 0.0
        self._cd_until = 0.0

    def _preprocess(self, frame):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self._crop
        band = frame[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
        g = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band
        return cv2.resize(g, (self.W, self.H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    def _stack(self, frame, now: float):
        img = self._preprocess(frame)
        if not self._buf or now - self._last_stacked >= self._frame_gap:
            self._buf.append(img)                   # new slot at the TRAINING frame spacing
            self._last_stacked = now
        else:
            self._buf[-1] = img                     # too soon: refresh the newest slot only
        while len(self._buf) < self.K:
            self._buf.appendleft(self._buf[0])
        return np.stack(self._buf, 0)[None]

    def probs(self, frame, now: float | None = None) -> np.ndarray:
        now = time.monotonic() if now is None else now
        x = self._torch.from_numpy(self._stack(frame, now)).to(self.device)
        with self._torch.no_grad():
            return self._torch.softmax(self._net(x), dim=1)[0].cpu().numpy()

    def decide(self, frame, now: float | None = None) -> ActionDecision:
        now = time.monotonic() if now is None else now
        p = self.probs(frame, now)
        i = int(p.argmax())
        explored = False
        # explore only on UNSURE frames, so a clear dodge is never randomised
        if self.explore > 0 and float(p.max()) < 0.85 and self._rng.random() < self.explore:
            i = int(self._rng.choice(len(p), p=p / p.sum()))
            explored = True
        cls = self.classes[i]
        action = _ACTION[cls]
        tag = "explore" if explored else "model"
        if explored and action == ACTION_SLIDE and p[i] < self._conf_slide:
            return ActionDecision(ACTION_NOOP, f"explore:slide-gated:{p[i]:.2f}")
        gate = self._conf_slide if action == ACTION_SLIDE else self._conf
        if action == ACTION_NOOP or (not explored and p[i] < gate):
            return ActionDecision(ACTION_NOOP, f"{tag}:{cls}:{p[i]:.2f}")
        if action == ACTION_JUMP:
            if now < self._cd_until:
                return ActionDecision(ACTION_NOOP, f"{tag}:jump-cooldown")
            self._cd_until = now + self._jump_cd_s
        return ActionDecision(action, f"{tag}:{cls}:{p[i]:.2f}")

    def act(self, frame) -> int:
        return self.decide(frame).action


def make_policy(settings, log=print, explore: float | None = None):
    """(agent, kind) — kind is 'learned' or 'rule'. learn.policy: auto / rule / learned."""
    from types import SimpleNamespace
    from ..policies.rule_based import StreamingRuleBasedAgent
    lr = settings.learn
    want = lr.policy
    if want == "auto" and model_available(MODEL_PATH, META_PATH):
        try:
            with open(str(META_PATH), encoding="utf-8") as fh:
                score = float((json.load(fh).get("val") or {}).get("score", 0.0))
        except (OSError, ValueError):
            score = 0.0
        if score < lr.min_model_score:
            log(f"🧠 โมเดลยังไม่เก่งพอ (score {score:.2f} < {lr.min_model_score:.2f}) — ใช้ AI แบบกฎ "
                f"| บันทึกการเล่นของคุณเพิ่มแล้วเทรนใหม่ (หรือตั้ง learn.policy: learned เพื่อบังคับใช้)")
            want = "rule"
    if want in ("auto", "learned") and model_available(MODEL_PATH, META_PATH):
        try:
            agent = LearnedAgent(MODEL_PATH, META_PATH, conf=lr.conf_jump, conf_slide=lr.conf_slide,
                                 jump_cooldown_s=lr.jump_cooldown_s,
                                 explore=lr.explore if explore is None else explore,
                                 device=lr.device, log=log)
            log(f"🧠 AI แบบเรียนรู้: ใช้โมเดล {MODEL_PATH} บน {agent.device_label}")
            return agent, "learned"
        except Exception as exc:
            log(f"⚠️ โหลดโมเดลไม่ได้ ({type(exc).__name__}: {exc}) — ใช้ AI แบบกฎแทน")
    elif want == "learned":
        log("⚠️ ยังไม่มีโมเดล — ใช้ AI แบบกฎไปก่อน (บันทึกการเล่น แล้วเทรน)")
    return StreamingRuleBasedAgent(SimpleNamespace(decision_hz=settings.ai.decision_hz)), "rule"
