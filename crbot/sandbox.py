"""Offline sandbox that executes the jump/slide policy on synthetic frames — no emulator.
(from cookierun-classic/sandbox.py)

  python main.py --sandbox                     # default event list
  python main.py --sandbox low coin overhead   # custom events
"""
from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .gestures import ACTION_JUMP, ACTION_NOOP, ACTION_SLIDE
from .policies.rule_based import RuleBasedAgent

DEFAULT_EVENTS = (
    "coin", "low", "coin", "overhead", "coin",
    "low", "coin", "overhead", "coin", "coin",
)


@dataclass(frozen=True)
class SandboxStats:
    ticks: int
    coins: int
    damage: int
    actions: tuple[int, ...]


def frame_for(event: str) -> np.ndarray:
    """1280x720 stand-in: 'low' = face-gated orange ground blob (pumpkin -> jump),
    'overhead' = top-anchored orange column (trunk wall -> slide), 'coin' = clear track."""
    frame = np.full((720, 1280, 3), 40, np.uint8)
    if event == "low":
        frame[470:580, 500:640] = (20, 120, 255)
        frame[510:530, 545:595] = (10, 10, 10)
    elif event == "overhead":
        frame[0:400, 480:600] = (20, 120, 255)
        frame[150:260, 495:585] = (10, 10, 10)
    return frame


def damage_for(event: str, action: int) -> int:
    if event == "low" and action != ACTION_JUMP:
        return 1
    if event == "overhead" and action != ACTION_SLIDE:
        return 1
    return 0


def run(events=DEFAULT_EVENTS) -> SandboxStats:
    agent = RuleBasedAgent(SimpleNamespace(decision_hz=10))
    agent.reset()
    coins = damage = 0
    actions = []
    for event in events:
        action = agent.act(frame_for(event))
        actions.append(action)
        damage += damage_for(event, action)
        coins += event == "coin"
    return SandboxStats(len(tuple(events)), coins, damage, tuple(actions))


def action_name(action: int) -> str:
    return {ACTION_NOOP: "noop", ACTION_JUMP: "jump", ACTION_SLIDE: "slide"}.get(
        action, f"unknown:{action}")


def main(events=None, out=print) -> SandboxStats:
    stats = run(tuple(events) if events else DEFAULT_EVENTS)
    out(f"ticks={stats.ticks} coins={stats.coins} damage={stats.damage}")
    out("actions=" + ",".join(action_name(a) for a in stats.actions))
    return stats
