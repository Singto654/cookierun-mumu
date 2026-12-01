"""Self-learning AI: recording, labelling, training, deploy gate, device choice, self-play."""
import json
import os

import numpy as np
import pytest

from crbot.learn import dataset as ds
from crbot.learn.keys import KeyPoller, VK_CODES
from crbot.settings import SettingsError, build_settings

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------- labelling
def test_label_run_marks_window_and_slide_span():
    ts = np.arange(0, 5, 0.1)
    y = ds.label_run(ts, [{"t": 1.0, "action": "jump", "dur": 0.1},
                          {"t": 3.0, "action": "slide", "dur": 1.0}])
    at = lambda t: y[round(t / 0.1)]  # noqa: E731
    assert at(0.8) == 1 and at(1.0) == 1          # 0.25 s lead before the press
    assert at(0.5) == 0
    assert all(at(t) == 2 for t in (2.8, 3.0, 3.5, 3.9))   # the whole slide hold
    assert at(4.5) == 0


# ---------------------------------------------------------------- run folders
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _frame(v=60):
    f = np.full((720, 1280, 3), v, np.uint8)
    return f


def _write_run(root, name, source, n=120, fps=30.0, jump_every=20, survival=None, block=True):
    clk = Clock()
    w = ds.RunWriter(root, name, source, fps, clock=clk)
    for i in range(n):
        clk.t = 100.0 + i / fps
        f = _frame()
        if block and i % jump_every in range(jump_every - 6, jump_every):
            f[400:600, 800:900] = 255                 # "obstacle" right before each jump
        w.add_frame(f, clk.t)
        if i % jump_every == jump_every - 1:
            w.add_key("jump", clk.t, 0.1)
    return w.close(survival_s=survival)


def test_run_writer_throttles_and_writes(tmp_path):
    clk = Clock()
    w = ds.RunWriter(tmp_path, "r1", "human", 10.0, clock=clk)
    for i in range(100):                           # 100 frames at 100 fps -> ~10 kept
        clk.t = 100 + i * 0.01
        w.add_frame(_frame(), clk.t)
    w.key_down("slide", 100.2)
    w.key_up("slide", 100.7)
    path = w.close()
    with open(os.path.join(path, "frames.json")) as fh:
        meta = json.load(fh)
    assert 9 <= len(meta["frames"]) <= 11
    assert meta["source"] == "human"
    assert len(os.listdir(os.path.join(path, "frames"))) == len(meta["frames"])
    with open(os.path.join(path, "keys.json")) as fh:
        assert json.load(fh) == [{"t": 100.2, "action": "slide", "dur": 0.5}]


def test_trim_and_discard(tmp_path):
    clk = Clock()
    w = ds.RunWriter(tmp_path, "r2", "human", 30.0, clock=clk)
    for i in range(60):
        clk.t = 100 + i / 30
        w.add_frame(_frame(), clk.t)
    path = w.close(trim_before=101.0)
    with open(os.path.join(path, "frames.json")) as fh:
        assert min(f["t"] for f in json.load(fh)["frames"]) >= 101.0
    w2 = ds.RunWriter(tmp_path, "r3", "self", 30.0)
    w2.add_frame(_frame())
    assert w2.close(keep=False) is None and not os.path.exists(w2.path)


def test_prune_keeps_best_bot_runs_and_all_human(tmp_path):
    _write_run(tmp_path, "human_a", "human", n=30, survival=5)
    for i, s in enumerate([10, 50, 30, 20]):
        _write_run(tmp_path, f"self_{i}", "self", n=30, survival=s)
    removed = ds.prune_self_runs(tmp_path, keep_best=2)
    names = {r["name"] for r in ds.list_runs(tmp_path)}
    assert names == {"human_a", "self_1", "self_2"}
    assert set(removed) == {"self_0", "self_3"}


def test_dataset_and_stack_shapes(tmp_path):
    _write_run(tmp_path, "human_a", "human", n=90)
    data = ds.load_dataset(ds.list_runs(tmp_path))
    assert data["imgs"].shape[1:] == (96, 224)
    assert (data["y"] == 1).any()
    x = ds.stack(data["imgs"], data["start"], data["train"][:5], 4)
    assert x.shape == (5, 4, 96, 224) and x.dtype == np.float32 and x.max() <= 1.0


def test_survival_weight():
    assert ds.run_weight({"source": "human", "survival_s": 1}, 10) == 1.0
    assert ds.run_weight({"source": "self", "survival_s": 100}, 10) == 1.4
    assert ds.run_weight({"source": "self", "survival_s": 1}, 10) == 0.6


# ---------------------------------------------------------------- keys
def test_key_poller_edges_and_stop():
    state = {VK_CODES["space"]: False, VK_CODES["shift"]: False, VK_CODES["f10"]: False}
    ev, stops, t = [], [], [0.0]
    p = KeyPoller("space", "shift", "f10", lambda a, tt: ev.append(("down", a, tt)),
                  lambda a, tt: ev.append(("up", a, tt)), lambda: stops.append(1),
                  state_fn=lambda vk: state[vk], clock=lambda: t[0])
    state[VK_CODES["space"]] = True
    t[0] = 1.0
    p.step()
    p.step()                                        # held: no repeat
    state[VK_CODES["space"]] = False
    t[0] = 1.2
    p.step()
    state[VK_CODES["f10"]] = True
    p.step()
    assert ev == [("down", "jump", 1.0), ("up", "jump", 1.2)]
    assert stops


# ---------------------------------------------------------------- training + deploy gate
def test_train_end_to_end_and_deploy(tmp_path):
    from crbot.learn.model import LearnedAgent
    from crbot.learn.train import retrain_and_maybe_deploy
    runs, model_dir = tmp_path / "runs", tmp_path / "model"
    _write_run(runs, "human_a", "human", n=240)
    _write_run(runs, "human_b", "human", n=240)
    rep = retrain_and_maybe_deploy(runs, model_dir, epochs=2, device="cpu", log=lambda *_: None)
    assert rep["deployed"] and rep["old_score"] is None
    assert (model_dir / "model.pt").exists() and (model_dir / "model_meta.json").exists()
    agent = LearnedAgent(model_dir / "model.pt", model_dir / "model_meta.json", device="cpu",
                         log=lambda *_: None)
    d = agent.decide(_frame())
    assert d.action in (0, 1, 2) and d.reason.startswith("model:")
    rep2 = retrain_and_maybe_deploy(runs, model_dir, epochs=1, device="cpu", log=lambda *_: None)
    assert rep2["old_score"] is not None
    if rep2["deployed"]:
        assert (model_dir / "model_prev.pt").exists()


def test_worse_candidate_is_not_deployed(tmp_path, monkeypatch):
    from crbot.learn import train as tr
    runs, model_dir = tmp_path / "runs", tmp_path / "model"
    _write_run(runs, "human_a", "human", n=180)
    tr.retrain_and_maybe_deploy(runs, model_dir, epochs=1, device="cpu", log=lambda *_: None)
    before = (model_dir / "model.pt").read_bytes()
    monkeypatch.setattr(tr, "score_model", lambda *a, **k: 99.0)    # old model "much better"
    rep = tr.retrain_and_maybe_deploy(runs, model_dir, epochs=1, device="cpu", log=lambda *_: None)
    assert rep["deployed"] is False
    assert (model_dir / "model.pt").read_bytes() == before


def test_training_without_presses_refuses(tmp_path):
    from crbot.learn.train import train
    _write_run(tmp_path, "human_a", "human", n=60, jump_every=1000)
    with pytest.raises(ValueError):
        train(tmp_path, tmp_path / "m", epochs=1, device="cpu", log=lambda *_: None)


# ---------------------------------------------------------------- device + policy choice
def test_device_choices():
    from crbot.learn.device import resolve
    logs = []
    dev, label = resolve("cpu", logs.append)
    assert dev.type == "cpu" and label == "CPU" and logs == []
    dev, label = resolve("auto", logs.append)
    assert label  # whatever this machine has
    if not torch.cuda.is_available():
        resolve("nvidia", logs.append)
        assert any("nvidia" in m for m in logs)      # warned + fell back


def test_settings_validate_learn():
    s = build_settings({"learn": {"device": "AMD", "policy": "learned", "jump_key": "w"}})
    assert s.learn.device == "amd" and s.learn.policy == "learned" and s.learn.jump_key == "w"
    with pytest.raises(SettingsError):
        build_settings({"learn": {"device": "intel"}})
    with pytest.raises(SettingsError):
        build_settings({"learn": {"jump_key": "banana"}})


def test_make_policy_auto_falls_back_to_rule_without_model(tmp_path, monkeypatch):
    from crbot.learn import model as m
    monkeypatch.setattr(m, "MODEL_PATH", tmp_path / "none.pt")
    monkeypatch.setattr(m, "META_PATH", tmp_path / "none.json")
    agent, kind = m.make_policy(build_settings({}), log=lambda *_: None)
    assert kind == "rule"


def test_make_policy_uses_trained_model(tmp_path, monkeypatch):
    from crbot.learn import model as m
    from crbot.learn.train import retrain_and_maybe_deploy
    _write_run(tmp_path / "runs", "human_a", "human", n=150)
    retrain_and_maybe_deploy(tmp_path / "runs", tmp_path / "model", epochs=1, device="cpu",
                             log=lambda *_: None)
    monkeypatch.setattr(m, "MODEL_PATH", tmp_path / "model" / "model.pt")
    monkeypatch.setattr(m, "META_PATH", tmp_path / "model" / "model_meta.json")
    agent, kind = m.make_policy(build_settings({"learn": {"device": "cpu", "min_model_score": 0}}),
                                log=lambda *_: None)
    assert kind == "learned" and agent.explore == 0.05
    logs = []
    _a, weak = m.make_policy(build_settings({"learn": {"device": "cpu", "min_model_score": 0.99}}),
                             log=logs.append)
    assert weak == "rule" and any("ยังไม่เก่งพอ" in s for s in logs)      # auto skips weak models
    _a, forced = m.make_policy(build_settings({"learn": {"device": "cpu", "policy": "learned",
                                                         "min_model_score": 0.99}}), log=lambda *_: None)
    assert forced == "learned"                                              # explicit choice wins
    rule_agent, kind2 = m.make_policy(build_settings({"learn": {"policy": "rule"}}), log=lambda *_: None)
    assert kind2 == "rule"


# ---------------------------------------------------------------- self-play recording
def test_play_run_records_own_jumps_and_slides(tmp_path, fake_device, human, clock, monkeypatch):
    from crbot import gameplay
    from crbot.gestures import ACTION_JUMP, ACTION_NOOP, ACTION_SLIDE
    from crbot.policies.rule_based import ActionDecision
    from crbot.settings import AiSettings

    script = [ACTION_JUMP] + [ACTION_NOOP] * 20 + [ACTION_SLIDE] * 10 + [ACTION_NOOP] * 400

    class Agent:
        i = 0

        def reset(self):
            pass

        def decide(self, frame):
            a = script[min(Agent.i, len(script) - 1)]
            Agent.i += 1
            return ActionDecision(a, "scripted")

    rng = np.random.default_rng(0)

    class Cap:
        def frame(self):
            return rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)   # always moving

    class NoStage:
        def detect_stage(self, *a, **k):
            return None

    monkeypatch.setattr(gameplay, "time", type("T", (), {
        "monotonic": staticmethod(clock.now), "sleep": staticmethod(clock.sleep)}))
    rec = ds.RunWriter(tmp_path, "self_x", "self", 30.0, clock=clock.now)
    gameplay.play_run(fake_device, Cap(), human, NoStage(), AiSettings(slide_min_hold_s=0.0),
                      ["GAME_COMPLETE"], log=lambda *_: None, max_s=5.0, agent=Agent(), rec=rec)
    actions = [k["action"] for k in rec.keys]
    assert actions == ["jump", "slide"]
    assert rec.keys[1]["dur"] > 0
    assert len(rec.frames) > 100
    path = rec.close(survival_s=5.0)
    assert ds.list_runs(tmp_path)[0]["source"] == "self"
    assert path


def test_self_learner_retrains_every_n(tmp_path):
    from crbot.learn.record import SelfLearner
    calls = []
    s = build_settings({"learn": {"retrain_every": 2, "keep_best_runs": 5}})
    sl = SelfLearner(s, log=lambda *_: None, runs_root=tmp_path, retrain_fn=lambda: calls.append(1) or True)
    p1 = _write_run(tmp_path, "self_1", "self", n=30, survival=10)
    sl.on_run_saved(p1)
    assert not sl.due()
    sl.on_run_saved(_write_run(tmp_path, "self_2", "self", n=30, survival=20))
    assert sl.due()
    assert sl.retrain() is True and calls == [1] and sl.new_runs == 0
