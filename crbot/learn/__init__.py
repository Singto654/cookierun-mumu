"""Self-learning jump/slide AI (ported from cookierun-classic's imitation-learning pipeline).

  record.py  — record YOUR play (keys you press in MuMu) as training data
  train.py   — behavioural cloning: small CNN on stacked frames -> none / jump / slide
  model.py   — LearnedAgent (the trained policy) + policy selection
  dataset.py — run folder format, labelling, loading, pruning
Self-learning: while the bot plays it records its own runs; every N runs it retrains on the
longest-surviving ones and keeps the new model only if it validates no worse.
"""
from pathlib import Path

from ..settings import ROOT

DATA_DIR = Path(ROOT) / "data"
RUNS_DIR = DATA_DIR / "runs"
MODEL_DIR = DATA_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.pt"
META_PATH = MODEL_DIR / "model_meta.json"
