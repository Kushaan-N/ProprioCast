"""Trivial baselines, evaluated exactly like the models (same windows, metrics, val-chosen threshold).

  last : every future bin = last input bin (counts)
  mean : every future bin = per-pixel mean of the 10 input bins

usage: python src/baselines.py --split configs/split.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import OUT_BINS, EventWindows  # noqa: E402
from train import CACHE, RUNS, ROOT, TAUS, best_tau, evaluate, get_norm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="configs/split.json")
a = ap.parse_args()
split = json.load(open(ROOT / a.split))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
norm = get_norm(split, CACHE / f"norm_{Path(a.split).stem}.json")
val_ds = EventWindows(CACHE, split["val"], norm, "none", stride=5, seed=1000, max_windows=4000)
test_ds = EventWindows(CACHE, split["test"], norm, "none", stride=5, seed=2000)

preds = {
    "last": lambda bt: bt["x"][:, -1:].to(dev).float().expand(-1, OUT_BINS, -1, -1, -1),
    "mean": lambda bt: bt["x"].to(dev).float().mean(1, keepdim=True).expand(-1, OUT_BINS, -1, -1, -1),
}
for name, f in preds.items():
    run = RUNS / f"baseline_{name}_{Path(a.split).stem}"
    run.mkdir(parents=True, exist_ok=True)
    ev_val = evaluate(f, val_ds, dev)
    ti = best_tau(ev_val)
    ev = evaluate(f, test_ds, dev)
    np.savez_compressed(run / "eval_val.npz", **ev_val, tau_idx=ti, taus=TAUS)
    np.savez_compressed(run / "eval_test.npz", **ev, tau_idx=ti, taus=TAUS, seq_names=np.array(split["test"]))
    iou = (ev["inter"][..., ti] / np.maximum(ev["union"][..., ti], 1)).mean()
    s = {"run": run.name, "tau": float(TAUS[ti]), "test_iou": float(iou), "test_mse": float(ev["mse"].mean()),
         "test_nll": float(ev["nll"].mean())}
    json.dump(s, open(run / "summary.json", "w"), indent=1)
    print(json.dumps(s))
