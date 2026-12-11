"""How much new information do run D's future joint angles carry beyond run C's past proprio?

Ridge regression (fit on train sequences, scored on test) from the C conditioning vector (past 100 ms of
IMU, joint angles, joint velocities; z-scored) to the joint angles at the end of each of the 5 target bins.
Reports the fraction of variance of the future angles NOT explained by the past (1 - R^2), overall and for
windows whose target bin is 0-30 ms after a footstrike. Also: the same for the change q(t+h) - q(t_last).
Writes results/phase5/future_predictability.csv.

usage: python scripts/future_predictability.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import IN_BINS, OUT_BINS, EventWindows, load_norm  # noqa: E402
from train import CACHE  # noqa: E402


def collect(names, norm, stride):
    ds = EventWindows(CACHE, names, norm, "future", stride=stride, seed=0)
    X, Y, D, last = [], [], [], []
    for i in range(len(ds)):
        v = ds.cond_vec(i)
        X.append(v[:IN_BINS * 48])
        Y.append(v[IN_BINS * 48:].reshape(OUT_BINS, 12))
        si, st = ds.idx[i]
        D.append(ds.seqs[si].strike_dt[st + IN_BINS:st + IN_BINS + OUT_BINS])
        last.append(v[IN_BINS * 24 + (IN_BINS - 1) * 24:IN_BINS * 24 + (IN_BINS - 1) * 24 + 12])  # last past q
    return np.array(X), np.array(Y), np.array(D), np.array(last)


def main():
    split = json.load(open(ROOT / "configs/split.json"))
    norm = load_norm(CACHE / "norm_split.json")
    Xtr, Ytr, _, Ltr = collect(split["train"], norm, 5)
    Xte, Yte, Dte, Lte = collect(split["test"], norm, 5)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    B = np.c_[(Xte - mu) / sd, np.ones(len(Xte))]
    rows = []
    for h in range(OUT_BINS):
        for target in ("angle", "change"):
            ytr = Ytr[:, h] - (Ltr if target == "change" else 0)
            yte = Yte[:, h] - (Lte if target == "change" else 0)
            W = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ ytr)
            res = yte - B @ W
            near = (Dte[:, h] >= 0) & (Dte[:, h] < 0.03)
            for region, m in (("all", np.ones(len(yte), bool)), ("near", near), ("else", ~near)):
                unexpl = (res[m] ** 2).sum(0) / ((yte[m] - yte[m].mean(0)) ** 2).sum(0)
                rows.append({"horizon_ms": 10 * (h + 1), "target": target, "region": region,
                             "unexplained_frac_median_joint": float(np.median(unexpl)),
                             "unexplained_frac_mean": float(unexpl.mean()),
                             "rmse_rad": float(np.sqrt((res[m] ** 2).mean()) * np.median(norm["q"][1])),
                             "n": int(m.sum())})
    out = ROOT / "results/phase5"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "future_predictability.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
