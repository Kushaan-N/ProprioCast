"""Does run D's future-joint input help when the future body motion is NOT predictable from the past?

For every test window and target bin h, 'surprise' = norm of the residual of a ridge regression that
predicts the joint angles of target bin h from run C's conditioning (past IMU, angles, velocities),
fit on training windows (same model as scripts/future_predictability.py). Units: z-scored angles.
We then compare D vs C (seed-averaged, same test bins) across surprise deciles, with window-block
bootstrap CIs, and report the same for comb-sequence gait switches.

usage: python scripts/surprise_analysis.py [--pair D C] [--suffix ""]   (suffix 2 -> D2 vs C2, L -> DL vs CL)
Writes results/phase5/surprise_<D><suffix>_vs_<C><suffix>.csv and a figure.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import RUNS, load  # noqa: E402
from data import IN_BINS, OUT_BINS, EventWindows, load_norm  # noqa: E402
from train import CACHE  # noqa: E402


def features(names, norm, stride):
    ds = EventWindows(CACHE, names, norm, "future", stride=stride, seed=0)
    X = np.array([ds.cond_vec(i) for i in range(len(ds))])
    gait = np.array([ds.seqs[si].gait[st + IN_BINS:st + IN_BINS + OUT_BINS] for si, st in ds.idx])
    return X[:, :IN_BINS * 48], X[:, IN_BINS * 48:].reshape(-1, OUT_BINS, 12), ds.idx, gait


def surprise_table(split, norm):
    Xtr, Ytr, _, _ = features(split["train"], norm, 5)
    Xte, Yte, idx, gait = features(split["test"], norm, 5)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    B = np.c_[(Xte - mu) / sd, np.ones(len(Xte))]
    rows = []
    for h in range(OUT_BINS):
        W = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ Ytr[:, h])
        s = np.linalg.norm(Yte[:, h] - B @ W, axis=1)
        # gait switch: the window's 15 bins are not all one gait label
        rows.append(pd.DataFrame({"seq": idx[:, 0], "start": idx[:, 1], "h": h + 1, "surprise": s}))
    df = pd.concat(rows)
    win_gaits = {(int(a), int(b)): g for (a, b), g in zip(idx, gait)}
    df["gait_switch"] = [len(set(win_gaits[(a, b)].tolist())) > 1 for a, b in zip(df.seq, df.start)]
    return df


def seed_avg(run):
    dfs = [load(d)[0] for d in sorted(RUNS.glob(f"{run}_s*")) if (d / "eval_test.npz").exists()]
    if not dfs:
        sys.exit(f"no eval files for {run}")
    out = dfs[0][["seq", "start", "h", "dt", "near", "win"]].copy()
    for m in ("nll", "mse", "iou"):
        out[m] = np.mean([d[m].values for d in dfs], 0)
    return out, len(dfs)


def boot(d, col, ref, n=2000, seed=0):
    """Relative gain sum(diff)/sum(ref) with a window-block bootstrap CI."""
    g = d.groupby("win")[[col, ref]].sum().values
    pt = g[:, 0].sum() / g[:, 1].sum()
    rng = np.random.default_rng(seed)
    bs = [(lambda s: s[:, 0].sum() / s[:, 1].sum())(g[rng.integers(0, len(g), len(g))]) for _ in range(n)]
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, default=["D", "C"])
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    x, y = (p + a.suffix for p in a.pair)
    split = json.load(open(ROOT / "configs/split.json"))
    norm = load_norm(CACHE / "norm_split.json")
    sur = surprise_table(split, norm)
    dx, nx = seed_avg(x)
    dy, ny = seed_avg(y)
    d = dx.merge(sur, on=["seq", "start", "h"], how="inner")
    assert len(d) == len(dx), (len(d), len(dx))
    for m in ("nll", "mse"):
        d[f"gain_{m}"] = dy[m].values - dx[m].values  # positive = x better
        d[f"ref_{m}"] = dy[m].values
    d["dec"] = pd.qcut(d.surprise, 10, labels=False)
    rows = []
    groups = [(f"decile {k + 1}", d.dec == k) for k in range(10)]
    groups += [("top 10% surprise", d.dec == 9), ("bottom 50%", d.dec < 5), ("gait switch windows", d.gait_switch),
               ("steady-gait windows", ~d.gait_switch), ("top 10% & near strike", (d.dec == 9) & d.near), ("all", d.dec >= 0)]
    for name, m in groups:
        sub = d[m]
        r = {"group": name, "n_bins": int(m.sum()), "surprise_median": float(sub.surprise.median())}
        for met in ("nll", "mse"):
            pt, lo, hi = boot(sub, f"gain_{met}", f"ref_{met}")
            r.update({f"{met}_rel_gain_%": 100 * pt, f"{met}_ci_lo": 100 * lo, f"{met}_ci_hi": 100 * hi})
        rows.append(r)
    res = pd.DataFrame(rows)
    out = ROOT / "results/phase5"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"surprise_{x}_vs_{y}.csv", index=False)
    print(f"{x} vs {y} (seeds {nx}/{ny}); positive = {x} better")
    print(res.round(3).to_string())

    dec = res.iloc[:10]
    fig, ax = plt.subplots(figsize=(7, 4))
    for met, c in (("nll", "tab:red"), ("mse", "tab:blue")):
        ax.errorbar(np.arange(1, 11), dec[f"{met}_rel_gain_%"],
                    yerr=[dec[f"{met}_rel_gain_%"] - dec[f"{met}_ci_lo"], dec[f"{met}_ci_hi"] - dec[f"{met}_rel_gain_%"]],
                    fmt="o-", color=c, capsize=3, label=met.upper())
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("decile of future-joint surprise (residual of past→future linear predictor)")
    ax.set_ylabel(f"% error reduction of {x} over {y}")
    ax.set_title(f"Does future-joint input help when the future is unpredictable? ({x} vs {y})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"surprise_{x}_vs_{y}.png", dpi=120)


if __name__ == "__main__":
    main()
