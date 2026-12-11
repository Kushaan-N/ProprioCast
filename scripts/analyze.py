"""Phase 2/4 analysis from cached eval files (runs/<name>_s<seed>/eval_test.npz). No training needed.

Metrics per target bin (10 ms): IoU of active pixels (rate > val-chosen tau vs count > 0),
MSE of counts, Poisson NLL. Breakdowns: time to nearest footstrike, horizon (10..50 ms), gait.
Headline: 'near' = target bin center 0..30 ms AFTER a footstrike; 'else' = all other bins.
Contrasts (paired on identical test bins, averaged over seeds): B-A, C-B, D-C, E-A, C-A,
with 95% bootstrap CIs resampling test windows (block = window).

usage: python scripts/analyze.py [--runs A B C D E] [--baselines last mean] [--tag split]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocess import GAITS  # noqa: E402

RUNS = Path(os.environ.get("PROPRIO_RUNS", "/scratch4/workspace/knaskar_umass_edu-proprio/runs"))
OUT = Path(__file__).resolve().parents[1] / "results" / "phase4"
NEAR = (0.0, 0.03)
DT_EDGES = np.arange(-0.155, 0.16, 0.01)
COLORS = {"A": "k", "B": "tab:blue", "C": "tab:red", "D": "tab:purple", "E": "tab:gray",
          "last": "tab:olive", "mean": "tab:brown", "geo_causal": "tab:green", "geo_oracle": "tab:cyan",
          "geodepth_causal": "tab:pink", "geodepth_oracle": "tab:purple"}
BASELINES = ("last", "mean", "geo_causal", "geo_oracle", "geodepth_causal", "geodepth_oracle")


def load(run_dir):
    z = np.load(run_dir / "eval_test.npz")
    ti = int(z["tau_idx"])
    df = pd.DataFrame({
        "seq": z["seq"].ravel(), "start": z["start"].ravel(), "h": z["h"].ravel(),
        "dt": z["strike_dt"].ravel(), "gait": z["gait"].ravel(),
        "iou": (z["inter"][..., ti] / np.maximum(z["union"][..., ti], 1)).ravel(),
        "mse": z["mse"].ravel(), "nll": z["nll"].ravel(), "n_events": z["n_events"].ravel()})
    df["win"] = df["seq"] * 10_000_000 + df["start"]
    df["near"] = (df.dt >= NEAR[0]) & (df.dt < NEAR[1])
    names = z["seq_names"] if "seq_names" in z else None
    return df, names


def boot_contrast(d, n=2000, seed=0):
    """Window-block bootstrap of a paired contrast, weighting every target bin equally.

    d: per-bin frame with win, near, diff (x better than y, signed), ref (y's metric).
    Returns point estimates and 95% CIs for: mean diff near / else / all, the difference
    near-else (does the gain concentrate after strikes?), and the relative gain diff/ref near and else.
    """
    g = d.assign(dn=d["diff"] * d.near, de=d["diff"] * ~d.near, rn=d.ref * d.near, re=d.ref * ~d.near,
                 nn=d.near.astype(float), ne=(~d.near).astype(float)).groupby("win")[
        ["dn", "de", "rn", "re", "nn", "ne"]].sum().values
    def stats(S):
        dn, de, rn, re, nn, ne = S
        return np.array([dn / nn, de / ne, (dn + de) / (nn + ne), dn / nn - de / ne, dn / rn, de / re])
    point = stats(g.sum(0))
    rng = np.random.default_rng(seed)
    bs = np.array([stats(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(n)])
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    keys = ["near", "else", "all", "near-else", "rel_near", "rel_else"]
    return {k: (point[i], lo[i], hi[i]) for i, k in enumerate(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["A", "B", "C", "D", "E"])
    ap.add_argument("--baselines", nargs="*", default=["last", "mean"])
    ap.add_argument("--suffix", default="", help="run-name suffix, e.g. 2 for A2..E2 (labels stay A..E)")
    ap.add_argument("--tag", default="split")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)

    data = {}  # name -> list of per-seed dfs
    for r in a.runs:
        ds = sorted(RUNS.glob(f"{r}{a.suffix}_s*"))
        ds = [d for d in ds if (d / "eval_test.npz").exists()]
        if ds:
            data[r] = [load(d)[0] for d in ds]
    for b in a.baselines:
        d = RUNS / f"baseline_{b}_{a.tag}"
        if (d / "eval_test.npz").exists():
            data[b] = [load(d)[0]]
    if not data:
        sys.exit("no eval files found")
    print({k: len(v) for k, v in data.items()})
    _, seq_names = load(next(d for d in RUNS.glob("*_s*") if (d / "eval_test.npz").exists()))

    # ---------- headline table: per run, mean +- std over seeds
    rows = []
    for name, dfs in data.items():
        per_seed = []
        for df in dfs:
            per_seed.append({
                "iou_near": df[df.near].iou.mean(), "iou_else": df[~df.near].iou.mean(),
                "mse_near": df[df.near].mse.mean(), "mse_else": df[~df.near].mse.mean(),
                "nll_near": df[df.near].nll.mean(), "nll_else": df[~df.near].nll.mean(),
                "iou_all": df.iou.mean(), "mse_all": df.mse.mean(), "nll_all": df.nll.mean()})
        p = pd.DataFrame(per_seed)
        row = {"run": name, "seeds": len(dfs)}
        for c in p.columns:
            row[c] = p[c].mean()
            row[c + "_sd"] = p[c].std(ddof=1) if len(p) > 1 else np.nan
        rows.append(row)
    head = pd.DataFrame(rows).set_index("run")
    if "mean" in head.index:  # error relative to the mean-of-inputs baseline: removes event-density effects
        for m in ("mse", "nll"):
            for r in ("near", "else"):
                head[f"{m}_{r}_rel_meanbase"] = head[f"{m}_{r}"] / head.loc["mean", f"{m}_{r}"]
    head.to_csv(out / "headline.csv")

    # ---------- paired contrasts on identical bins (seed-averaged per bin)
    def seed_avg(name, col):
        m = pd.concat([df[col] for df in data[name]], axis=1).mean(1)
        return m

    base = data[next(iter(data))][0][["win", "h", "dt", "near", "gait", "seq"]].copy()
    contrasts = []
    pairs = [("B", "A"), ("C", "B"), ("C", "A"), ("D", "C"), ("E", "A"), ("C", "E"), ("A", "last"), ("A", "mean"),
             ("A", "geo_causal"), ("B", "geo_causal"), ("C", "geo_causal"), ("geo_causal", "mean"),
             ("geo_oracle", "geo_causal"), ("A", "geodepth_causal"), ("C", "geodepth_causal"),
             ("geodepth_causal", "geo_causal"), ("geodepth_oracle", "geo_oracle")]
    for x, y in pairs:
        if x not in data or y not in data:
            continue
        for metric, sign in (("iou", 1), ("nll", -1), ("mse", -1)):
            d = base.copy()
            d["diff"] = sign * (seed_avg(x, metric) - seed_avg(y, metric))  # positive = x better
            d["ref"] = seed_avg(y, metric)
            st = boot_contrast(d)
            for region, (pt, lo, hi) in st.items():
                ps = []  # per-seed spread of the contrast (seeds paired by index)
                if region in ("near", "else", "all"):
                    msk = {"near": d.near, "else": ~d.near, "all": d.near | ~d.near}[region].values
                    for i in range(min(len(data[x]), len(data[y]))):
                        dx, dy = data[x][i], data[y][i]
                        ps.append(sign * (dx[msk][metric].mean() - dy[msk][metric].mean()))
                contrasts.append({"contrast": f"{x}-{y}", "metric": metric, "region": region,
                                  "estimate": float(pt), "ci_lo": float(lo), "ci_hi": float(hi),
                                  "seed_sd": float(np.std(ps, ddof=1)) if len(ps) > 1 else np.nan,
                                  "per_seed": [round(float(v), 5) for v in ps]})
    con = pd.DataFrame(contrasts)
    con.to_csv(out / "contrasts.csv", index=False)

    # ---------- main figure: metric vs time to footstrike
    centers = (DT_EDGES[:-1] + DT_EDGES[1:]) / 2 * 1e3
    curves = {}
    for metric in ("iou", "nll", "mse"):
        fig, axs = plt.subplots(1, 3, figsize=(21, 5))
        for name, dfs in data.items():
            ys = []
            for df in dfs:
                b = pd.cut(df.dt, DT_EDGES, labels=False)
                ys.append(df.groupby(b)[metric].mean().reindex(range(len(centers))).values)
            ys = np.array(ys)
            curves[(metric, name)] = ys
            m = np.nanmean(ys, 0)
            if name in ("last", "mean"):  # far off-scale; shown via the ratio panel
                continue
            axs[0].plot(centers, m, color=COLORS.get(name), label=f"{name} (n={len(dfs)})",
                        ls="--" if name in BASELINES else "-")
            if len(dfs) > 1:
                sd = np.nanstd(ys, 0, ddof=1)
                axs[0].fill_between(centers, m - sd, m + sd, color=COLORS.get(name), alpha=0.2)
        ref = curves.get((metric, "A"))
        if ref is not None:
            for name in data:
                if name in ("A",) + BASELINES or (metric, name) not in curves:
                    continue
                ys = curves[(metric, name)]
                k = min(len(ys), len(ref))
                dd = (ys[:k] - ref[:k]) * (1 if metric == "iou" else -1)
                m = np.nanmean(dd, 0)
                axs[1].plot(centers, m, color=COLORS.get(name), label=f"{name} − A")
                if k > 1:
                    sd = np.nanstd(dd, 0, ddof=1)
                    axs[1].fill_between(centers, m - sd, m + sd, color=COLORS.get(name), alpha=0.2)
            axs[1].axhline(0, color="k", lw=0.8)
            axs[1].set_ylabel(f"improvement over A ({'ΔIoU' if metric == 'iou' else '−Δ' + metric})")
        mb = curves.get((metric, "mean"))
        if mb is not None:
            for name in data:
                if name in ("last", "mean"):
                    continue
                r = curves[(metric, name)] / mb[0]
                m = np.nanmean(r, 0)
                axs[2].plot(centers, m, color=COLORS.get(name), label=name)
                if len(r) > 1:
                    sd = np.nanstd(r, 0, ddof=1)
                    axs[2].fill_between(centers, m - sd, m + sd, color=COLORS.get(name), alpha=0.2)
            axs[2].set_ylabel(f"{metric} / {metric} of mean-of-inputs baseline"
                              + (" (higher better)" if metric == "iou" else " (lower better)"))
        for ax in axs:
            ax.axvspan(NEAR[0] * 1e3, NEAR[1] * 1e3, color="tab:red", alpha=0.08)
            ax.axvline(0, color="tab:red", lw=0.8)
            ax.set_xlabel("target bin time relative to nearest footstrike (ms)")
            ax.legend(fontsize=8)
        axs[0].set_ylabel(metric + (" (higher better)" if metric == "iou" else " (lower better)"))
        fig.suptitle(f"{metric} vs time to footstrike, test split; band = ±1 sd across seeds; red band = headline 'near' region")
        fig.tight_layout()
        fig.savefig(out / "figs" / f"main_{metric}_vs_footstrike.png", dpi=120)
        plt.close(fig)

    # ---------- horizon and gait breakdowns
    br = []
    for name, dfs in data.items():
        for si, df in enumerate(dfs):
            for h, g in df.groupby("h"):
                br.append({"run": name, "seed": si, "by": "horizon_ms", "key": int(h) * 10,
                           "iou": g.iou.mean(), "mse": g.mse.mean(), "nll": g.nll.mean(),
                           "iou_near": g[g.near].iou.mean(), "iou_else": g[~g.near].iou.mean()})
            if seq_names is not None:
                light = np.array([str(n).split("_")[1] for n in seq_names])[df.seq.values.astype(int)]
                for li, g in df.groupby(light):
                    br.append({"run": name, "seed": si, "by": "light", "key": li, "n": len(g),
                               "iou": g.iou.mean(), "mse": g.mse.mean(), "nll": g.nll.mean(),
                               "iou_near": g[g.near].iou.mean(), "iou_else": g[~g.near].iou.mean(),
                               "nll_near": g[g.near].nll.mean(), "nll_else": g[~g.near].nll.mean(),
                               "mse_near": g[g.near].mse.mean(), "mse_else": g[~g.near].mse.mean()})
            for gi, g in df.groupby("gait"):
                br.append({"run": name, "seed": si, "by": "gait", "key": GAITS[int(gi)], "n": len(g),
                           "iou": g.iou.mean(), "mse": g.mse.mean(), "nll": g.nll.mean(),
                           "iou_near": g[g.near].iou.mean(), "iou_else": g[~g.near].iou.mean(),
                           "nll_near": g[g.near].nll.mean(), "nll_else": g[~g.near].nll.mean(),
                           "mse_near": g[g.near].mse.mean(), "mse_else": g[~g.near].mse.mean()})
    br = pd.DataFrame(br)
    agg = br.groupby(["by", "key", "run"]).agg(["mean", "std"]).drop(columns="seed", level=0)
    agg.to_csv(out / "breakdowns.csv")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in data:
        s = br[(br.run == name) & (br.by == "horizon_ms")].groupby("key")[["iou_near", "iou_else"]].mean()
        axs[0].plot(s.index, s.iou_near, "o-", color=COLORS.get(name), label=f"{name} near")
        axs[0].plot(s.index, s.iou_else, "o--", color=COLORS.get(name), alpha=0.6)
    axs[0].set_xlabel("prediction horizon (ms)")
    axs[0].set_ylabel("IoU (solid: near strike, dashed: elsewhere)")
    axs[0].legend(fontsize=7)
    gk = [g for g in GAITS if g in set(br[br.by == "gait"].key)]
    w = 0.8 / len(data)
    for i, name in enumerate(data):
        s = br[(br.run == name) & (br.by == "gait")].groupby("key").iou.mean().reindex(gk)
        axs[1].bar(np.arange(len(gk)) + i * w, s.values, w, color=COLORS.get(name), label=name)
    axs[1].set_xticks(np.arange(len(gk)) + 0.4 - w / 2)
    axs[1].set_xticklabels(gk)
    axs[1].set_ylabel("IoU")
    axs[1].set_ylim(bottom=max(0, np.nanmin(br[br.by == 'gait'].iou) - 0.05))
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figs" / "breakdown_horizon_gait.png", dpi=120)
    plt.close(fig)

    # ---------- markdown summary
    with open(out / "summary.md", "w") as f:
        f.write("## Headline (test split; mean ± sd over seeds)\n\n")
        cols = ["seeds", "iou_near", "iou_near_sd", "iou_else", "iou_else_sd", "nll_near", "nll_near_sd",
                "nll_else", "nll_else_sd", "mse_near", "mse_else"] + [c for c in head.columns if c.endswith("rel_meanbase")]
        f.write(head[cols].round(5).to_markdown() + "\n\n")
        f.write("## Paired contrasts (positive = first run better; seed-averaged per bin; 95% window-block bootstrap CI, bins weighted equally)\n\n"
                "near-else: gain near strikes minus gain elsewhere. rel_*: gain / second run's metric in that region.\n\n")
        f.write(con.round(5).to_markdown(index=False) + "\n\n")
        n_near = int(base.near.sum())
        f.write(f"test target bins: {len(base)}, near-strike bins: {n_near} ({100 * n_near / len(base):.1f}%), "
                f"test sequences: {list(seq_names) if seq_names is not None else '?'}\n")
    print(head[["seeds", "iou_near", "iou_else", "nll_near", "nll_else"]].round(4).to_string())
    print(con.drop(columns="per_seed").round(5).to_string())


if __name__ == "__main__":
    main()
