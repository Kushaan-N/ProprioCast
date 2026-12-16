"""Phase 6 paper figures (a), (c), (d). Figure (b) is written by scripts/p6_tracking_analyze.py.

(a) gain vs time since footstrike: relative NLL reduction of B over A and C over B (small and large), per 10 ms
    bin of time since the nearest IMU footstrike, 95% CI from the Phase 4 bootstrap (analyze.boot_contrast)
    resampling whole sequences. -> results/phase6/figs/fig_a_gain_vs_footstrike.{png,csv}
(c) real moving-object examples: input events, A and C predictions (seed 0) for the target bin, the Pearson
    residual and the label box. -> results/phase6/figs/fig_c_real_imo_examples.png
(d) model size vs test NLL (mean over 3 seeds, error bar = seed SD), runs A-E at 3M and 47M parameters.
    -> results/phase6/figs/fig_d_size_vs_nll.{png,csv}

usage: python scripts/p6_figures.py a|c|d
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze import DT_EDGES, RUNS, boot_contrast, load  # noqa: E402

OUT = ROOT / "results/phase6/figs"


def fig_a():
    rows = []
    for suffix, fam in (("", "3M"), ("L", "47M")):
        data = {}
        for r in "ABC":
            ds = sorted(d for d in RUNS.glob(f"{r}{suffix}_s[0-9]") if (d / "eval_test.npz").exists())
            data[r] = [load(d)[0] for d in ds]
        base = data["A"][0][["win", "seq", "dt"]].copy()
        cb = np.digitize(base.dt.values, DT_EDGES) - 1
        avg = {r: pd.concat([d["nll"] for d in v], axis=1).mean(axis=1).values for r, v in data.items()}
        for x, y in (("B", "A"), ("C", "B")):
            for i in range(len(DT_EDGES) - 1):
                m = cb == i
                if m.sum() < 500:
                    continue
                d = pd.DataFrame({"win": base.seq.values, "near": m, "diff": avg[y] - avg[x], "ref": avg[y]})
                pt, lo, hi = boot_contrast(d, n=300)["rel_near"]
                rows.append({"model": fam, "contrast": f"{x}{suffix} vs {y}{suffix}",
                             "dt_ms": (DT_EDGES[i] + DT_EDGES[i + 1]) / 2 * 1e3, "rel_nll_gain": pt,
                             "ci_lo": lo, "ci_hi": hi, "n_bins": int(m.sum()), "resample": "sequence"})
            print(fam, x, y, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fig_a_gain_vs_footstrike.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, (x, y) in enumerate((("B", "A"), ("C", "B"))):
        for fam, col in (("3M", "tab:blue"), ("47M", "tab:red")):
            q = df[(df.model == fam) & df.contrast.str.startswith(x)]
            ax[k].plot(q.dt_ms, 100 * q.rel_nll_gain, color=col, label=f"{fam} parameters")
            ax[k].fill_between(q.dt_ms, 100 * q.ci_lo, 100 * q.ci_hi, color=col, alpha=0.2)
        ax[k].axvspan(0, 30, color="y", alpha=0.15)
        ax[k].axvline(0, color="k", lw=0.8, ls=":")
        ax[k].axhline(0, color="k", lw=0.5)
        ax[k].set(xlabel="time since nearest IMU footstrike (ms)", ylabel="relative NLL reduction (%)",
                  title=f"{x} (+{'IMU' if x == 'B' else 'joint state'}) over {y}")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_a_gain_vs_footstrike.png", dpi=150)


def fig_d():
    fair = pd.read_csv(ROOT / "results/phase6/audit/fairness.csv").set_index("run")
    rows = []
    for path, suffix in ((ROOT / "results/phase4/headline.csv", ""), (ROOT / "results/phase5/large/headline.csv", "L")):
        h = pd.read_csv(path).set_index("run")
        for r in "ABCDE":
            rows.append({"run": f"{r}{suffix}", "params": int(fair.loc[f"{r}{suffix}_s0", "params"]),
                         "test_nll": float(h.loc[r, "nll_all"]), "seed_sd": float(h.loc[r, "nll_all_sd"]),
                         "seeds": int(h.loc[r, "seeds"]), "source": str(path.relative_to(ROOT))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fig_d_size_vs_nll.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    col = {"A": "k", "B": "tab:blue", "C": "tab:red", "D": "tab:purple", "E": "tab:gray"}
    for r in "ABCDE":
        q = df[df.run.str[0] == r]
        ax.errorbar(q.params / 1e6, q.test_nll, yerr=q.seed_sd, marker="o", color=col[r], label=r, capsize=3)
    ax.set_xscale("log")
    ax.set(xlabel="parameters (millions, log)", ylabel="test NLL (lower is better)",
           title="model size vs conditioning")
    ax.legend(title="run", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_d_size_vs_nll.png", dpi=150)
    # paired contrasts across sizes on identical test bins (seed-averaged), Phase 4 bootstrap by window and sequence
    avg = {}
    for r in ("A", "B", "C", "AL", "BL"):
        ds = sorted(d for d in RUNS.glob(f"{r}_s[0-9]") if (d / "eval_test.npz").exists())
        dfs = [load(d)[0] for d in ds]
        avg[r] = pd.concat([d["nll"] for d in dfs], axis=1).mean(axis=1).values
        base = dfs[0]
    crow = []
    for x, y in (("B", "AL"), ("C", "AL"), ("BL", "B"), ("AL", "A")):
        for level, key in (("window", base.win.values), ("sequence", base.seq.values)):
            d = pd.DataFrame({"win": key, "near": base.near.values, "diff": avg[y] - avg[x], "ref": avg[y]})
            st = boot_contrast(d, n=1000)
            for reg in ("all", "near", "else", "rel_near", "rel_else"):
                pt, lo, hi = st[reg]
                crow.append({"contrast": f"{x} vs {y}", "metric": "nll", "resample": level, "region": reg,
                             "estimate": pt, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(crow).to_csv(OUT / "fig_d_cross_size_contrasts.csv", index=False)


def fig_c():
    import torch
    from geo_baseline import GyroWindows
    from train import CACHE, get_norm, make_model
    labels = [L for L in json.load(open(ROOT / "results/phase6/real_imo/labels.json")) if L["kind"] == "positive"]
    picks = {}
    for L in labels:  # one window per event: the one with the most labeled bins
        if L["event"] not in picks or len(L["boxes"]) > len(picks[L["event"]]["boxes"]):
            picks[L["event"]] = L
    picks = [picks[e] for e in ("E1", "E5", "E8", "E9")]
    split = json.load(open(ROOT / "configs/split.json"))
    norm = get_norm(split, CACHE / "norm_split.json")
    models = {}
    for r in ("A_s0", "C_s0"):
        cfg = json.load(open(RUNS / r / "config.json"))
        m = make_model(cfg).eval()
        m.load_state_dict(torch.load(RUNS / r / "model.pt", map_location="cpu"))
        ds = GyroWindows(CACHE, split["test"], norm, cfg["cond"], stride=5, seed=2000)
        models[r] = (m, ds)
    key = {(models["A_s0"][1].seqs[si].root.name, int(st)): k for k, (si, st) in enumerate(models["A_s0"][1].idx)}
    fig, ax = plt.subplots(len(picks), 6, figsize=(16, 2.6 * len(picks)))
    for row, L in enumerate(picks):
        k = key[(L["seq"], L["start"])]
        h = int(max(L["boxes"], key=lambda q: L["boxes"][q][0][2] - L["boxes"][q][0][0]))
        out = {}
        for r, (m, ds) in models.items():
            d = ds[k]
            with torch.no_grad():
                lam = torch.exp(m(torch.log1p(d["x"][None].float()), d["c"][None]).clamp(-12, 8))[0, h]
            out[r] = lam.numpy()
            y = d["y"][h].float().numpy()
            x_last = d["x"][-1].float().numpy()
        res = {r: ((y - lam_) ** 2 / (lam_ + 1e-6)).sum(0) for r, lam_ in out.items()}
        panels = [("last input bin", x_last.sum(0)), (f"target bin +{10 * (h + 1)} ms", y.sum(0)),
                  ("A prediction", out["A_s0"].sum(0)), ("C prediction", out["C_s0"].sum(0)),
                  ("A residual (Pearson)", res["A_s0"]), ("C residual (Pearson)", res["C_s0"])]
        vmax_r = np.percentile(np.r_[res["A_s0"].ravel(), res["C_s0"].ravel()], 99.9)
        for c, (t, im) in enumerate(panels):
            a = ax[row, c]
            a.imshow(im, cmap="magma", vmin=0, vmax=(vmax_r if "residual" in t else max(np.percentile(im, 99.5), 1e-3)))
            for x0, y0, x1, y1 in L["boxes"][str(h)]:
                a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="c", lw=1))
            a.set_title(t if row == 0 else "", fontsize=8)
            a.set_xticks([])
            a.set_yticks([])
        ax[row, 0].set_ylabel(f"{L['event']} {L['seq']}", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_c_real_imo_examples.png", dpi=130)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"a": fig_a, "c": fig_c, "d": fig_d}[sys.argv[1]]()
