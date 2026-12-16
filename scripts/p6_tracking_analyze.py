"""Phase 6.1 analysis of src/p6_tracking.py outputs.

val  : per predictor family (A, B, C, E: mean over seeds; geo_causal) and cleaning kind (mask, keep), choose the
       threshold with the lowest val track-loss rate. Written to results/phase6/tracking/val_choice.json.
test : per condition (raw; family x kind at its val threshold), per-bin metrics
         loss  = tracks lost / tracks alive (bins with >= 5 alive tracks in every compared condition)
         fb    = mean forward-backward error of surviving tracks (px)
         alive = tracks alive
         life  = mean track length (bins) = sum alive / sum started, per region
       Breakdown by time since the nearest IMU footstrike (same 10 ms edges as scripts/analyze.py), paired contrasts
       near (0-30 ms after a strike) vs elsewhere with the Phase 4 bootstrap (analyze.boot_contrast; 50-bin blocks,
       and separately whole sequences), and per test environment.
Outputs in results/phase6/tracking/: test_summary.csv, test_contrasts.csv, test_per_env.csv, test_curves.csv,
figs/tracking_vs_footstrike.png.

usage: python scripts/p6_tracking_analyze.py val|test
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
from analyze import DT_EDGES, NEAR, boot_contrast  # noqa: E402

TR = ROOT / "results/phase6/tracking"
FAMS = {"A": ["A_s0", "A_s1", "A_s2"], "B": ["B_s0", "B_s1", "B_s2"], "C": ["C_s0", "C_s1", "C_s2"],
        "E": ["E_s0", "E_s1", "E_s2"], "geo": ["geo_causal"]}
KINDS = ("sub", "mask", "keep")


def load(pred, split):
    p = TR / f"{pred}_{split}.npz"
    return dict(np.load(p, allow_pickle=True)) if p.exists() else None


def per_bin(z, key):
    v = list(z["variants"]).index(key)
    s = z["stats"][v]
    alive, lost, fb, started = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        loss = np.where(alive > 0, lost / alive, np.nan)
        fbm = np.where(alive - lost > 0, fb / (alive - lost), np.nan)
    return {"loss": loss, "fb": fbm, "alive": alive, "started": started, "kept": z["kept"][v]}


def fam_bins(fam, key, split):
    outs = [per_bin(z, key) for z in (load(p, split) for p in FAMS[fam]) if z is not None]
    if not outs:
        return None
    return {k: np.nanmean(np.stack([o[k] for o in outs]), 0) for k in outs[0]}, len(outs)


def val():
    choice = {}
    for fam in FAMS:
        for kind in ("mask", "keep"):
            z = load(FAMS[fam][0], "val")
            if z is None:
                continue
            keys = [k for k in z["variants"] if k.startswith(kind + "@")]
            res = {}
            for k in keys:
                fb = fam_bins(fam, k, "val")[0]
                ok = fb["alive"] > 0
                res[k] = float(np.nansum(fb["loss"][ok] * fb["alive"][ok]) / fb["alive"][ok].sum())
            best = min(res, key=res.get)
            choice[f"{fam}:{kind}"] = {"chosen": best, "val_loss_rate": res}
            print(fam, kind, best, {k: round(v, 4) for k, v in res.items()})
    z = load("raw", "val")
    if z is not None:
        b = per_bin(z, "raw")
        choice["raw"] = {"val_loss_rate": float(np.nansum(b["loss"] * b["alive"]) / b["alive"].sum())}
    json.dump(choice, open(TR / "val_choice.json", "w"), indent=1)


def conditions():
    ch = json.load(open(TR / "val_choice.json"))
    cond = {"raw": ("raw", "raw")}
    for fam in FAMS:
        cond[f"{fam}:sub"] = (fam, "sub")
        for kind in ("mask", "keep"):
            if f"{fam}:{kind}" in ch:
                cond[f"{fam}:{kind}"] = (fam, ch[f"{fam}:{kind}"]["chosen"])
    return cond


def test():
    zr = load("raw", "test")
    names = list(zr["names"])
    env = np.array([n.split("_")[0] for n in names])[zr["seq"]]
    dt = zr["strike_dt"]
    near = (dt >= NEAR[0]) & (dt < NEAR[1])
    cond = conditions()
    data, nseed = {}, {}
    for c, (fam, key) in cond.items():
        if fam == "raw":
            data[c], nseed[c] = per_bin(zr, "raw"), 1
        else:
            r = fam_bins(fam, key, "test")
            if r is not None:
                data[c], nseed[c] = r
    win = zr["seq"] * 100_000 + zr["bin"] // 50
    # summary by region
    rows = []
    for c, d in data.items():
        for reg, m in (("near strike", near), ("elsewhere", ~near), ("all", np.ones_like(near))):
            ok = m & (d["alive"] > 0)
            rows.append({"condition": c, "n_seeds": nseed[c], "region": reg,
                         "loss_rate": float(np.nansum(d["loss"][ok] * d["alive"][ok]) / d["alive"][ok].sum()),
                         "fb_err_px": float(np.nanmean(d["fb"][m])), "alive_mean": float(d["alive"][m].mean()),
                         "track_life_bins": float(d["alive"][m].sum() / max(d["started"][m].sum(), 1)),
                         "events_kept": float(np.nanmean(d["kept"][m])), "n_bins": int(m.sum())})
    pd.DataFrame(rows).to_csv(TR / "test_summary.csv", index=False)
    # curves vs time since strike
    cb = np.digitize(dt, DT_EDGES) - 1
    crow = []
    for c, d in data.items():
        for i in range(len(DT_EDGES) - 1):
            m = (cb == i) & (d["alive"] > 0)
            if m.sum() < 50:
                continue
            crow.append({"condition": c, "dt_ms": (DT_EDGES[i] + DT_EDGES[i + 1]) / 2 * 1e3,
                         "loss_rate": float(np.nansum(d["loss"][m] * d["alive"][m]) / d["alive"][m].sum()),
                         "fb_err_px": float(np.nanmean(d["fb"][m])), "n_bins": int(m.sum())})
    pd.DataFrame(crow).to_csv(TR / "test_curves.csv", index=False)
    # paired contrasts: positive = x better (lower loss / lower fb error)
    pairs = []
    for kind in KINDS:
        for x, y in (("B", "A"), ("C", "A"), ("B", "E"), ("C", "E"), ("E", "A"), ("C", "geo"), ("B", "geo"), ("A", "geo")):
            pairs.append((f"{x}:{kind}", f"{y}:{kind}"))
        for x in ("A", "B", "C", "E", "geo"):
            pairs.append((f"{x}:{kind}", "raw"))
    out, penv = [], []
    for x, y in pairs:
        if x not in data or y not in data:
            continue
        for metric in ("loss", "fb"):
            a_, b_ = data[x][metric], data[y][metric]
            ok = (data[x]["alive"] >= 5) & (data[y]["alive"] >= 5) & np.isfinite(a_) & np.isfinite(b_)
            d = pd.DataFrame({"win": win[ok], "near": near[ok], "diff": (b_ - a_)[ok], "ref": b_[ok],
                              "seq": zr["seq"][ok], "env": env[ok]})
            for level in ("block50", "sequence"):
                dd = d if level == "block50" else d.assign(win=d.seq)
                st = boot_contrast(dd, n=1000)
                for reg, (pt, lo, hi) in st.items():
                    out.append({"contrast": f"{x} vs {y}", "metric": metric, "resample": level, "region": reg,
                                "estimate": pt, "ci_lo": lo, "ci_hi": hi, "n_bins": int(len(d))})
            for e in sorted(set(env)):
                st = boot_contrast(d[d.env == e], n=500)
                for reg in ("near", "else", "rel_near", "rel_else"):
                    pt, lo, hi = st[reg]
                    penv.append({"contrast": f"{x} vs {y}", "metric": metric, "env": e, "region": reg,
                                 "estimate": pt, "ci_lo": lo, "ci_hi": hi})
        print(x, y, "done", flush=True)
    pd.DataFrame(out).to_csv(TR / "test_contrasts.csv", index=False)
    pd.DataFrame(penv).to_csv(TR / "test_per_env.csv", index=False)
    # figure (b)
    cv = pd.DataFrame(crow)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    colors = {"A": "k", "B": "tab:blue", "C": "tab:red", "E": "tab:gray", "geo": "tab:green"}
    for k, kind in enumerate(KINDS):
        r = cv[cv.condition == "raw"]
        ax[k].plot(r.dt_ms, r.loss_rate, color="tab:orange", lw=2.5, label="raw events")
        for fam, col in colors.items():
            q = cv[cv.condition == f"{fam}:{kind}"]
            if len(q):
                ax[k].plot(q.dt_ms, q.loss_rate, color=col, label=f"cleaned with {fam}")
        ax[k].axvspan(0, 30, color="y", alpha=0.15)
        ax[k].axvline(0, color="k", lw=0.8, ls=":")
        ax[k].set(title=f"cleaning: {kind}", xlabel="time since nearest IMU footstrike (ms)")
    ax[0].set_ylabel("track loss rate per 10 ms bin")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    (TR / "figs").mkdir(exist_ok=True)
    fig.savefig(TR / "figs/tracking_vs_footstrike.png", dpi=130)


if __name__ == "__main__":
    val() if sys.argv[1] == "val" else test()
