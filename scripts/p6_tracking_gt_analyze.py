"""Phase 6 fix for weakness 3: analysis of src/p6_tracking_gt.py outputs (ground-truth-scored tracking).

Pose convention: the one with the lower median end-point error on raw-event tracks (chosen once, applied to all).
Per GT interval (~100 ms) and condition (mean over seeds for learned predictors):
  n0        tracks alive at the interval start with valid depth
  survival  fraction still tracked at the interval end
  verified  fraction still tracked AND within 2 px of the GT re-projection (the headline: correct tracks kept)
  precision verified / survived
  err_med   median end-point error of survivors (px, 160x120 grid)
"strike interval" = the interval contains >= 1 IMU footstrike; otherwise "no strike".
Contrasts (Phase 4 bootstrap, analyze.boot_contrast, resampling whole sequences; near = strike interval):
  every cleaner vs raw, B/C vs A/E for each kind, and gate/bodydiff (impact-targeted) vs raw.
Outputs: results/phase6/tracking_gt/summary.csv, contrasts.csv, convention.json

usage: python scripts/p6_tracking_gt_analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import boot_contrast  # noqa: E402

TG = ROOT / "results/phase6/tracking_gt"
FAMS = {"A": ["A_s0", "A_s1", "A_s2"], "B": ["B_s0", "B_s1", "B_s2"], "C": ["C_s0", "C_s1", "C_s2"],
        "E": ["E_s0", "E_s1", "E_s2"], "geo": ["geo_causal"]}
OK_PX = 2.0


def per_interval(arr, cols, conv):
    d = pd.DataFrame(arr, columns=cols)
    gx, gy = (d.gt1x, d.gt1y) if conv == 1 else (d.gt2x, d.gt2y)
    surv = np.isfinite(d.xb)
    err = np.hypot(d.xb - gx, d.yb - gy)
    d["surv"], d["ok"], d["err"] = surv, surv & (err < OK_PX), np.where(surv, err, np.nan)
    d = d[np.isfinite(gx)]
    g = d.groupby(["seq", "fa"])
    out = pd.DataFrame({"n0": g.size(), "survival": g.surv.mean(), "verified": g.ok.mean(),
                        "n_surv": g.surv.sum(), "n_ok": g.ok.sum(), "err_med": g.err.median(),
                        "n_strikes": g.n_strikes.first()})
    return out


def main():
    raw = np.load(TG / "raw.npz")
    cols = list(raw["cols"])
    d = pd.DataFrame(raw["raw"], columns=cols)
    s = np.isfinite(d.xb)
    e1 = np.nanmedian(np.hypot(d.xb - d.gt1x, d.yb - d.gt1y)[s])
    e2 = np.nanmedian(np.hypot(d.xb - d.gt2x, d.yb - d.gt2y)[s])
    conv = 1 if e1 <= e2 else 2
    zero = np.nanmedian(np.hypot(d.xb - d.xa, d.yb - d.ya)[s])
    json.dump({"median_err_convention1_px": float(e1), "median_err_convention2_px": float(e2),
               "chosen": conv, "median_raw_track_displacement_px": float(zero),
               "note": "chosen on raw-event tracks only; a zero-motion predictor would score the displacement"},
              open(TG / "convention.json", "w"), indent=1)
    print("convention", conv, e1, e2, "zero-motion", zero, flush=True)
    conds = {"raw": per_interval(raw["raw"], cols, conv)}
    for fam, preds in FAMS.items():
        zs = [np.load(TG / f"{p}.npz") for p in preds if (TG / f"{p}.npz").exists()]
        if not zs:
            continue
        for kind in [k for k in zs[0].files if k not in ("cols", "names")]:
            per = [per_interval(z[kind], cols, conv) for z in zs]
            idx = per[0].index
            for p in per[1:]:
                idx = idx.intersection(p.index)
            m = sum(p.loc[idx] for p in per) / len(per)
            m["n_strikes"] = per[0].loc[idx, "n_strikes"]
            conds[f"{fam}:{kind}"] = m
    rows = []
    for c, m in conds.items():
        for reg, sel in (("strike interval", m.n_strikes > 0), ("no strike", m.n_strikes == 0), ("all", m.n0 > 0)):
            mm = m[sel]
            rows.append({"condition": c, "region": reg, "n_intervals": len(mm), "tracks_at_start": mm.n0.mean(),
                         "survival": mm.survival.mean(), "verified": mm.verified.mean(),
                         "precision": mm.n_ok.sum() / max(mm.n_surv.sum(), 1), "err_med_px": mm.err_med.median()})
    pd.DataFrame(rows).to_csv(TG / "summary.csv", index=False)
    pairs = [(c, "raw") for c in conds if c != "raw"]
    for kind in ("sub", "mask", "keep"):
        for x, y in (("B", "A"), ("C", "A"), ("B", "E"), ("C", "E"), ("B", "geo"), ("C", "geo")):
            pairs.append((f"{x}:{kind}", f"{y}:{kind}"))
    pairs += [("C:gate", "B:gate"), ("C:bodydiff", "B:bodydiff")]
    crow = []
    for x, y in pairs:
        if x not in conds or y not in conds:
            continue
        idx = conds[x].index.intersection(conds[y].index)
        for metric in ("verified", "survival"):
            a, b = conds[x].loc[idx, metric], conds[y].loc[idx, metric]
            dd = pd.DataFrame({"win": idx.get_level_values(0), "near": (conds[x].loc[idx, "n_strikes"] > 0).values,
                               "diff": (a - b).values, "ref": b.values})
            st = boot_contrast(dd, n=1000)
            for reg, (pt, lo, hi) in st.items():
                crow.append({"contrast": f"{x} vs {y}", "metric": metric, "resample": "sequence", "region": reg,
                             "estimate": pt, "ci_lo": lo, "ci_hi": hi, "n_intervals": len(idx)})
    pd.DataFrame(crow).to_csv(TG / "contrasts.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
