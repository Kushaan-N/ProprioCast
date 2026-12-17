"""Phase 6.2/6.3 analysis of src/p6_imo.py outputs.

val  : choose the uncertainty weight K (one K for all families, best mean window AUROC on synthetic val objects),
       reliability of the ensemble rate (P(count > 0) = 1 - exp(-mu)) and of the residual scale.
test : per family and score, window AUROC and pixel AP (all / near strike / elsewhere) with 95% bootstrap CIs;
       paired bootstrap of AUROC differences between families (same windows, same resamples), resampling windows
       and, separately, sequences; FPR at 80% TPR near vs elsewhere for the raw and normalized residuals.

usage: python scripts/p6_imo_analyze.py val
       python scripts/p6_imo_analyze.py test [--labels synthetic|real_labels]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imo_residual import auroc  # noqa: E402

IMO = ROOT / "results/phase6/imo"
NB = 1000
PAIRS = [("B", "A"), ("C", "A"), ("C", "B"), ("C", "E"), ("E", "A"), ("BL", "AL"), ("CL", "AL"), ("CL", "BL"),
         ("CL", "EL"), ("EL", "AL"), ("C", "AL"), ("B", "AL")]


def load(tag, split, fam):
    p = IMO / f"{tag}_{split}_{fam}.npz"
    return dict(np.load(p, allow_pickle=True)) if p.exists() else None


def seed_auc(z, idx, prefix="dev_s"):
    names = list(z["score_names"])
    ks = [i for i, n in enumerate(names) if n.startswith(prefix)]
    return np.mean([auroc(z["wscore"][k][idx], z["has"][idx]) for k in ks])


def score_auc(z, name, idx):
    k = list(z["score_names"]).index(name)
    return auroc(z["wscore"][k][idx], z["has"][idx])


def fpr_at_tpr(s, l, tpr=0.8):
    if l.sum() == 0 or (~l).sum() == 0:
        return np.nan
    thr = np.quantile(s[l], 1 - tpr)
    return float((s[~l] >= thr).mean())


def val(a):
    rows, cal = [], []
    for fam in ("A", "C", "AL", "CL"):
        z = load("synthetic", "val", fam)
        if z is None:
            continue
        idx = np.arange(len(z["has"]))
        for n in z["score_names"]:
            rows.append({"family": fam, "score": n, "window_auroc": score_auc(z, n, idx)})
        if len(z["calib"]):
            cal.append((fam, z["calib"]))
    df = pd.DataFrame(rows)
    pear = df[df.score.str.startswith("pear_k")].groupby("score").window_auroc.mean()
    best = pear.idxmax()
    K = float(best.replace("pear_k", ""))
    df.to_csv(IMO / "val_scores.csv", index=False)
    json.dump({"chosen_K": K, "criterion": "mean synthetic val window AUROC over families A, C, AL, CL",
               "mean_auroc_by_K": pear.to_dict()}, open(IMO / "val_choice.json", "w"), indent=1)
    print(df.pivot(index="score", columns="family", values="window_auroc").round(4), "\nchosen K", K)
    # reliability: ensemble rate vs observed occupancy, and residual scale vs mu
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    crow = []
    edges = np.r_[0, np.logspace(-3, 1, 17)]
    for fam, c in cal:
        mu, var, y = c[:, 0], c[:, 1], c[:, 2]
        b = np.digitize(mu, edges) - 1
        for i in range(len(edges) - 1):
            m = b == i
            if m.sum() < 200:
                continue
            pz = float((1 - np.exp(-mu[m])).mean())
            oz = float((y[m] > 0).mean())
            r0 = float(((y[m] - mu[m]) ** 2 / (mu[m] + 1e-6)).mean())
            rk = float(((y[m] - mu[m]) ** 2 / (mu[m] + K * var[m] + 1e-6)).mean())
            crow.append({"family": fam, "mu_lo": edges[i], "mu_hi": edges[i + 1], "n": int(m.sum()),
                         "pred_p_nonzero": pz, "obs_p_nonzero": oz, "pearson_sq_K0": r0, f"pearson_sq_K{K:g}": rk,
                         "mean_seed_var_over_mu": float((var[m] / (mu[m] + 1e-6)).mean())})
        cf = pd.DataFrame([r for r in crow if r["family"] == fam])
        ax[0].plot(cf.pred_p_nonzero, cf.obs_p_nonzero, "o-", label=fam)
        ax[1].semilogx((cf.mu_lo + cf.mu_hi) / 2 + 1e-4, cf.pearson_sq_K0, "o-", label=f"{fam} K=0")
        ax[1].semilogx((cf.mu_lo + cf.mu_hi) / 2 + 1e-4, cf[f"pearson_sq_K{K:g}"], "s--", label=f"{fam} K={K:g}")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(xlabel="predicted P(count > 0)", ylabel="observed fraction", title="val reliability (no objects)")
    ax[1].axhline(1, color="k", lw=1, ls=":")
    ax[1].set(xlabel="ensemble rate mu (per pixel, polarity, 10 ms)", ylabel="mean squared Pearson residual",
              title="residual scale (1 = calibrated)")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    (IMO / "figs").mkdir(exist_ok=True)
    fig.savefig(IMO / "figs/val_reliability.png", dpi=130)
    pd.DataFrame(crow).to_csv(IMO / "val_reliability.csv", index=False)


def test(a):
    K = json.load(open(IMO / "val_choice.json"))["chosen_K"]
    kname = f"pear_k{K:g}"
    fams = {f: load(a.labels, "test", f) for f in ("A", "B", "C", "E", "AL", "BL", "CL", "EL")}
    fams = {f: z for f, z in fams.items() if z is not None}
    if a.exclude_kind:  # drop label kinds (e.g. flicker_negative) using the labels file the scores were made from
        lab = json.load(open(ROOT / "results/phase6/real_imo" / f"{a.labels}.json"))
        drop = {(L["seq"], L["start"]) for L in lab if L["kind"] in a.exclude_kind}
        tnames = json.load(open(ROOT / "configs/split.json"))["test"]
        for f, z in fams.items():
            keep = np.array([(tnames[q], int(st)) not in drop for q, st in zip(z["seq"], z["start"])])
            for k in ("sel", "near", "has", "seq", "start"):
                z[k] = z[k][keep]
            z["wscore"], z["pixel_ap"] = z["wscore"][:, keep], z["pixel_ap"][:, keep]
    z0 = next(iter(fams.values()))
    n = len(z0["has"])
    has, near, seq = z0["has"].astype(bool), z0["near"].astype(bool), z0["seq"]
    regions = {"all": np.ones(n, bool), "near strike": near, "elsewhere": ~near}
    rng = np.random.default_rng(1)
    useqs = np.unique(seq)
    boot_w = [rng.integers(0, n, n) for _ in range(NB)]
    boot_s = []
    for _ in range(NB):
        pick = rng.choice(useqs, len(useqs))
        boot_s.append(np.concatenate([np.flatnonzero(seq == s) for s in pick]))
    rows, prow, frow = [], [], []
    names = ["seed_mean_dev", "dev_ens", "pear_k0", kname]

    def metric(z, name, idx):
        idx = idx[(z["has"][idx] == 1) | (z["has"][idx] == 0)]
        if has[idx].all() or (~has[idx]).all():
            return np.nan
        return seed_auc(z, idx) if name == "seed_mean_dev" else score_auc(z, name, idx)

    def pap(z, name, m):
        nm = list(z["score_names"])
        if name == "seed_mean_dev":
            ks = [i for i, s in enumerate(nm) if s.startswith("dev_s")]
            return float(np.mean([np.nanmean(z["pixel_ap"][k][m & has]) for k in ks]))
        return float(np.nanmean(z["pixel_ap"][nm.index(name)][m & has]))

    for f, z in fams.items():
        for name in names:
            for r, m in regions.items():
                idx = np.flatnonzero(m)
                au = metric(z, name, idx)
                bs = [metric(z, name, b[m[b]]) for b in boot_w[:300]]
                rows.append({"family": f, "score": name, "region": r, "window_auroc": au,
                             "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5),
                             "pixel_ap": pap(z, name, m), "n_windows": int(m.sum()), "n_with_object": int((m & has).sum()),
                             "n_seeds": int(sum(s.startswith("dev_s") for s in z["score_names"]))})
        for name in ("dev_ens", kname):
            k = list(z["score_names"]).index(name)
            for r, m in regions.items():
                s, l = z["wscore"][k][m], has[m]
                pt = fpr_at_tpr(s, l)
                bs = []
                for b in boot_w[:300]:
                    bb = b[m[b]]
                    bs.append(fpr_at_tpr(z["wscore"][k][bb], has[bb]))
                frow.append({"family": f, "score": name, "region": r, "fpr_at_tpr80": pt,
                             "ci_lo": np.nanpercentile(bs, 2.5) if np.isfinite(bs).any() else np.nan,
                             "ci_hi": np.nanpercentile(bs, 97.5) if np.isfinite(bs).any() else np.nan})
        # paired normalized-minus-raw FPR difference per region
        kr, kn = list(z["score_names"]).index("dev_ens"), list(z["score_names"]).index(kname)
        for r, m in regions.items():
            d0 = fpr_at_tpr(z["wscore"][kn][m], has[m]) - fpr_at_tpr(z["wscore"][kr][m], has[m])
            bs = []
            for b in boot_w[:300]:
                bb = b[m[b]]
                bs.append(fpr_at_tpr(z["wscore"][kn][bb], has[bb]) - fpr_at_tpr(z["wscore"][kr][bb], has[bb]))
            frow.append({"family": f, "score": f"{kname} minus dev_ens", "region": r, "fpr_at_tpr80": d0,
                         "ci_lo": np.nanpercentile(bs, 2.5) if np.isfinite(bs).any() else np.nan,
                             "ci_hi": np.nanpercentile(bs, 97.5) if np.isfinite(bs).any() else np.nan})
    for x, y in PAIRS:
        if x not in fams or y not in fams:
            continue
        for r, m in regions.items():
            for level, boots in (("window", boot_w), ("sequence", boot_s)):
                pt = metric(fams[x], "seed_mean_dev", np.flatnonzero(m)) - metric(fams[y], "seed_mean_dev", np.flatnonzero(m))
                bs = []
                for b in boots[:500]:
                    bb = b[m[b]]
                    bs.append(metric(fams[x], "seed_mean_dev", bb) - metric(fams[y], "seed_mean_dev", bb))
                prow.append({"contrast": f"{x}-{y}", "score": "seed_mean_dev", "region": r, "resample": level,
                             "auroc_diff": pt, "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5)})
        print(x, y, "paired done", flush=True)
    tag = a.labels + ("_excl_" + "_".join(a.exclude_kind) if a.exclude_kind else "")
    pd.DataFrame(rows).to_csv(IMO / f"{tag}_test_auroc.csv", index=False)
    pd.DataFrame(prow).to_csv(IMO / f"{tag}_test_paired.csv", index=False)
    pd.DataFrame(frow).to_csv(IMO / f"{tag}_test_fpr.csv", index=False)
    print(pd.DataFrame(rows).query("region == 'all'").round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["val", "test"])
    ap.add_argument("--labels", default="synthetic")
    ap.add_argument("--exclude-kind", nargs="*", default=[])
    a = ap.parse_args()
    val(a) if a.split == "val" else test(a)
