"""Phase 6 fix for weakness 1 (footstrike definition, 4 test environments). CPU only.

consensus : on test, "near" = 0-30 ms after a CONSENSUS footstrike (an IMU strike with a joint-kinematic touchdown,
            offset-corrected as in scripts/phase6_audit.py, within 20 ms). Bins near only one definition are
            dropped, so "elsewhere" is far from strikes under both. Paired contrasts with the Phase 4 bootstrap,
            resampling whole sequences and environments.
excluded  : the existing checkpoints evaluated on the 26 never-used sequences (src/p6_eval_excluded.py):
            16 backflips in 8 unseen environments and 10 blinking-light sequences. Contrasts per subset with IMU,
            kinematic and consensus "near", resampling sequences and environments; per backflip environment.
Outputs: results/phase6/footstrike_robust/consensus_test.csv, excluded_contrasts.csv, excluded_per_env.csv,
         consensus_counts.csv

usage: python scripts/p6_footstrike_robust.py consensus|excluded
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import NEAR, RUNS, boot_contrast  # noqa: E402
from footstrike import signed_time_to_nearest  # noqa: E402
from footstrike_events import P0, merged_touchdowns  # noqa: E402
from phase6_audit import SPLIT, env_of, kin_offset_us  # noqa: E402
from data import IN_BINS  # noqa: E402
from train import CACHE  # noqa: E402

OUT = ROOT / "results/phase6/footstrike_robust"
PAIRS = [("B", "A"), ("C", "B"), ("C", "A"), ("E", "A"), ("C", "E"), ("B", "E")]
TOL = 20_000


def load_eval(path):
    z = np.load(path)
    ti = int(z["tau_idx"])
    df = pd.DataFrame({"seq": z["seq"].ravel(), "start": z["start"].ravel(), "h": z["h"].ravel(),
                       "dt": z["strike_dt"].ravel(), "nll": z["nll"].ravel(), "mse": z["mse"].ravel(),
                       "iou": (z["inter"][..., ti] / np.maximum(z["union"][..., ti], 1)).ravel()})
    df["win"] = df["seq"] * 10_000_000 + df["start"]
    return df, list(z["seq_names"])


def family(suffix, fname):
    data, names = {}, None
    for r in "ABCE":
        ds = sorted(d for d in RUNS.glob(f"{r}{suffix}_s[0-9]") if (d / fname).exists())
        if len(ds) == 3:
            out = [load_eval(d / fname) for d in ds]
            data[r], names = [o[0] for o in out], out[0][1]
    return data, names


def strike_defs(base, names, off):
    """Per bin: signed time (s) to nearest IMU strike, kinematic touchdown and consensus strike."""
    res = {k: np.full(len(base), np.nan) for k in ("imu", "kin", "cons")}
    counts = []
    for si, n in enumerate(names):
        m = (base.seq == si).values
        if not m.any():
            continue
        tb = np.load(CACHE / n / "proprio.npz")["t_bins"]
        z = np.load(P0 / f"{n}.npz")
        fs = np.sort(z["fs_t"]).astype(float)
        td = merged_touchdowns(np.sort(z["td_all"])).astype(float) + off
        if len(td):
            j = np.clip(np.searchsorted(td, fs), 1, max(len(td) - 1, 1))
            dmin = np.minimum(np.abs(td[np.clip(j - 1, 0, len(td) - 1)] - fs), np.abs(td[np.clip(j, 0, len(td) - 1)] - fs))
            cons = fs[dmin <= TOL]
        else:
            cons = fs[:0]
        b = (base.loc[m, "start"] + IN_BINS + base.loc[m, "h"] - 1).values
        tq = tb[b] + 5_000
        for k, ev in (("imu", fs), ("kin", td), ("cons", cons)):
            res[k][m] = signed_time_to_nearest(tq, ev) if len(ev) else np.nan
        counts.append({"seq": n, "n_imu": len(fs), "n_kin": len(td), "n_consensus": len(cons),
                       "consensus_frac_of_imu": len(cons) / max(len(fs), 1)})
    return res, counts


def seed_avg(data, r, col):
    return pd.concat([d[col] for d in data[r]], axis=1).mean(axis=1).values


def contrast_rows(base, data, label_extra, levels=("sequence", "environment")):
    rows = []
    near_sets = {
        "imu": (base.d_imu >= NEAR[0]) & (base.d_imu < NEAR[1]),
        "kinematic": (base.d_kin >= NEAR[0]) & (base.d_kin < NEAR[1]),
        "consensus": (base.d_cons >= NEAR[0]) & (base.d_cons < NEAR[1]),
    }
    either = near_sets["imu"] | near_sets["kinematic"]
    for x, y in PAIRS:
        if x not in data or y not in data:
            continue
        for metric in ("nll", "mse"):
            d = base[["win", "seq", "env"]].copy()
            d["diff"] = -(seed_avg(data, x, metric) - seed_avg(data, y, metric))
            d["ref"] = seed_avg(data, y, metric)
            for ndef, nr in near_sets.items():
                keep = np.ones(len(d), bool) if ndef != "consensus" else (nr | ~either).values
                dd = d[keep].assign(near=nr[keep].values)
                for level in levels:
                    key = dd.seq if level == "sequence" else pd.factorize(dd.env)[0]
                    if pd.Series(key).nunique() < 2:
                        continue
                    st = boot_contrast(dd.assign(win=key), n=1000)
                    for region, (pt, lo, hi) in st.items():
                        rows.append({**label_extra, "contrast": f"{x}-{y}", "metric": metric, "near_def": ndef,
                                     "resample": level, "n_clusters": int(pd.Series(key).nunique()),
                                     "near_frac": float(dd.near.mean()), "region": region,
                                     "estimate": pt, "ci_lo": lo, "ci_hi": hi})
    return rows


def prep(data, names, off):
    df0 = data["A"][0]
    base = df0[["win", "seq", "start", "h"]].copy()
    base["env"] = np.array([env_of(n) for n in names])[base.seq.values]
    sd, counts = strike_defs(base, names, off)
    base["d_imu"], base["d_kin"], base["d_cons"] = sd["imu"], sd["kin"], sd["cons"]
    return base, counts


def consensus():
    off = kin_offset_us()
    rows, allc = [], []
    for suffix, fam in (("", "small"), ("L", "large")):
        data, names = family(suffix, "eval_test.npz")
        base, counts = prep(data, names, off)
        allc += [{**c, "family": fam} for c in counts]
        rows += contrast_rows(base, {f"{k}": v for k, v in data.items()}, {"family": fam, "set": "test"})
        print(fam, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "consensus_test.csv", index=False)
    pd.DataFrame(allc).query("family == 'small'").to_csv(OUT / "consensus_counts.csv", index=False)


def excluded():
    off = kin_offset_us()
    rows, erows = [], []
    for suffix, fam in (("", "small"), ("L", "large")):
        data, names = family(suffix, "eval_excluded.npz")
        if not data:
            print("no excluded evals for", fam)
            continue
        base, counts = prep(data, names, off)
        subset = np.array(["backflip" if "backflip" in n else "blinking" for n in names])[base.seq.values]
        for sub in ("backflip", "blinking"):
            m = subset == sub
            rows += contrast_rows(base[m].reset_index(drop=True), {k: [d[m].reset_index(drop=True) for d in v]
                                  for k, v in data.items()}, {"family": fam, "set": sub})
            if sub == "backflip":
                for e in sorted(set(base.env[m])):
                    me = m & (base.env.values == e)
                    for x, y in PAIRS:
                        if x not in data or y not in data:
                            continue
                        d = base[me][["win", "seq"]].copy()
                        d["diff"] = -(seed_avg(data, x, "nll")[me] - seed_avg(data, y, "nll")[me])
                        d["ref"] = seed_avg(data, y, "nll")[me]
                        d["near"] = ((base.d_imu[me] >= NEAR[0]) & (base.d_imu[me] < NEAR[1])).values
                        st = boot_contrast(d, n=500)
                        for region in ("all", "rel_near", "rel_else", "near-else"):
                            pt, lo, hi = st[region]
                            erows.append({"family": fam, "env": e, "contrast": f"{x}-{y}", "metric": "nll",
                                          "resample": "window", "region": region, "estimate": pt, "ci_lo": lo,
                                          "ci_hi": hi})
        print(fam, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "excluded_contrasts.csv", index=False)
    pd.DataFrame(erows).to_csv(OUT / "excluded_per_env.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"consensus": consensus, "excluded": excluded}[sys.argv[1]]()
