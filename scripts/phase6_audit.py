"""Phase 6 audit: numeric checks behind results/phase6/audit.md (CPU only).

Writes results/phase6/audit/*.csv|json:
  split_check.json             environments per split, overlap, normalization recomputed from train only
  shuffle_check.csv            run E partner offsets and footstrike-phase alignment (test + one train set)
  footstrike_vs_kinematic.csv  IMU strikes vs joint-kinematic touchdowns, per test sequence
  contrasts_kinematic_near.csv paired contrasts with "near" defined from kinematic touchdowns (circularity check)
  contrasts_cluster_levels.csv the same contrasts resampled by window, by sequence and by environment
  leave_one_env_out.csv        contrasts with each test environment dropped in turn
  fairness.csv                 per run: params, conditioning params, steps, logged final step, tau
  home2_stats.csv              per test sequence descriptors (lighting, strikes, gait, event rate, depth, response)

usage: python scripts/phase6_audit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import RUNS, boot_contrast, load  # noqa: E402
from cear_io import parse_name  # noqa: E402
from data import IN_BINS, EventWindows, Seq, compute_norm, load_norm  # noqa: E402
from footstrike import signed_time_to_nearest  # noqa: E402
from footstrike_events import P0, match, merged_touchdowns  # noqa: E402
from preprocess import GAITS  # noqa: E402
from train import CACHE  # noqa: E402

OUT = ROOT / "results/phase6/audit"
SPLIT = json.load(open(ROOT / "configs/split.json"))
PAIRS = [("B", "A"), ("C", "B"), ("C", "A"), ("D", "C"), ("E", "A"), ("C", "E")]


def env_of(name):
    return name.split("_")[0]


def split_check():
    envs = {k: sorted({env_of(n) for n in SPLIT[k]}) for k in ("train", "val", "test", "excluded")}
    inter = {f"{a}&{b}": sorted(set(envs[a]) & set(envs[b]))
             for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    seqs = {k: set(SPLIT[k]) for k in ("train", "val", "test", "excluded")}
    seq_inter = {f"{a}&{b}": sorted(seqs[a] & seqs[b]) for a in seqs for b in seqs if a < b}
    stored = load_norm(CACHE / "norm_split.json")
    fresh = compute_norm([Seq(CACHE / n) for n in SPLIT["train"]])
    with_val = compute_norm([Seq(CACHE / n) for n in SPLIT["train"] + SPLIT["val"]])
    diff = {k: float(max(np.abs(stored[k][0] - fresh[k][0]).max(), np.abs(stored[k][1] - fresh[k][1]).max()))
            for k in stored}
    diff_val = {k: float(max(np.abs(stored[k][0] - with_val[k][0]).max(), np.abs(stored[k][1] - with_val[k][1]).max()))
                for k in stored}
    run_norm_equal = {}
    for r in sorted(RUNS.glob("[A-E]*_s[0-2]")):
        if (r / "norm.json").exists():
            n = load_norm(r / "norm.json")
            run_norm_equal[r.name] = all(np.allclose(n[k][0], stored[k][0]) and np.allclose(n[k][1], stored[k][1])
                                         for k in n)
    res = {"environments": envs, "environment_overlap": inter, "sequence_overlap": seq_inter,
           "norm_max_abs_diff_vs_train_only_recompute": diff,
           "norm_max_abs_diff_vs_train_plus_val": diff_val,
           "runs_with_norm_equal_to_norm_split": int(sum(run_norm_equal.values())),
           "runs_checked": len(run_norm_equal),
           "runs_with_different_norm": [k for k, v in run_norm_equal.items() if not v]}
    json.dump(res, open(OUT / "split_check.json", "w"), indent=1)
    print("split", json.dumps(inter), diff, flush=True)


def shuffle_check():
    norm = load_norm(CACHE / "norm_split.json")
    rows = []
    for setname, names, seed, stride in (("test", SPLIT["test"], 2000, 5), ("train seed 0", SPLIT["train"], 0, 1)):
        ds = EventWindows(CACHE, names, norm, "shuf", stride=stride, seed=seed)
        st = ds.idx[:, 1]
        off = np.abs(ds.partner - st)
        # footstrike phase at the end of the conditioning period: time since the last strike (s)
        ph_w, ph_p, per = [], [], []
        for si, s in enumerate(ds.seqs):
            m = ds.idx[:, 0] == si
            z = np.load(CACHE / s.root.name / "proprio.npz")
            tb, strikes = z["t_bins"], np.sort(z["strikes"])
            if len(strikes) > 3:
                per.append(np.median(np.diff(strikes)) / 1e3)

            def since(b):
                t = tb[np.clip(b, 0, len(tb) - 1)] + 10_000
                j = np.searchsorted(strikes, t) - 1
                return np.where(j >= 0, (t - strikes[np.clip(j, 0, None)]) / 1e3, np.nan)
            ph_w.append(since(st[m] + IN_BINS - 1))
            ph_p.append(since(ds.partner[m] + IN_BINS - 1))
        ph_w, ph_p = np.concatenate(ph_w), np.concatenate(ph_p)
        ok = np.isfinite(ph_w) & np.isfinite(ph_p) & (ph_w < 500) & (ph_p < 500)
        rows.append({"set": setname, "n_windows": len(ds), "offset_bins_min": int(off.min()),
                     "offset_bins_median": float(np.median(off)), "frac_offset_lt_100_bins": float((off < 100).mean()),
                     "frac_offset_lt_50_bins": float((off < 50).mean()),
                     "median_strike_interval_ms": float(np.median(per)),
                     "corr_time_since_strike_window_vs_partner": float(np.corrcoef(ph_w[ok], ph_p[ok])[0, 1]),
                     "frac_same_phase_within_10ms": float((np.abs(ph_w[ok] - ph_p[ok]) < 10).mean()),
                     "frac_same_phase_within_10ms_if_independent": float(
                         (np.abs(ph_w[ok] - np.random.default_rng(0).permutation(ph_p[ok])) < 10).mean())})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "shuffle_check.csv", index=False)


def kin_offset_us():
    offs = []
    for n in SPLIT["train"]:
        z = np.load(P0 / f"{n}.npz")
        fs, td = z["fs_t"], merged_touchdowns(np.sort(z["td_all"]))
        if len(td) > 2 and len(fs):
            j = np.clip(np.searchsorted(td, fs), 1, len(td) - 1)
            near = np.where(np.abs(td[j - 1] - fs) < np.abs(td[j] - fs), td[j - 1], td[j])
            d = fs - near
            offs += list(d[np.abs(d) < 80_000])
    return float(np.median(offs))


def footstrike_vs_kinematic(off):
    rows = []
    for n in SPLIT["val"] + SPLIT["test"]:
        z = np.load(P0 / f"{n}.npz")
        fs = np.sort(z["fs_t"]).astype(float)
        td = merged_touchdowns(np.sort(z["td_all"])).astype(float) + off
        lo, hi = max(fs.min(), td.min()), min(fs.max(), td.max())
        fs, td = fs[(fs >= lo) & (fs <= hi)], td[(td >= lo) & (td <= hi)]
        for tol_ms in (20, 40):
            tp, fp, fn, e = match(td, fs, tol_ms * 1e3)
            rows.append({"seq": n, "env": env_of(n), "light": parse_name(n)["light"], "tol_ms": tol_ms,
                         "n_imu_strikes": len(fs), "n_kin_touchdowns": len(td),
                         "recall_of_imu_strikes": tp / max(tp + fn, 1), "precision_of_imu_strikes": tp / max(tp + fp, 1),
                         "median_abs_err_ms": float(np.median(np.abs(e)) / 1e3) if len(e) else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "footstrike_vs_kinematic.csv", index=False)
    print(df.groupby("tol_ms")[["recall_of_imu_strikes", "precision_of_imu_strikes"]].mean(), flush=True)


def load_family(suffix):
    data, names = {}, None
    for r in "ABCDE":
        ds = sorted(d for d in RUNS.glob(f"{r}{suffix}_s[0-9]") if (d / "eval_test.npz").exists())
        if ds:
            out = [load(d) for d in ds]
            data[r] = [o[0] for o in out]
            names = out[0][1]
    return data, list(names)


def seed_avg(data, name, col):
    return pd.concat([df[col] for df in data[name]], axis=1).mean(axis=1)


def kin_dt_per_bin(base, names, off):
    dt = np.full(len(base), np.nan)
    for si, n in enumerate(names):
        m = (base.seq == si).values
        tb = np.load(CACHE / n / "proprio.npz")["t_bins"]
        z = np.load(P0 / f"{n}.npz")
        td = merged_touchdowns(np.sort(z["td_all"])).astype(float) + off
        b = (base.loc[m, "start"] + IN_BINS + base.loc[m, "h"] - 1).values
        dt[m] = signed_time_to_nearest(tb[b] + 5_000, td)
    return dt


def contrasts(off):
    rows, crow, lrow = [], [], []
    for suffix, fam in (("", "small"), ("L", "large")):
        data, names = load_family(suffix)
        df0 = data["A"][0]
        base = df0[["win", "seq", "start", "h", "near"]].copy()
        env = np.array([env_of(n) for n in names])[base.seq.values]
        base["env"] = env
        kdt = kin_dt_per_bin(base, names, off)
        base["near_kin"] = (kdt >= 0) & (kdt < 0.03)
        print(fam, "near(IMU) frac", base.near.mean(), "near(kin) frac", base.near_kin.mean(),
              "overlap", (base.near & base.near_kin).sum() / max(base.near.sum(), 1), flush=True)
        for x, y in PAIRS:
            if x not in data or y not in data:
                continue
            for metric, sign in (("nll", -1), ("mse", -1)):
                d = base.copy()
                d["diff"] = sign * (seed_avg(data, x, metric) - seed_avg(data, y, metric)).values
                d["ref"] = seed_avg(data, y, metric).values
                lab = f"{x}{suffix}-{y}{suffix}"
                for near_def in ("imu", "kinematic"):
                    dd = d.assign(near=d.near if near_def == "imu" else d.near_kin)
                    st = boot_contrast(dd)
                    for region, (pt, lo, hi) in st.items():
                        rows.append({"family": fam, "contrast": lab, "metric": metric, "near_def": near_def,
                                     "region": region, "estimate": pt, "ci_lo": lo, "ci_hi": hi,
                                     "near_frac": float(dd.near.mean())})
                for level in ("window", "sequence", "environment"):
                    key = {"window": d.win, "sequence": d.seq, "environment": pd.factorize(d.env)[0]}[level]
                    st = boot_contrast(d.assign(win=key))
                    for region, (pt, lo, hi) in st.items():
                        crow.append({"family": fam, "contrast": lab, "metric": metric, "resample": level,
                                     "n_clusters": int(pd.Series(key).nunique()), "region": region,
                                     "estimate": pt, "ci_lo": lo, "ci_hi": hi})
                for e in sorted(set(env)):
                    st = boot_contrast(d[d.env != e], n=200)
                    for region in ("rel_near", "rel_else", "near-else"):
                        pt, lo, hi = st[region]
                        lrow.append({"family": fam, "contrast": lab, "metric": metric, "dropped_env": e,
                                     "region": region, "estimate": pt, "ci_lo": lo, "ci_hi": hi})
                print(lab, metric, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "contrasts_kinematic_near.csv", index=False)
    pd.DataFrame(crow).to_csv(OUT / "contrasts_cluster_levels.csv", index=False)
    pd.DataFrame(lrow).to_csv(OUT / "leave_one_env_out.csv", index=False)


def fairness():
    rows = []
    for r in sorted(RUNS.glob("[A-E]*_s[0-9]")):
        if not (r / "summary.json").exists():
            continue
        s, c = json.load(open(r / "summary.json")), json.load(open(r / "config.json"))
        last = np.nan
        if (r / "log.csv").exists():
            lg = pd.read_csv(r / "log.csv")
            last = int(lg["step"].max()) if "step" in lg else np.nan
        rows.append({"run": r.name, "cond": c["cond"], "cond_format": c.get("cond_format", "flat"),
                     "model": json.dumps(c.get("model")), "steps_cfg": c["steps"], "last_logged_step": last,
                     "batch": c["batch"], "lr": c["lr"], "params": s.get("params"),
                     "cond_params": s.get("film_params"), "tau": s.get("tau"),
                     "checkpoint": "final step (no early stopping)"})
    pd.DataFrame(rows).to_csv(OUT / "fairness.csv", index=False)


def home2_stats():
    from PIL import Image
    rows = []
    for n in SPLIT["test"]:
        z = np.load(CACHE / n / "proprio.npz")
        ev = np.load(CACHE / n / "events.npy", mmap_mode="r")
        T = ev.shape[0]
        rate = np.concatenate([np.asarray(ev[i:i + 2000], np.float32).reshape(-1, 2 * 120 * 160).sum(1)
                               for i in range(0, T, 2000)])
        act = np.concatenate([(np.asarray(ev[i:i + 2000]) > 0).reshape(-1, 2 * 120 * 160).mean(1)
                              for i in range(0, T, 4000)])
        # strike-triggered event rate (bins of 10 ms): peak in [0, +30) ms over baseline [-150, -100) ms
        sb = np.clip(np.searchsorted(z["t_bins"], z["strikes"]) - 1, 0, T - 1)
        sb = sb[(sb > 20) & (sb < T - 20)]
        trig = np.stack([rate[b - 15:b + 15] for b in sb]).mean(0) if len(sb) else np.full(30, np.nan)
        g = z["gait"]
        dvals = []
        for f in sorted(Path("/scratch4/workspace/knaskar_umass_edu-proprio/raw", n, "depth_event").glob("*.png"))[::20]:
            a = np.asarray(Image.open(f), float)
            v = a[a > 0]
            if v.size:
                dvals.append(np.median(v) / 1e3)
        r = {"seq": n, "env": env_of(n), "light": parse_name(n)["light"], "gaits": parse_name(n)["gait"],
             "duration_s": T / 100, "n_strikes": int(len(z["strikes"])), "strikes_per_s": len(z["strikes"]) / (T / 100),
             "events_per_bin_mean": float(rate.mean()), "events_per_bin_cv": float(rate.std() / rate.mean()),
             "active_pixel_frac": float(act.mean()),
             "median_scene_depth_m": float(np.median(dvals)) if dvals else np.nan,
             "near_bin_frac": float(((z["strike_dt"] >= 0) & (z["strike_dt"] < 0.03)).mean()),
             "strike_response_peak_over_baseline": float(trig[15:18].max() / trig[0:5].mean())}
        for gi, gn in enumerate(GAITS):
            r[f"frac_{gn}"] = float((g == gi).mean())
        rows.append(r)
        print(n, "stats done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "home2_stats.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["split", "shuffle", "kin", "contrasts", "fair", "home2"]
    off = kin_offset_us()
    print("kinematic touchdown offset (IMU strike - kin TD), us:", off, flush=True)
    json.dump({"kin_offset_us": off}, open(OUT / "kin_offset.json", "w"))
    if "split" in what:
        split_check()
    if "shuffle" in what:
        shuffle_check()
    if "kin" in what:
        footstrike_vs_kinematic(off)
    if "fair" in what:
        fairness()
    if "home2" in what:
        home2_stats()
    if "contrasts" in what:
        contrasts(off)


if __name__ == "__main__":
    main()
