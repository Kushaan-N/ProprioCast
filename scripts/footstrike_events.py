"""Phase 5: what footstrikes do to the event stream, and can touchdown be detected from events alone?

Uses the per-sequence Phase 0 outputs (results/phase0/<seq>.npz: 1 ms event rate, IMU footstrikes,
kinematic touchdowns) plus the raw VectorNav gyro. Three analyses:

A. Event<->IMU timing check that does not use footstrikes: cross-correlation of 1 ms event rate with
   gyro angular speed (both smoothed 5 ms, high-passed at 1 s), lag searched over +-50 ms, refined by
   a parabola. Per sequence and per 30 s block (block spread = within-sequence timing jitter).
B. Strike-triggered event-rate response (normalised to the pre-strike baseline) by lighting and gait,
   triggered on IMU strikes and, independently of the IMU, on joint-kinematic touchdowns.
C. Touchdown detection from the event rate alone: robust z-score of the high-passed rate, peaks
   >= 120 ms apart; threshold chosen on training sequences (F1 vs IMU strikes, +-20 ms), scored on
   test and on excluded (blinking) sequences, against IMU strikes and against kinematic touchdowns
   (shifted by their median offset to IMU strikes, estimated on training sequences).

usage: python scripts/footstrike_events.py      -> results/phase5/footstrike_*.csv, figs
"""
import os
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import median_filter, uniform_filter1d  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cear_io import DATA_ROOT, load_imu, parse_name  # noqa: E402
from preprocess import CACHE, GAITS  # noqa: E402

P0 = ROOT / "results/phase0"
OUT = Path(os.environ.get("FS_OUT", ROOT / "results/phase5"))
W = 100  # +-ms around strikes
TOL = 20  # ms, detection tolerance


def smooth(x, n):
    return uniform_filter1d(x.astype(float), n, mode="nearest")


def hp(x, n=1000):
    return x - uniform_filter1d(x, n, mode="nearest")


def xcorr_lag(a, b, maxlag=50):
    """Lag (samples) maximising corr(a[t], b[t - lag]); positive = a lags b. Parabolic refinement."""
    a, b = (a - a.mean()) / (a.std() + 1e-12), (b - b.mean()) / (b.std() + 1e-12)
    lags = np.arange(-maxlag, maxlag + 1)
    c = np.array([np.mean(a[maxlag + L:len(a) - maxlag + L] * b[maxlag:len(b) - maxlag]) for L in lags])
    k = int(np.argmax(c))
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        off = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
    else:
        off = 0.0
    return lags[k] + off, c[k]


def merged_touchdowns(td_all, gap_us=40_000):
    """Merge per-leg kinematic touchdowns closer than gap (leg pairs landing together)."""
    if len(td_all) == 0:
        return td_all
    out, grp = [], [td_all[0]]
    for t in td_all[1:]:
        if t - grp[-1] < gap_us:
            grp.append(t)
        else:
            out.append(np.mean(grp))
            grp = [t]
    out.append(np.mean(grp))
    return np.array(out, np.int64)


def event_detect(er, k):
    """Candidate touchdowns from the 1 ms event rate: robust z of the high-passed, smoothed rate."""
    x = smooth(er, 5)
    base = median_filter(x, 301, mode="nearest")
    r = x / np.maximum(base, 1.0) - 1  # relative rate change
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9
    z = (r - np.median(r)) / mad
    pk, _ = find_peaks(z, height=k, distance=120)
    return pk, z


def match(det, ref, tol):
    """Greedy one-to-one matching within tol; returns tp, fp, fn, timing errors det - ref."""
    if len(det) == 0 or len(ref) == 0:
        return 0, len(det), len(ref), np.array([])
    used = np.zeros(len(ref), bool)
    errs = []
    for d in det:
        j = np.searchsorted(ref, d)
        best, bj = None, None
        for c in (j - 1, j):
            if 0 <= c < len(ref) and not used[c] and abs(ref[c] - d) <= tol:
                if best is None or abs(ref[c] - d) < best:
                    best, bj = abs(ref[c] - d), c
        if bj is not None:
            used[bj] = True
            errs.append(d - ref[bj])
    tp = len(errs)
    return tp, len(det) - tp, len(ref) - tp, np.array(errs)


def load_seq(name):
    z = np.load(P0 / f"{name}.npz")
    er_t, er = z["er_t"], z["er"].astype(float)
    fs = z["fs_t"]
    td = merged_touchdowns(np.sort(z["td_all"]))
    return er_t, er, fs, td


def gait_at(name, t_us):
    p = CACHE / name / "proprio.npz"
    if not p.exists():
        return np.full(len(t_us), -1)
    z = np.load(p)
    i = np.clip(np.searchsorted(z["t_bins"], t_us) - 1, 0, len(z["t_bins"]) - 1)
    ok = (t_us >= z["t_bins"][0]) & (t_us < z["t_bins"][-1] + 10_000)
    return np.where(ok, z["gait"][i], -1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figs").mkdir(exist_ok=True)
    split = json.load(open(ROOT / "configs/split.json"))
    role = {n: r for r in ("train", "val", "test", "excluded") for n in split[r]}
    names = sorted(role)

    # ---------------- A: gyro <-> event-rate timing (no footstrikes involved)
    rows_a = []
    data = {}
    for n in names:
        er_t, er, fs, td = load_seq(n)
        data[n] = (er_t, er, fs, td)
        imu = load_imu(DATA_ROOT / n)
        w = np.linalg.norm(imu["gyro"], axis=1)
        wg = np.interp(er_t, imu["t"], w)
        a, b = hp(smooth(er, 5)), hp(smooth(wg, 5))
        lag, c = xcorr_lag(a, b)
        blocks = []
        L = 30_000
        for s in range(0, len(a) - L, L):
            bl, bc = xcorr_lag(a[s:s + L], b[s:s + L])
            if bc > 0.2:
                blocks.append(bl)
        meta = parse_name(n)
        rows_a.append({"seq": n, "role": role[n], "light": meta["light"], "gait_name": meta["gait"],
                       "event_lag_vs_gyro_ms": lag, "xcorr": c, "n_blocks": len(blocks),
                       "block_lag_median_ms": float(np.median(blocks)) if blocks else np.nan,
                       "block_lag_sd_ms": float(np.std(blocks)) if len(blocks) > 1 else np.nan})
    A = pd.DataFrame(rows_a)
    A.to_csv(OUT / "footstrike_sync_gyro.csv", index=False)
    good = A[A.xcorr > 0.3]
    print("A. event lag vs gyro speed (ms), sequences with corr > 0.3:")
    print(good.groupby("light")[["event_lag_vs_gyro_ms", "block_lag_sd_ms", "xcorr"]].describe().round(2)
          .loc[:, (slice(None), ["count", "50%", "25%", "75%"])].to_string())

    # ---------------- B: triggered responses
    trig = {"imu": [], "kin": []}
    rows_b = []
    for n in names:
        er_t, er, fs, td = data[n]
        x = smooth(er, 3)
        light = parse_name(n)["light"]
        for kind, ev in (("imu", fs), ("kin", td)):
            idx = np.searchsorted(er_t, ev)
            idx = idx[(idx > W + 50) & (idx < len(x) - W - 1)]
            if len(idx) == 0:
                continue
            g = gait_at(n, er_t[idx])
            snip = np.stack([x[i - W:i + W + 1] for i in idx])
            base = snip[:, :W - 40].mean(1, keepdims=True)  # -100..-40 ms
            snip = snip / np.maximum(base, 1.0)
            for s, gg in zip(snip, g):
                trig[kind].append((light, GAITS[gg] if gg >= 0 else "na", s))
    t_ms = np.arange(-W, W + 1)
    for kind in ("imu", "kin"):
        df = pd.DataFrame([(l, g) for l, g, _ in trig[kind]], columns=["light", "gait"])
        S = np.stack([s for *_, s in trig[kind]])
        for by in ("light", "gait"):
            for key, m in df.groupby(by).groups.items():
                m = np.array(list(m))
                if len(m) < 50:
                    continue
                mean = S[m].mean(0)
                seg = mean[W - 20:W + 61]
                pk = int(np.argmax(seg)) - 20
                rng = np.random.default_rng(0)
                bs = [int(np.argmax(S[rng.choice(m, len(m))].mean(0)[W - 20:W + 61])) - 20 for _ in range(300)]
                rows_b.append({"trigger": kind, "by": by, "key": key, "n_strikes": len(m),
                               "peak_latency_ms": pk, "latency_ci_lo": np.percentile(bs, 2.5),
                               "latency_ci_hi": np.percentile(bs, 97.5),
                               "peak_rel_rate": float(mean[W + pk]), "baseline_rel_rate": float(mean[:W - 40].mean())})
    B = pd.DataFrame(rows_b)
    B.to_csv(OUT / "footstrike_response.csv", index=False)
    print("\nB. strike-triggered event rate (relative to -100..-40 ms baseline):")
    print(B.round(3).to_string())

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for row, kind in enumerate(("imu", "kin")):
        df = pd.DataFrame([(l, g) for l, g, _ in trig[kind]], columns=["light", "gait"])
        S = np.stack([s for *_, s in trig[kind]])
        for col, by in enumerate(("light", "gait")):
            ax = axs[row, col]
            for key, m in df.groupby(by).groups.items():
                m = np.array(list(m))
                if len(m) < 50:
                    continue
                mu, se = S[m].mean(0), S[m].std(0) / np.sqrt(len(m))
                ax.plot(t_ms, mu, label=f"{key} (n={len(m)})")
                ax.fill_between(t_ms, mu - se, mu + se, alpha=0.2)
            ax.axvline(0, color="k", lw=0.8)
            ax.set_title(f"trigger: {'IMU footstrike' if kind == 'imu' else 'kinematic touchdown (no IMU)'}; by {by}")
            ax.set_ylabel("event rate / pre-strike baseline")
            ax.legend(fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel("time from trigger (ms)")
    fig.tight_layout()
    fig.savefig(OUT / "figs/footstrike_triggered_event_rate.png", dpi=120)

    # ---------------- C: touchdown detection from events alone
    # offset of kinematic TD vs IMU strike, from training sequences
    offs = []
    for n in split["train"]:
        er_t, er, fs, td = data[n]
        if len(td) and len(fs):
            j = np.clip(np.searchsorted(td, fs), 1, len(td) - 1)
            near = np.where(np.abs(td[j - 1] - fs) < np.abs(td[j] - fs), td[j - 1], td[j])
            d = (fs - near) / 1e3
            offs += list(d[np.abs(d) < 80])
    kin_off = float(np.median(offs))
    print(f"\nC. median IMU strike - kinematic TD offset (train): {kin_off:.1f} ms")

    def score(seqs, k):
        tot = {"imu": [0, 0, 0, []], "kin": [0, 0, 0, []]}
        for n in seqs:
            er_t, er, fs, td = data[n]
            pk, _ = event_detect(er, k)
            det = er_t[pk] / 1e3  # ms
            for kind, ref in (("imu", fs / 1e3), ("kin", td / 1e3 + kin_off)):
                lo, hi = er_t[0] / 1e3 + 300, er_t[-1] / 1e3 - 300
                ref = np.sort(ref[(ref > lo) & (ref < hi)])
                dd = det[(det > lo) & (det < hi)]
                tp, fp, fn, e = match(dd, ref, TOL)
                t = tot[kind]
                t[0] += tp
                t[1] += fp
                t[2] += fn
                t[3] += list(e)
        res = {}
        for kind, (tp, fp, fn, e) in tot.items():
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            res[kind] = (p, r, 2 * p * r / max(p + r, 1e-9), np.median(e) if e else np.nan,
                         np.percentile(np.abs(e), 75) if e else np.nan, tp + fn)
        return res

    ks = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2, 2.5, 3, 4]
    f1s = [score(split["train"], k)["imu"][2] for k in ks]
    k_best = ks[int(np.argmax(f1s))]
    print("train F1 by threshold:", dict(zip(ks, np.round(f1s, 3))), "-> k =", k_best)
    rows_c = []
    groups = {"train": split["train"], "test": split["test"]}
    for light in ("well-lit", "hdr"):
        groups[f"test {light}"] = [n for n in split["test"] if parse_name(n)["light"] == light]
    groups["blinking (excluded)"] = [n for n in split["excluded"] if parse_name(n)["light"] == "blinking"]
    groups["backflip (excluded)"] = [n for n in split["excluded"] if parse_name(n)["gait"] == "backflip"]
    for g, seqs in groups.items():
        if not seqs:
            continue
        res = score(seqs, k_best)
        for kind, (p, r, f1, med, q75, nref) in res.items():
            rows_c.append({"set": g, "reference": "IMU strikes" if kind == "imu" else "kinematic TD (shifted)",
                           "precision": p, "recall": r, "f1": f1, "median_err_ms": med, "abs_err_p75_ms": q75,
                           "n_reference": nref, "k": k_best})
    C = pd.DataFrame(rows_c)
    C.to_csv(OUT / "footstrike_event_detection.csv", index=False)
    print(C.round(3).to_string())


if __name__ == "__main__":
    main()
