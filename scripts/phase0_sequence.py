"""Phase 0 per-sequence checks. Writes results/phase0/<seq>.json and <seq>.npz.

- lists streams/files with rates and shapes
- detects footstrikes (VectorNav) and kinematic touchdowns (joint FK)
- per-footstrike lag between accel spike and event-rate spike
- clock check: VectorNav vs the event camera's internal IMU (hardware-synced to events)

usage: python scripts/phase0_sequence.py <seq_dir> [<seq_dir> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cear_io import event_time_range, iter_events, load_cam_imu, load_imu, load_joints, parse_name  # noqa: E402
from footstrike import (detect_footstrikes, joint_impact_lag_ms, kinematic_touchdowns,  # noqa: E402
                        vertical_accel)

OUT = Path(__file__).resolve().parents[1] / "results" / "phase0"
WIN_MS = 100  # half window around each strike for lag analysis


def rate_hz(t_us):
    return float(1e6 / np.median(np.diff(t_us))) if len(t_us) > 1 else float("nan")


def xcorr_lag(a, b, max_lag):
    """Lag (samples) maximizing corr(a[t], b[t+lag]); positive => b lags a."""
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    lags = np.arange(-max_lag, max_lag + 1)
    n = len(a)
    c = [np.mean(a[max(0, -l):n - max(0, l)] * b[max(0, l):n - max(0, -l)]) for l in lags]
    return int(lags[int(np.argmax(c))]), float(np.max(c))


def main(d):
    d = Path(d)
    name = d.name
    meta = parse_name(name)
    t0, t1, res = event_time_range(d)
    # stream events: 1 ms rate histogram + totals (bounded memory for long sequences)
    edges = np.arange(t0, t1 + 1000, 1000)
    er = np.zeros(len(edges) - 1, np.int64)
    n_ev, n_on = 0, 0
    for ch in iter_events(d):
        er += np.histogram(ch["t"], edges)[0]
        n_ev += len(ch["t"])
        n_on += int(ch["p"].sum())
    er_t = edges[:-1] + 500
    imu = load_imu(d)
    jt = load_joints(d)
    cimu = load_cam_imu(d)

    info = {"seq": name, **meta,
            "files": sorted(p.name for p in d.iterdir()),
            "events": {"n": n_ev, "res": res, "t0": t0, "t1": t1,
                       "duration_s": (t1 - t0) / 1e6, "mean_rate_per_ms": n_ev / ((t1 - t0) / 1e3),
                       "polarity_frac_on": n_on / max(n_ev, 1)},
            "vectornav": {"n": int(len(imu["t"])), "rate_hz": rate_hz(imu["t"]), "cols": 13,
                          "duration_s": float((imu["t"][-1] - imu["t"][0]) / 1e6)},
            "joint": {"n": int(len(jt["t"])), "rate_hz": rate_hz(jt["t"]), "shape": list(jt["q"].shape),
                      "duration_s": float((jt["t"][-1] - jt["t"][0]) / 1e6),
                      "dt_ms_p01_p50_p99": np.percentile(np.diff(jt["t"]) / 1e3, [1, 50, 99]).tolist()},
            "cam_imu": None if cimu is None else {"n": int(len(cimu["t"])), "rate_hz": rate_hz(cimu["t"])}}
    # overlap of all three streams
    ov0 = max(t0, imu["t"][0], jt["t"][0])
    ov1 = min(t1, imu["t"][-1], jt["t"][-1])
    info["overlap_s"] = float(max(0, ov1 - ov0) / 1e6)

    # footstrikes (restricted to overlap)
    fs_t, tg, avh = detect_footstrikes(imu["t"], imu["acc"])
    fs_t = fs_t[(fs_t > ov0 + 2e5) & (fs_t < ov1 - 2e5)]
    info["n_footstrikes"] = int(len(fs_t))
    info["strikes_per_s"] = float(len(fs_t) / max(info["overlap_s"], 1e-9))

    # kinematic touchdowns, validation: nearest kinematic TD to each IMU strike
    td = kinematic_touchdowns(jt["t"], jt["q"])
    td_all = np.sort(np.concatenate(td))
    info["n_kin_touchdowns_per_leg"] = [int(len(x)) for x in td]
    if len(td_all) and len(fs_t):
        idx = np.clip(np.searchsorted(td_all, fs_t), 1, len(td_all) - 1)
        cand = np.stack([td_all[idx - 1], td_all[idx]], 1)
        near = cand[np.arange(len(fs_t)), np.argmin(np.abs(cand - fs_t[:, None]), 1)]
        dtd = (fs_t - near) / 1e3  # ms, positive = IMU strike after kinematic TD
        info["imu_minus_kinTD_ms"] = {"median": float(np.median(dtd)),
                                      "frac_within_30ms": float(np.mean(np.abs(dtd) < 30)),
                                      "iqr": np.percentile(dtd, [25, 75]).tolist()}
    else:
        dtd = np.array([])
    la, lv = joint_impact_lag_ms(fs_t, jt["t"], jt["q"])
    info["joint_vs_imu"] = {"joint_accel_peak_ms": la, "joint_vel_peak_ms": lv}

    # vertical accel on 1 ms grid
    av1 = np.interp(er_t, tg, avh)

    # per-strike lag: (a) time of event-rate max in [-20,+60] ms minus strike time,
    # (b) cross-correlation of event rate vs |accel| within +-WIN_MS
    lags_peak, lags_xc, xc_vals, snippets_er, snippets_av = [], [], [], [], []
    ker = np.ones(3) / 3
    for s in fs_t:
        i = int((s - er_t[0]) // 1000)
        if i - WIN_MS < 0 or i + WIN_MS >= len(er):
            continue
        e = np.convolve(er[i - WIN_MS:i + WIN_MS + 1].astype(float), ker, "same")
        a = av1[i - WIN_MS:i + WIN_MS + 1]
        snippets_er.append(e)
        snippets_av.append(a)
        seg = e[WIN_MS - 20:WIN_MS + 61]
        lags_peak.append(int(np.argmax(seg)) - 20)
        l, c = xcorr_lag(np.abs(a), e, 40)
        lags_xc.append(l)
        xc_vals.append(c)
    lags_peak, lags_xc = np.array(lags_peak), np.array(lags_xc)
    info["lag_ms"] = {
        "n": int(len(lags_peak)),
        "peak_mean": float(lags_peak.mean()), "peak_std": float(lags_peak.std()),
        "peak_mad": float(1.4826 * np.median(np.abs(lags_peak - np.median(lags_peak)))),
        "xcorr_mean": float(lags_xc.mean()), "xcorr_std": float(lags_xc.std()),
        "xcorr_mad": float(1.4826 * np.median(np.abs(lags_xc - np.median(lags_xc)))),
        "xcorr_median_corr": float(np.median(xc_vals)),
    }
    snippets_er, snippets_av = np.array(snippets_er), np.array(snippets_av)
    # strike-triggered average lag (robust to per-strike noise)
    if len(snippets_er):
        mean_e = snippets_er.mean(0)
        mean_a = np.abs(snippets_av).mean(0)
        info["lag_ms"]["triggered_avg_xcorr"] = xcorr_lag(mean_a, mean_e, 40)[0]
        info["lag_ms"]["triggered_avg_peak"] = int(np.argmax(mean_e[WIN_MS - 20:WIN_MS + 61])) - 20

    # clock check vs event camera internal IMU (on event clock by construction)
    if cimu is not None and len(cimu["t"]) > 100:
        tgc, avc = vertical_accel(cimu["t"], cimu["acc"] * G, fs=400.0)
        tgv, avv = vertical_accel(imu["t"], imu["acc"], fs=400.0)
        lo, hi = max(tgc[0], tgv[0]), min(tgc[-1], tgv[-1])
        grid = np.arange(lo, hi, 1000)  # 1 ms
        xa, xb = np.interp(grid, tgv, avv), np.interp(grid, tgc, avc)
        lag_global, c = xcorr_lag(xa, xb, 50)
        info["clock_check"] = {"vectornav_vs_camimu_global_lag_ms": lag_global, "corr": c}
        # per-strike jitter of camera-IMU peak relative to VectorNav strike
        jit = []
        for s in fs_t:
            k = int((s - grid[0]) // 1000)
            if 30 <= k < len(grid) - 30:
                jit.append(int(np.argmax(np.abs(xb[k - 30:k + 31]))) - 30)
        jit = np.array(jit)
        info["clock_check"].update({"per_strike_peak_lag_mean_ms": float(jit.mean()),
                                    "per_strike_peak_lag_std_ms": float(jit.std()),
                                    "per_strike_peak_lag_mad_ms":
                                        float(1.4826 * np.median(np.abs(jit - np.median(jit))))})
        cam_grid, cam_av = grid, xb
    else:
        cam_grid, cam_av = np.array([]), np.array([])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    # downsample heavy arrays for plotting
    np.savez_compressed(OUT / f"{name}.npz", fs_t=fs_t, tg=tg, avh=avh.astype(np.float32),
                        er_t=er_t, er=er.astype(np.int32), td_all=td_all, dtd=dtd,
                        snip_er=snippets_er.astype(np.float32), snip_av=snippets_av.astype(np.float32),
                        lags_peak=lags_peak, lags_xc=lags_xc,
                        jt_t=jt["t"], jt_q=jt["q"].astype(np.float32),
                        cam_grid=cam_grid, cam_av=cam_av.astype(np.float32))
    print(json.dumps({k: info[k] for k in ("seq", "overlap_s", "n_footstrikes", "lag_ms")}, indent=1))
    if "clock_check" in info:
        print(info["clock_check"])


if __name__ == "__main__":
    for d in sys.argv[1:]:
        try:
            main(d)
        except Exception as e:  # keep going over many sequences
            import traceback
            traceback.print_exc()
            print("FAILED", d, e)
