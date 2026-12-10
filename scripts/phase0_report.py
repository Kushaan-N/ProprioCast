"""Phase 0 figures + summary table from results/phase0/*.json|npz (no raw data needed).

usage: python scripts/phase0_report.py [seq_for_detail_plots ...]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from footstrike import leg_fk_sagittal  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results" / "phase0"
FIG = R / "figs"
WIN = 100


def xcorr_lag(a, b, max_lag):
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    n = len(a)
    lags = np.arange(-max_lag, max_lag + 1)
    c = [np.mean(a[max(0, -l):n - max(0, l)] * b[max(0, l):n - max(0, -l)]) for l in lags]
    return int(lags[int(np.argmax(c))])


def block_lags(z, block_s=10):
    """Triggered-average lag in consecutive blocks of strikes (sync drift check)."""
    fs_t = z["fs_t"]
    n = len(z["snip_er"])
    if n == 0:
        return np.array([]), np.array([])
    t = fs_t[:n]
    blocks = ((t - t[0]) // int(block_s * 1e6)).astype(int)
    out_t, out_l = [], []
    for b in np.unique(blocks):
        m = blocks == b
        if m.sum() < 8:
            continue
        out_t.append((t[m].mean() - t[0]) / 1e6)
        out_l.append(xcorr_lag(np.abs(z["snip_av"][m]).mean(0), z["snip_er"][m].mean(0), 40))
    return np.array(out_t), np.array(out_l)


def narrow_peak(z, half=15, block_s=10, min_n=15):
    """Triggered-average event-rate peak within +-half ms of the IMU strike.

    The |accel| average has a second impact ~20 ms after the first (other leg pair), which
    makes a wide cross-correlation ambiguous; the event-rate jump at the first impact is
    sharp, so its argmax in a narrow window is the cleaner lag estimate.
    Returns (lag_ms, modulation_depth, block_mean, block_sd, n_blocks).
    """
    e = z["snip_er"]
    if len(e) == 0:
        return (np.nan,) * 5
    m = e.mean(0)
    pk = int(np.argmax(m[WIN - half:WIN + half + 1])) - half
    depth = float(m[WIN - half:WIN + half + 1].max() / np.median(m[:50]))
    t = z["fs_t"][:len(e)]
    blocks = ((t - t[0]) // int(block_s * 1e6)).astype(int)
    bl = [int(np.argmax(e[blocks == b].mean(0)[WIN - half:WIN + half + 1])) - half
          for b in np.unique(blocks) if (blocks == b).sum() >= min_n]
    bl = np.array(bl, float)
    return pk, depth, float(bl.mean()) if len(bl) else np.nan, float(bl.std()) if len(bl) else np.nan, len(bl)


def bootstrap_lag(z, nboot=200, k=20, seed=0):
    """Spread of triggered-average lag estimated from random groups of k strikes."""
    rng = np.random.default_rng(seed)
    n = len(z["snip_er"])
    if n < k:
        return np.nan
    ls = []
    for _ in range(nboot):
        i = rng.choice(n, k, replace=False)
        ls.append(xcorr_lag(np.abs(z["snip_av"][i]).mean(0), z["snip_er"][i].mean(0), 40))
    return float(np.std(ls))


def detail_plots(seq):
    z = np.load(R / f"{seq}.npz")
    info = json.loads((R / f"{seq}.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = z["er_t"][0]
    # --- 1. detector over a 4 s window
    mid = z["fs_t"][len(z["fs_t"]) // 2]
    a, b = mid - 2e6, mid + 2e6
    fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    m = (z["tg"] > a) & (z["tg"] < b)
    ax[0].plot((z["tg"][m] - a) / 1e3, z["avh"][m], lw=0.8, color="k")
    for s in z["fs_t"][(z["fs_t"] > a) & (z["fs_t"] < b)]:
        for x in ax:
            x.axvline((s - a) / 1e3, color="tab:red", lw=0.8, alpha=0.6)
    ax[0].set_ylabel("vert. accel HP (m/s²)")
    ax[0].set_title(f"{seq}: IMU footstrikes (red) vs kinematic touchdowns (blue ticks)")
    mj = (z["jt_t"] > a) & (z["jt_t"] < b)
    fx = leg_fk_sagittal(z["jt_q"][mj])[..., 0]
    for leg, nm in enumerate(["FR", "FL", "HR", "HL"]):
        ax[1].plot((z["jt_t"][mj] - a) / 1e3, fx[:, leg], label=nm, lw=1)
    td = z["td_all"][(z["td_all"] > a) & (z["td_all"] < b)]
    ax[1].plot((td - a) / 1e3, np.full(len(td), ax[1].get_ylim()[1]), "v", color="tab:blue")
    ax[1].set_ylabel("foot x in body (m)")
    ax[1].legend(ncol=4, fontsize=8)
    me = (z["er_t"] > a) & (z["er_t"] < b)
    ax[2].plot((z["er_t"][me] - a) / 1e3, z["er"][me], lw=0.6, color="tab:green")
    ax[2].set_ylabel("events / ms")
    ax[2].set_xlabel("time (ms)")
    fig.tight_layout()
    fig.savefig(FIG / f"{seq}_detector.png", dpi=110)
    plt.close(fig)

    # --- 2. 20 strikes: event rate vs accel
    n = len(z["snip_er"])
    idx = np.linspace(0, n - 1, min(20, n)).astype(int)
    fig, axs = plt.subplots(4, 5, figsize=(16, 9), sharex=True)
    tt = np.arange(-WIN, WIN + 1)
    for k, ax in zip(idx, axs.ravel()):
        ax.plot(tt, z["snip_er"][k] / z["snip_er"][k].max(), color="tab:green", lw=0.8, label="event rate")
        ax.plot(tt, z["snip_av"][k] / np.abs(z["snip_av"][k]).max(), color="k", lw=0.8, label="vert accel")
        ax.axvline(0, color="tab:red", lw=0.6)
        ax.set_title(f"strike {k}: peak lag {z['lags_peak'][k]} ms, xc {z['lags_xc'][k]} ms", fontsize=8)
    axs[0, 0].legend(fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("ms from IMU strike")
    fig.suptitle(f"{seq}: 20 footstrikes, event rate (green, normalized) vs vertical accel (black)")
    fig.tight_layout()
    fig.savefig(FIG / f"{seq}_strikes20.png", dpi=110)
    plt.close(fig)

    # --- 3. lag distributions + triggered average + drift
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    bins = np.arange(-40, 62, 2)
    ax[0].hist(z["lags_peak"], bins, alpha=0.6, label=f"peak: {info['lag_ms']['peak_mean']:.1f}±{info['lag_ms']['peak_std']:.1f}")
    ax[0].hist(z["lags_xc"], bins, alpha=0.6, label=f"xcorr: {info['lag_ms']['xcorr_mean']:.1f}±{info['lag_ms']['xcorr_std']:.1f}")
    ax[0].set_xlabel("per-strike lag (ms), event-rate after accel")
    ax[0].legend()
    ax[1].plot(tt, z["snip_er"].mean(0) / z["snip_er"].mean(0).max(), color="tab:green", label="event rate (avg)")
    ax[1].plot(tt, np.abs(z["snip_av"]).mean(0) / np.abs(z["snip_av"]).mean(0).max(), color="k", label="|vert accel| (avg)")
    ax[1].axvline(0, color="tab:red", lw=0.6)
    ax[1].set_xlabel("ms from IMU strike")
    ax[1].set_title(f"strike-triggered average (n={n})")
    ax[1].legend()
    bt, bl = block_lags(z)
    ax[2].plot(bt, bl, "o-")
    ax[2].set_xlabel("time in sequence (s)")
    ax[2].set_ylabel("triggered-avg lag per 10 s block (ms)")
    ax[2].set_title(f"sync drift check: std {np.std(bl):.1f} ms")
    fig.tight_layout()
    fig.savefig(FIG / f"{seq}_lag.png", dpi=110)
    plt.close(fig)


def summary():
    rows = []
    for j in sorted(R.glob("*.json")):
        info = json.loads(j.read_text())
        z = np.load(j.with_suffix(".npz"))
        bt, bl = block_lags(z)
        npk, depth, nb_mean, nb_sd, nb_n = narrow_peak(z)
        rows.append({
            "lag_narrow": npk, "mod_depth": depth, "lag_narrow_block_sd": nb_sd, "n_blocks": nb_n,
            "seq": info["seq"], "gait": info["gait"], "env": info["env"], "dur_s": info["overlap_s"],
            "strikes": info["n_footstrikes"], "strikes_per_s": info["strikes_per_s"],
            "ev_per_ms": info["events"]["mean_rate_per_ms"],
            "lag_trig": info["lag_ms"].get("triggered_avg_xcorr"),
            "lag_peak_mean": info["lag_ms"]["peak_mean"], "lag_peak_std": info["lag_ms"]["peak_std"],
            "lag_xc_std": info["lag_ms"]["xcorr_std"], "lag_xc_mad": info["lag_ms"]["xcorr_mad"],
            "block_lag_std": float(np.std(bl)) if len(bl) else np.nan,
            "boot20_lag_std": bootstrap_lag(z),
            "imu_minus_kinTD_med": info.get("imu_minus_kinTD_ms", {}).get("median"),
            "imu_minus_kinTD_iqr": np.diff(info.get("imu_minus_kinTD_ms", {}).get("iqr", [np.nan, np.nan]))[0],
        })
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(R / "summary.csv", index=False)
    by = df.groupby("gait").agg(n_seq=("seq", "count"), minutes=("dur_s", lambda x: x.sum() / 60),
                                strikes=("strikes", "sum"), lag_trig_mean=("lag_trig", "mean"),
                                lag_trig_std_across_seq=("lag_trig", "std"),
                                per_strike_xc_std=("lag_xc_std", "mean"),
                                block_lag_std=("block_lag_std", "mean"),
                                lag_narrow_mean=("lag_narrow", "mean"), lag_narrow_sd_across_seq=("lag_narrow", "std"),
                                lag_narrow_block_sd=("lag_narrow_block_sd", "mean"), mod_depth=("mod_depth", "mean"))
    by.to_csv(R / "summary_by_gait.csv")
    # per-bin gait labels from the Phase 1 cache (comb sequences mix trot/bound/pronk)
    import os
    from preprocess import GAITS
    cache = Path(os.environ.get("PROPRIO_CACHE", "/scratch4/workspace/knaskar_umass_edu-proprio/cache"))
    g_rows = []
    for s in df.seq:
        p = cache / s / "proprio.npz"
        if not p.exists():
            continue
        z = np.load(p)
        tb, g, st = z["t_bins"], z["gait"], z["strikes"]
        st = st[(st >= tb[0]) & (st < tb[-1] + 10000)]
        gs = g[np.clip(np.searchsorted(tb, st, side="right") - 1, 0, len(g) - 1)]
        for gi, nm in enumerate(GAITS):
            g_rows.append({"seq": s, "label": nm, "minutes": (g == gi).sum() * 0.01 / 60,
                           "strikes": int((gs == gi).sum())})
    gl = pd.DataFrame(g_rows)
    if len(gl):
        gl.groupby("label")[["minutes", "strikes"]].sum().to_csv(R / "by_gait_label.csv")
    with open(R / "summary.md", "w") as f:
        f.write(df.round(2).to_markdown(index=False) + "\n\n" + by.round(2).to_markdown() + "\n")
        f.write(f"\nTOTAL minutes: {df.dur_s.sum() / 60:.1f}, strikes: {df.strikes.sum()}\n")
        if len(gl):
            f.write("\n### By per-bin gait label (joint-phase classifier)\n\n"
                    + gl.groupby("label")[["minutes", "strikes"]].sum().round(1).to_markdown() + "\n")
    if len(gl):
        print(gl.groupby("label")[["minutes", "strikes"]].sum().round(1).to_string())
    print(by.round(2).to_string())
    print(f"TOTAL minutes: {df.dur_s.sum() / 60:.1f}, strikes: {df.strikes.sum()}")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        detail_plots(s)
    summary()
