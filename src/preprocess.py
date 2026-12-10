"""Build the per-sequence cache used by training (Phase 1).

For each sequence we store, on a common 10 ms bin grid on the event clock:
  events.u8     memmap (T, 2, 120, 160) uint8: per-polarity event counts, 2x2 sum-pooled, clipped at 255
  proprio.npz   imu (T,4,6) gyro+acc at 2.5/5/7.5/10 ms into each bin (previous-sample hold)
                q (T,12) joint angles at bin end (last encoder sample <= bin end)
                dq (T,12) (q[t]-q[t-1])/10ms, backward difference (causal)
                t_bins (T,) bin start (us); strike_dt (T,) signed s from bin center to nearest strike
                gait (T,) int code, see GAITS; strikes (S,) us
  meta.json

All proprio features are causal w.r.t. the bin end: nothing after the end of bin t is used for bin t.

usage: python src/preprocess.py <seq_dir> [...]   (writes to $PROPRIO_CACHE/<seq>)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cear_io import event_time_range, iter_events, load_imu, load_joints, parse_name  # noqa: E402
from footstrike import detect_footstrikes, leg_fk_sagittal, signed_time_to_nearest  # noqa: E402

CACHE = Path(os.environ.get("PROPRIO_CACHE", "/scratch4/workspace/knaskar_umass_edu-proprio/cache"))
BIN_US = 10_000
H, W = 120, 160
GAITS = ["other", "trot", "bound", "pronk"]


def prev_hold(t_src, x_src, t_query):
    """Value of the last sample at or before each query time (clipped to the first sample)."""
    i = np.searchsorted(t_src, t_query, side="right") - 1
    return x_src[np.clip(i, 0, len(t_src) - 1)]


def bin_events(d, t_edges, res):
    """Stream events and accumulate per-bin, per-polarity counts at 120x160 (uint8, clipped)."""
    T = len(t_edges) - 1
    acc = np.zeros((T, 2, H, W), np.uint16)
    sx, sy = res[0] / W, res[1] / H
    t_lo, t_hi = t_edges[0], t_edges[-1]
    for ev in iter_events(d):
        t = ev["t"]
        m = (t >= t_lo) & (t < t_hi)
        if not m.any():
            continue
        b = ((t[m] - t_lo) // BIN_US).astype(np.int64)
        x = (ev["x"][m] / sx).astype(np.int64).clip(0, W - 1)
        y = (ev["y"][m] / sy).astype(np.int64).clip(0, H - 1)
        p = ev["p"][m].astype(np.int64)
        b0, b1 = int(b.min()), int(b.max()) + 1
        idx = (((b - b0) * 2 + p) * H + y) * W + x
        c = np.bincount(idx, minlength=(b1 - b0) * 2 * H * W).reshape(b1 - b0, 2, H, W)
        acc[b0:b1] = np.minimum(acc[b0:b1].astype(np.int64) + c, 65535)
    clipped = int((acc > 255).sum())
    return np.minimum(acc, 255).astype(np.uint8), clipped


def gait_labels(t_bins_end, jt_t, q, win_s=1.0):
    """Per-bin gait from correlations of fore-aft foot motion between legs over a 1 s window.

    trot: diagonal legs in phase, lateral pairs out of phase; bound: front pair in phase,
    front vs hind out of phase; pronk: all four in phase. Anything else (standing, turning,
    transitions) is 'other'.
    """
    fx = leg_fk_sagittal(q)[..., 0]  # (N,4) FR FL HR HL
    fs = 100
    grid = np.arange(jt_t[0], jt_t[-1], 1e6 / fs)
    f = np.stack([np.interp(grid, jt_t, fx[:, i]) for i in range(4)], 1)
    half = int(win_s * fs / 2)
    lab_grid = np.zeros(len(grid), np.int8)
    for k in range(half, len(grid) - half, 5):
        seg = f[k - half:k + half]
        if seg.std(0).min() < 0.008:  # feet barely moving
            continue
        c = np.corrcoef(seg.T)
        fr_fl, fr_hr, fr_hl = c[0, 1], c[0, 2], c[0, 3]
        if fr_hl > 0.6 and fr_fl < -0.3 and fr_hr < -0.3:
            g = 1
        elif fr_fl > 0.6 and fr_hr < -0.3 and fr_hl < -0.3:
            g = 2
        elif fr_fl > 0.6 and fr_hr > 0.6 and fr_hl > 0.6:
            g = 3
        else:
            g = 0
        lab_grid[k:k + 5] = g
    return prev_hold(grid, lab_grid, t_bins_end)


def build(seq_dir):
    seq_dir = Path(seq_dir)
    name = seq_dir.name
    out = CACHE / name
    if (out / "meta.json").exists():
        print("cached", name)
        return
    out.mkdir(parents=True, exist_ok=True)
    try:  # atomic lock: concurrent array tasks must not build the same sequence
        (out / ".lock").mkdir()
    except FileExistsError:
        print("locked (another task is building)", name)
        return
    try:
        _build(seq_dir, out, name)
    finally:
        if not (out / "meta.json").exists():
            (out / ".lock").rmdir()  # failed: release lock so a rerun can retry


def _build(seq_dir, out, name):
    imu, jt = load_imu(seq_dir), load_joints(seq_dir)
    e0, e1, res = event_time_range(seq_dir)
    # common span; leave 100 ms margin so velocity / hold are well-defined
    t0 = max(e0, imu["t"][0], jt["t"][0]) + 100_000
    t1 = min(e1, imu["t"][-1], jt["t"][-1]) - 100_000
    T = int((t1 - t0) // BIN_US)
    edges = t0 + np.arange(T + 1, dtype=np.int64) * BIN_US
    t_bins, t_end = edges[:-1], edges[1:]

    counts, clipped = bin_events(seq_dir, edges, res)
    mm = np.lib.format.open_memmap(out / "events.npy", mode="w+", dtype=np.uint8, shape=counts.shape)
    mm[:] = counts
    mm.flush()
    del mm

    imu6 = np.concatenate([imu["gyro"], imu["acc"]], 1).astype(np.float32)
    sub = t_bins[:, None] + np.array([2500, 5000, 7500, 10000])[None]
    imu_b = prev_hold(imu["t"], imu6, sub.ravel()).reshape(T, 4, 6)
    q = prev_hold(jt["t"], jt["q"].astype(np.float32), t_end)
    q_prev = prev_hold(jt["t"], jt["q"].astype(np.float32), t_end - BIN_US)
    dq = (q - q_prev) / (BIN_US / 1e6)

    strikes, _, _ = detect_footstrikes(imu["t"], imu["acc"])
    strike_dt = signed_time_to_nearest(t_bins + BIN_US // 2, strikes).astype(np.float32)
    gait = gait_labels(t_end, jt["t"], jt["q"])
    np.savez(out / "proprio.npz", imu=imu_b, q=q, dq=dq.astype(np.float32), t_bins=t_bins,
             strike_dt=strike_dt, gait=gait, strikes=strikes)
    meta = {"seq": name, **parse_name(name), "T": T, "bin_us": BIN_US, "t0": int(t0),
            "duration_s": T * BIN_US / 1e6, "n_strikes": int(((strikes > t0) & (strikes < t1)).sum()),
            "events_per_bin_mean": float(counts.reshape(T, -1).sum(1).mean()),
            "active_frac": float((counts > 0).mean()), "clipped_pixels": clipped,
            "gait_frac": {g: float((gait == i).mean()) for i, g in enumerate(GAITS)}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        try:
            build(d)
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAILED", d)
