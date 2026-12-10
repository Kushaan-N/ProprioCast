"""Phase 1 gate figure: one random 150 ms window (events, IMU, joints, footstrike) on a shared axis.

usage: python scripts/plot_window.py <seq_name> [--seed 0] [--near-strike]
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import IN_BINS, WIN, Seq  # noqa: E402
from preprocess import CACHE, GAITS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--near-strike", action="store_true", help="pick a window containing a footstrike")
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "phase1"))
a = ap.parse_args()

s = Seq(Path(CACHE) / a.seq)
rng = np.random.default_rng(a.seed)
cands = np.arange(50, s.T - WIN - 50)
if a.near_strike:
    # target bins contain a strike within +-10 ms
    cands = [c for c in cands[::3] if np.abs(s.strike_dt[c + IN_BINS:c + WIN]).min() < 0.01]
st = int(rng.choice(cands))
lo, hi = st - 10, st + WIN + 10  # show 100 ms of context around the window
t_ms = (np.arange(lo, hi) - st) * 10.0  # bin starts relative to window start

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(4, WIN, height_ratios=[1.1, 1, 1, 1])
for k in range(WIN):
    ax = fig.add_subplot(gs[0, k])
    e = s.ev[st + k].astype(float)
    img = np.zeros((*e.shape[1:], 3))
    img[..., 0] = np.clip(e[1] / 3, 0, 1)  # ON red
    img[..., 2] = np.clip(e[0] / 3, 0, 1)  # OFF blue
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{'in' if k < IN_BINS else 'TGT'} {k * 10}ms\n{int(e.sum())} ev", fontsize=7,
                 color="k" if k < IN_BINS else "tab:red")

ax1 = fig.add_subplot(gs[1, :])
ax2 = fig.add_subplot(gs[2, :], sharex=ax1)
ax3 = fig.add_subplot(gs[3, :], sharex=ax1)
ev_rate = s.ev[lo:hi].reshape(hi - lo, -1).sum(1) / 10.0
ax1.step(t_ms, ev_rate, where="post", color="tab:green")
ax1.set_ylabel("events / ms")
sub_t = (t_ms[:, None] + np.array([2.5, 5, 7.5, 10])[None]).ravel()
imu = s.imu[lo:hi].reshape(-1, 6)
for i, nm in enumerate(["ax", "ay", "az"]):
    ax2.plot(sub_t, imu[:, 3 + i], ".-", ms=3, label=nm)
ax2b = ax2.twinx()
for i, nm in enumerate(["gx", "gy", "gz"]):
    ax2b.plot(sub_t, imu[:, i], "--", lw=0.8, label=nm)
ax2.set_ylabel("accel (m/s²)")
ax2b.set_ylabel("gyro (rad/s)")
ax2.legend(loc="upper left", fontsize=7, ncol=3)
ax2b.legend(loc="upper right", fontsize=7, ncol=3)
for j, nm in enumerate(["FR", "FL", "HR", "HL"]):
    ax3.step(t_ms + 10, s.q[lo:hi, 3 * j + 2], where="pre", label=f"{nm} knee")
    ax3.step(t_ms + 10, s.q[lo:hi, 3 * j + 1], where="pre", ls="--", label=f"{nm} hip")
ax3.set_ylabel("joint angle (rad)\nsample at bin end")
ax3.set_xlabel("ms from window start")
ax3.legend(fontsize=7, ncol=8)
# footstrikes: bin center + strike_dt = nearest strike time
strikes_ms = np.unique(np.round((np.arange(lo, hi) - st) * 10 + 5 - s.strike_dt[lo:hi] * 1e3, 1))
for ax in (ax1, ax2, ax3):
    ax.axvspan(0, IN_BINS * 10, color="0.9", zorder=-1)
    ax.axvspan(IN_BINS * 10, WIN * 10, color="mistletoe" if False else "#fde0dd", zorder=-1)
    for sm in strikes_ms:
        if t_ms[0] <= sm <= t_ms[-1] + 10:
            ax.axvline(sm, color="tab:red", lw=1.5)
g = GAITS[int(np.bincount(s.gait[st:st + WIN]).argmax())]
fig.suptitle(f"{a.seq}  window start bin {st}  gait={g}  | grey=input 100 ms, pink=target 50 ms, red line=IMU footstrike")
fig.tight_layout()
os.makedirs(a.out, exist_ok=True)
p = Path(a.out) / f"window_{a.seq}_{st}.png"
fig.savefig(p, dpi=100)
print(p)
