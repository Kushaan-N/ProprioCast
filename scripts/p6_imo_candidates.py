"""Phase 6.2: find candidate real independently moving objects (IMOs) in the test split without any evaluated model.

Two model-free sources (neither uses runs A-E or AL-EL):
  quiet  : the robot is still (gyro norm and mean joint speed below thresholds for the whole 150 ms window), so
           ego-motion produces few events; windows whose target-bin event count is high relative to the sequence's
           quiet median, and spatially concentrated, are candidates.
  bursts : anywhere in the sequence, windows where the target-bin events are spatially concentrated in one
           compact region (top-1% of 8x8 blocks hold a large share of events) while the global event rate is
           not elevated (so not a whole-image ego-motion burst).
Candidates are written to results/phase6/real_imo/candidates.csv and rendered as contact sheets
(results/phase6/real_imo/sheets/*.png: input bins 0, 5, 9 and the 5 target bins, both polarities) for labeling.
Stride-5 windows are used, matching the evaluation windows (GyroWindows(..., stride=5, seed=2000)).

usage: python scripts/p6_imo_candidates.py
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
sys.path.insert(0, str(ROOT / "src"))
from data import IN_BINS, OUT_BINS, WIN  # noqa: E402
from train import CACHE  # noqa: E402

OUT = ROOT / "results/phase6/real_imo"
GYRO_Q, DQ_Q = 0.15, 0.3  # rad/s, rad/s (mean over joints)


def block_share(frame, top=0.01):
    """Share of events in the top 1% of 8x8 blocks."""
    b = frame.reshape(15, 8, 20, 8).sum((1, 3)).ravel()
    if b.sum() == 0:
        return 0.0
    k = max(1, int(round(top * b.size)))
    return float(np.sort(b)[-k:].sum() / b.sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    split = json.load(open(ROOT / "configs/split.json"))
    rows = []
    cached = OUT / "all_windows_stats.csv.gz"
    for n in ([] if cached.exists() else split["test"]):
        ev = np.load(CACHE / n / "events.npy", mmap_mode="r")
        p = np.load(CACHE / n / "proprio.npz")
        T = ev.shape[0]
        gyro = np.linalg.norm(p["imu"][:, :, :3], axis=2).max(1)  # (T,)
        dq = np.abs(p["dq"]).mean(1)
        quiet_bin = (gyro < GYRO_Q) & (dq < DQ_Q)
        rate = np.concatenate([np.asarray(ev[i:i + 2000], np.float32).reshape(-1, 2 * 120 * 160).sum(1)
                               for i in range(0, T, 2000)])
        starts = np.arange(0, T - WIN + 1, 5)
        q_med = np.median(rate[quiet_bin]) if quiet_bin.any() else np.nan
        all_med = np.median(rate)
        for st in starts:
            tgt = slice(st + IN_BINS, st + WIN)
            quiet = bool(quiet_bin[st:st + WIN].all())
            r_t = rate[tgt].mean()
            fr = np.asarray(ev[tgt], np.float32).sum((0, 1))
            share = block_share(fr)
            rows.append({"seq": n, "start": int(st), "quiet": quiet, "tgt_rate": float(r_t),
                         "rate_over_quiet_median": float(r_t / max(q_med, 1)) if quiet else np.nan,
                         "rate_over_seq_median": float(r_t / max(all_med, 1)), "top1pct_block_share": share,
                         "strike_near": bool(((p["strike_dt"][tgt] >= 0) & (p["strike_dt"][tgt] < 0.03)).any())})
        print(n, "quiet windows", sum(r["quiet"] for r in rows if r["seq"] == n), flush=True)
    if cached.exists():
        df = pd.read_csv(cached)
    else:
        df = pd.DataFrame(rows)
        df.to_csv(cached, index=False)
    qc = df[df.quiet & (df.rate_over_quiet_median > 3) & (df.top1pct_block_share > 0.15)].assign(source="quiet")
    bc = df[(df.rate_over_seq_median < 1.5) & (df.top1pct_block_share > 0.35)].assign(source="burst")
    cand = pd.concat([qc, bc]).drop_duplicates(["seq", "start"])
    # merge consecutive windows into clips (gap <= 10 bins) and keep the strongest window per clip for viewing
    cand = cand.sort_values(["seq", "start"])
    clip, last, cid = [], {}, -1
    for _, r in cand.iterrows():
        if r.seq != last.get("seq") or r.start - last.get("start", -99) > 10:
            cid += 1
        clip.append(cid)
        last = {"seq": r.seq, "start": r.start}
    cand["clip_id"] = clip
    cand.to_csv(OUT / "candidates.csv", index=False)
    print(f"{len(df)} windows, {df.quiet.sum()} quiet; candidates: quiet {len(qc)}, burst {len(bc)}, "
          f"clips {cand.clip_id.nunique()}", flush=True)
    for c, g in cand.groupby("clip_id"):
        r = g.sort_values("top1pct_block_share").iloc[-1]
        ev = np.load(CACHE / r.seq / "events.npy", mmap_mode="r")
        st = int(r.start)
        bins = [0, 5, 9] + list(range(IN_BINS, WIN))
        fig, ax = plt.subplots(1, len(bins), figsize=(2.2 * len(bins), 2.2))
        for k, b in enumerate(bins):
            f = np.asarray(ev[st + b], np.float32)
            img = np.zeros((120, 160, 3))
            img[..., 0] = np.clip(f[1] / 3, 0, 1)
            img[..., 2] = np.clip(f[0] / 3, 0, 1)
            ax[k].imshow(img)
            ax[k].set_title(("in " if b < IN_BINS else "tgt ") + str(b), fontsize=7)
            ax[k].set_xticks(range(0, 161, 40))
            ax[k].set_yticks(range(0, 121, 40))
            ax[k].tick_params(labelsize=5)
            ax[k].grid(alpha=0.3)
        fig.suptitle(f"clip {c}: {r.seq} start {st} ({r.source}, {len(g)} windows)", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"sheets/clip{c:03d}.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
