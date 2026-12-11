"""Phase 5: detect footstrikes from events alone with a small CNN on the 10 ms event maps.

Input for bin t: log1p counts of bins t-2..t+2 (2 polarities each -> 10 channels), 2x2 avg-pooled to 60x80.
Label: an IMU footstrike within +-5 ms of the bin centre. Trained on training sequences with balanced
batches; the peak threshold is chosen on val (F1 vs IMU strikes, +-20 ms); scored on test, blinking and
backflip sequences against IMU strikes and, independently of the IMU, against joint-kinematic touchdowns
shifted by their median offset to IMU strikes (estimated on train, see scripts/footstrike_events.py).

usage: python src/touchdown_detector.py [--steps 4000] [--causal]   -> results/phase5/touchdown_cnn*.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cear_io import parse_name  # noqa: E402
from footstrike_events import P0, merged_touchdowns, match  # noqa: E402
from train import CACHE, RUNS  # noqa: E402

TOL = 20.0


class Seq:
    def __init__(self, name):
        self.name = name
        self.ev = np.load(CACHE / name / "events.npy", mmap_mode="r")
        p = np.load(CACHE / name / "proprio.npz")
        self.t_bins, self.sdt = p["t_bins"], p["strike_dt"]
        self.T = len(self.t_bins)
        self.y = (np.abs(self.sdt) <= 0.005).astype(np.float32)


def window(s, t, off):
    x = np.asarray(s.ev[t + off[0]:t + off[1]], np.float32)  # (5,2,120,160)
    return np.log1p(x).reshape(-1, 120, 160)


class Net(nn.Module):
    def __init__(self, cin=10):
        super().__init__()
        c = [cin, 32, 64, 128]
        self.f = nn.Sequential(*[m for i in range(3) for m in (nn.Conv2d(c[i], c[i + 1], 3, 2, 1),
                                                                 nn.BatchNorm2d(c[i + 1]), nn.GELU())])
        self.head = nn.Linear(256, 1)

    def forward(self, x):
        h = self.f(F.avg_pool2d(x, 2))
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)).squeeze(1)


def score_seq(net, s, off, dev, bs=256):
    lo, hi = -off[0], s.T - off[1]
    out = np.full(s.T, -np.inf, np.float32)
    with torch.no_grad():
        for a in range(lo, hi, bs):
            ts = range(a, min(a + bs, hi))
            x = torch.from_numpy(np.stack([window(s, t, off) for t in ts])).to(dev)
            out[a:a + len(ts)] = net(x).float().cpu().numpy()
    return out


def detect(logit, thr):
    p = 1 / (1 + np.exp(-logit))
    pk, _ = find_peaks(np.nan_to_num(p, neginf=0), height=thr, distance=12)
    return pk


def evaluate(seqs, scores, thr, kin_off):
    tot = {"imu": [0, 0, 0, []], "kin": [0, 0, 0, []]}
    for s in seqs:
        pk = detect(scores[s.name], thr)
        det = (s.t_bins[pk] + 5000) / 1e3
        z = np.load(P0 / f"{s.name}.npz")
        lo, hi = s.t_bins[3] / 1e3, s.t_bins[-3] / 1e3
        for kind, ref in (("imu", z["fs_t"] / 1e3), ("kin", merged_touchdowns(np.sort(z["td_all"])) / 1e3 + kin_off)):
            ref = np.sort(ref[(ref > lo) & (ref < hi)])
            tp, fp, fn, e = match(det, ref, TOL)
            t = tot[kind]
            t[0] += tp
            t[1] += fp
            t[2] += fn
            t[3] += list(e)
    res = {}
    for kind, (tp, fp, fn, e) in tot.items():
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[kind] = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
                     "median_err_ms": float(np.median(e)) if e else np.nan, "n_reference": tp + fn}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--causal", action="store_true", help="use bins t-4..t only (online detector)")
    a = ap.parse_args()
    off = (-4, 1) if a.causal else (-2, 3)
    tag = "touchdown_cnn" + ("_causal" if a.causal else "") + f"_{a.steps // 1000}k"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.load(open(ROOT / "configs/split.json"))
    tr = [Seq(n) for n in split["train"]]
    pos = [(i, t) for i, s in enumerate(tr) for t in np.flatnonzero(s.y) if -off[0] <= t < s.T - off[1]]
    allw = [(i, t) for i, s in enumerate(tr) for t in range(-off[0], s.T - off[1], 7)]
    print(f"train positives {len(pos)}, background pool {len(allw)}", flush=True)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps)
    for step in range(a.steps):
        idx = [pos[k] for k in rng.integers(0, len(pos), 32)] + [allw[k] for k in rng.integers(0, len(allw), 32)]
        x = torch.from_numpy(np.stack([window(tr[i], t, off) for i, t in idx])).to(dev)
        y = torch.from_numpy(np.array([tr[i].y[t] for i, t in idx])).to(dev)
        loss = F.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            print(f"step {step + 1} loss {loss.item():.4f}", flush=True)
    net.eval()
    # kinematic TD offset (IMU strike - kin TD), median over training sequences
    offs = []
    for s in tr:
        z = np.load(P0 / f"{s.name}.npz")
        fs, td = z["fs_t"], merged_touchdowns(np.sort(z["td_all"]))
        if len(td) > 2 and len(fs):
            j = np.clip(np.searchsorted(td, fs), 1, len(td) - 1)
            near = np.where(np.abs(td[j - 1] - fs) < np.abs(td[j] - fs), td[j - 1], td[j])
            d = (fs - near) / 1e3
            offs += list(d[np.abs(d) < 80])
    kin_off = float(np.median(offs))

    groups = {"val": split["val"], "test": split["test"]}
    for light in ("well-lit", "hdr"):
        groups[f"test {light}"] = [n for n in split["test"] if parse_name(n)["light"] == light]
    groups["blinking (excluded)"] = [n for n in split["excluded"] if parse_name(n)["light"] == "blinking"]
    groups["backflip (excluded)"] = [n for n in split["excluded"] if parse_name(n)["gait"] == "backflip"]
    seqs = {n: Seq(n) for g in groups.values() for n in g}
    scores = {n: score_seq(net, s, off, dev) for n, s in seqs.items()}
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]
    vf1 = [evaluate([seqs[n] for n in groups["val"]], scores, t, kin_off)["imu"]["f1"] for t in thrs]
    thr = thrs[int(np.argmax(vf1))]
    print("val F1 by threshold", dict(zip(thrs, np.round(vf1, 3))), "->", thr)
    rows = []
    for g, names in groups.items():
        res = evaluate([seqs[n] for n in names], scores, thr, kin_off)
        for kind, r in res.items():
            rows.append({"set": g, "reference": "IMU strikes" if kind == "imu" else "kinematic TD (shifted)",
                         **r, "threshold": thr, "window_bins": f"{off[0]}..{off[1] - 1}"})
    df = pd.DataFrame(rows)
    out = ROOT / "results/phase5"
    df.to_csv(out / f"{tag}.csv", index=False)
    torch.save(net.state_dict(), RUNS / f"{tag}.pt")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
