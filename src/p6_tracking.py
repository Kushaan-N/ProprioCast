"""Phase 6.1: does cleaning events with a self-motion prediction keep feature tracking working through footstrikes?

For every bin t of a sequence, a predictor gives the expected event counts lam_t (2 polarities, 160x120) from the
10 bins before t (horizon 10 ms, i.e. what an online cleaner would have). Cleaning variants on the observed counts y_t:
  raw        : y_t (no cleaning)
  sub        : max(y_t - lam_t, 0)                                  (prompt variant a)
  mask@thr   : y_t where sum_pol lam_t < thr, else 0                 (prompt variant b; thr chosen on val)
  keep@thr   : y_t where sum_pol lam_t >= thr, else 0                (added: drop events the self-motion model does
                                                                      not expect; thr chosen on val)
Tracker: OpenCV pyramidal Lucas-Kanade (cv2.calcOpticalFlowPyrLK) on event frames, with Shi-Tomasi corners
(cv2.goodFeaturesToTrack). Frame t = log of the cleaned counts summed over bins t-2..t (30 ms), both polarities,
blurred (Gaussian, sigma 1). Tracks are topped up to 60 when fewer than 40 are alive. A track is lost when LK fails,
when its forward-backward error exceeds 1 px, or when it leaves the image. There are no ground-truth poses in the
CEAR download (no mocap or pose files in the sequence zips), so the metrics are tracking-internal.

Per bin and variant the script stores: tracks alive at the start, tracks lost, sum of forward-backward error over
surviving tracks, tracks started, and the fraction of events kept. Output: results/phase6/tracking/<pred>_<split>.npz

Stages: --stage predict (GPU) writes the per-bin rates to $PRED/<pred>_<split>/<seq>.npy (float16, NaN where no
window ends); --stage track (CPU) reads them and runs the cleaning and tracker.

usage: python src/p6_tracking.py --pred raw|geo_causal|A_s0|... --split val|test [--stage predict|track|both]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import IN_BINS, EventWindows  # noqa: E402
from geo_baseline import GeoPredictor, GyroWindows  # noqa: E402
from train import CACHE, RUNS, get_norm, make_model  # noqa: E402

OUT = ROOT / "results/phase6/tracking"
PRED = Path("/scratch4/workspace/knaskar_umass_edu-proprio/p6_pred")
THRS = [0.1, 0.2, 0.3, 0.5, 0.8, 1.2]
LK = dict(winSize=(11, 11), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
MAXF, MINF, FB_MAX = 60, 40, 1.0


def variants(lam_needed):
    v = [("raw", None)]
    if lam_needed:
        v += [("sub", None)] + [("mask", t) for t in THRS] + [("keep", t) for t in THRS]
    return v


def clean(y, lam, kind, thr):
    if kind == "raw":
        return y
    if kind == "sub":
        return np.clip(y - lam, 0, None)
    tot = lam.sum(1, keepdims=True)
    keep = tot < thr if kind == "mask" else tot >= thr
    return y * keep


def track(frames_counts):
    """frames_counts: (T, H, W) float cleaned counts summed over polarity. Returns per-bin stats (T, 4)."""
    T = len(frames_counts)
    acc = np.zeros_like(frames_counts)
    for k in range(3):
        acc[k:] += frames_counts[:T - k] if k else frames_counts
    img = np.clip(np.log1p(acc) / np.log1p(6.0), 0, 1)
    img = np.stack([cv2.GaussianBlur((f * 255).astype(np.uint8), (5, 5), 1.0) for f in img])
    H, W = img.shape[1:]
    st = np.zeros((T, 4), np.float32)  # alive, lost, fb_sum, started
    pts = np.zeros((0, 1, 2), np.float32)
    for t in range(1, T):
        prev, cur = img[t - 1], img[t]
        if len(pts) < MINF:
            mask = np.full((H, W), 255, np.uint8)
            for p in pts[:, 0]:
                cv2.circle(mask, (int(p[0]), int(p[1])), 6, 0, -1)
            new = cv2.goodFeaturesToTrack(prev, MAXF - len(pts), 0.05, 6, mask=mask, blockSize=5)
            if new is not None:
                pts = np.concatenate([pts, new.astype(np.float32)])
                st[t, 3] = len(new)
        if len(pts) == 0:
            continue
        nxt, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **LK)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, **LK)
        fb = np.linalg.norm((back - pts)[:, 0], axis=1)
        inside = (nxt[:, 0, 0] >= 0) & (nxt[:, 0, 0] < W) & (nxt[:, 0, 1] >= 0) & (nxt[:, 0, 1] < H)
        ok = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (fb < FB_MAX) & inside
        st[t, 0], st[t, 1], st[t, 2] = len(pts), (~ok).sum(), fb[ok].sum()
        pts = nxt[ok]
    return st


def predictions(pred, names, norm, dev):
    """Yield (seq_index, lam (T,2,H,W) float16 with NaN for the first IN_BINS bins)."""
    if pred == "geo_causal":
        sign = json.load(open(RUNS / "baseline_geo_causal_split/summary.json"))["sign"]
        ds = GyroWindows(CACHE, names, norm, "none", stride=1, seed=0)
        geo = GeoPredictor(dev, "causal", sign)
        model, fmt = None, "flat"
    else:
        cfg = json.load(open(RUNS / pred / "config.json"))
        fmt = cfg.get("cond_format", "flat")
        ds = EventWindows(CACHE, names, norm, cfg["cond"], stride=1, seed=0, cond_format=fmt)
        model = make_model(cfg).to(dev).eval()
        model.load_state_dict(torch.load(RUNS / pred / "model.pt", map_location=dev))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=6, pin_memory=True)
    out = {si: np.full((s.T, 2, 120, 160), np.nan, np.float16) for si, s in enumerate(ds.seqs)}
    with torch.no_grad():
        for bt in dl:
            x = bt["x"].to(dev).float()
            if model is None:
                lam = geo({"x": x, "gyro": bt["gyro"]})[:, 0]
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    lam = torch.exp(model(torch.log1p(x), bt["c"].to(dev)).float().clamp(-12, 8))[:, 0]
            lam = lam.float().cpu().numpy().astype(np.float16)
            for k, (si, st) in enumerate(zip(bt["seq"].tolist(), bt["start"].tolist())):
                out[si][st + IN_BINS] = lam[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--stage", default="both", choices=["predict", "track", "both"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.load(open(ROOT / "configs/split.json"))
    norm = get_norm(split, CACHE / "norm_split.json")
    names = split[a.split]
    pdir = PRED / f"{a.pred}_{a.split}"
    lam_all = None
    if a.pred != "raw":
        if a.stage in ("predict", "both") and not (pdir / ".done").exists():
            pdir.mkdir(parents=True, exist_ok=True)
            try:  # another job is predicting this one: skip (it will write .done)
                (pdir / ".lock").mkdir()
            except FileExistsError:
                print("locked, skipping", pdir, flush=True)
                return
            try:
                for si, lam in predictions(a.pred, names, norm, dev).items():
                    np.save(pdir / f"{names[si]}.npy", lam)
                (pdir / ".done").write_text("ok")
            finally:
                (pdir / ".lock").rmdir()
        if a.stage == "predict":
            return
        lam_all = {si: np.load(pdir / f"{n}.npy", mmap_mode="r") for si, n in enumerate(names)}
    var = variants(lam_all is not None)
    res = {f"{k}" if t is None else f"{k}@{t}": [] for k, t in var}
    kept = {k: [] for k in res}
    meta = {"seq": [], "bin": [], "strike_dt": []}
    for si, n in enumerate(names):
        y = np.load(CACHE / n / "events.npy", mmap_mode="r")
        z = np.load(CACHE / n / "proprio.npz")
        T = y.shape[0]
        b0 = IN_BINS  # every variant starts at the first bin with a prediction, so all files share bins
        meta["seq"].append(np.full(T - b0, si))
        meta["bin"].append(np.arange(b0, T))
        meta["strike_dt"].append(z["strike_dt"][b0:])
        yy = np.asarray(y[b0:], np.float32)
        lam = np.nan_to_num(lam_all[si][b0:].astype(np.float32)) if lam_all is not None else None  # last 4 bins: no window
        for k, t in var:
            key = k if t is None else f"{k}@{t}"
            c = clean(yy, lam, k, t)
            res[key].append(track(c.sum(1)))
            kept[key].append(c.sum((1, 2, 3)) / np.maximum(yy.sum((1, 2, 3)), 1))
        print(n, "done", flush=True)
    np.savez_compressed(OUT / f"{a.pred}_{a.split}.npz", names=np.array(names), variants=np.array(list(res)),
                        stats=np.stack([np.concatenate(res[k]) for k in res]),
                        kept=np.stack([np.concatenate(kept[k]) for k in res]),
                        **{k: np.concatenate(v) for k, v in meta.items()})


if __name__ == "__main__":
    main()
