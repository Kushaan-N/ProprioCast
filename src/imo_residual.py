"""Phase 5: the predictor as an efference copy. Does its residual reveal things the robot did not cause?

CEAR has no labelled independently moving objects (IMOs), so we insert synthetic ones. For a fixed, balanced
set of test windows (half whose target bins include the 0-30 ms after a footstrike, half not), each window
gets, with probability 1/2, a disc-shaped object (radius 2-6 px on the 160x120 grid, random position,
direction, speed 0.3-2 px/ms, random contrast sign and 1-2 events per edge crossing) that is static before
the target period and starts moving at its first bin. A static object produces no events, so it is absent
from the input, exactly like something that suddenly starts moving. Its events are added to the observed
target counts. The insertion is a deterministic function of the window index, so every predictor sees the
same objects.

Residual = per-pixel Poisson deviance of the observed counts under the predictor's rate, summed over
polarities. Metrics:
  window AUROC : object present? score = sum of the 200 largest deviances over the 5 target bins
  pixel AP     : where is it? mean over object windows of the AP of deviance vs object-event pixels
Reported for all windows, near-strike windows and the rest, with 95% bootstrap CIs over windows.

usage: python src/imo_residual.py [--n 6000] [--runs A_s0 B_s0 C_s0 AL_s0 BL_s0 CL_s0 DL_s0]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml  # noqa: F401  (configs are read by train.make_model)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import IN_BINS, OUT_BINS  # noqa: E402
from geo_baseline import GeoPredictor, GyroWindows  # noqa: E402
from preprocess import H, W  # noqa: E402
from train import CACHE, RUNS, get_norm, make_model  # noqa: E402

TOPK = 200


def make_object(i):
    """Synthetic object events for window i: (5, 2, H, W) int16, or None (no object)."""
    rng = np.random.default_rng(10_000 + int(i))
    if rng.random() < 0.5:
        return None
    r = rng.uniform(2, 6)
    p0 = np.array([rng.uniform(10, W - 10), rng.uniform(10, H - 10)])
    ang = rng.uniform(0, 2 * np.pi)
    v = rng.uniform(0.3, 2.0) * np.array([np.cos(ang), np.sin(ang)])  # px per ms
    on_lead = rng.random() < 0.5
    n_ev = int(rng.integers(1, 3))
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.zeros((OUT_BINS, 2, H, W), np.int16)
    prev = (xx - p0[0]) ** 2 + (yy - p0[1]) ** 2 <= r * r
    for ms in range(1, OUT_BINS * 10 + 1):
        c = p0 + v * ms
        cur = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
        b = (ms - 1) // 10
        enter, leave = cur & ~prev, prev & ~cur
        out[b, 1 if on_lead else 0][enter] += n_ev
        out[b, 0 if on_lead else 1][leave] += n_ev
        prev = cur
    return out if out.any() else None


def deviance(y, lam):
    lam = lam.clamp_min(1e-6)
    t = torch.where(y > 0, y * torch.log(y / lam), torch.zeros_like(y))
    return 2 * (t - (y - lam))


def auroc(score, label):
    o = np.argsort(score)
    rk = np.empty(len(score))
    rk[o] = np.arange(1, len(score) + 1)
    n1 = label.sum()
    n0 = len(label) - n1
    return (rk[label].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def ap(score, label):
    o = np.argsort(-score)
    l = label[o]
    if l.sum() == 0:
        return np.nan
    tp = np.cumsum(l)
    return float((tp[l] / (np.flatnonzero(l) + 1)).mean())


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--n", type=int, default=6000)
    ap_.add_argument("--runs", nargs="*", default=["A_s0", "B_s0", "C_s0", "AL_s0", "BL_s0", "CL_s0", "DL_s0"])
    a = ap_.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.load(open(ROOT.parent / "configs/split.json"))
    norm = get_norm(split, CACHE / "norm_split.json")
    base = GyroWindows(CACHE, split["test"], norm, "none", stride=5, seed=2000)
    sdt = np.stack([base.seqs[si].strike_dt[st + IN_BINS:st + IN_BINS + OUT_BINS] for si, st in base.idx])
    near = ((sdt >= 0) & (sdt < 0.03)).any(1)
    rng = np.random.default_rng(0)
    sel = np.sort(np.r_[rng.choice(np.flatnonzero(near), a.n // 2, replace=False),
                        rng.choice(np.flatnonzero(~near), a.n // 2, replace=False)])
    objs = {int(i): make_object(i) for i in sel}
    has = np.array([objs[int(i)] is not None for i in sel])
    print(f"{len(sel)} windows, {has.sum()} with an object, {near[sel].sum()} near-strike", flush=True)

    predictors = {"mean": None, "geo_causal": None}
    for r in a.runs:
        predictors[r] = r
    rows, store = [], {}
    for name, run in predictors.items():
        if run is None:
            cond, fmt = "none", "flat"
            geo = GeoPredictor(dev, "causal", 1.0) if name == "geo_causal" else None
        else:
            cfg = json.load(open(RUNS / run / "config.json"))
            cond, fmt = cfg["cond"], cfg.get("cond_format", "flat")
            model = make_model(cfg).to(dev).eval()
            model.load_state_dict(torch.load(RUNS / run / "model.pt", map_location=dev))
        ds = GyroWindows(CACHE, split["test"], norm, cond, stride=5, seed=2000, cond_format=fmt)
        wscore, pap = np.zeros(len(sel)), np.full(len(sel), np.nan)
        with torch.no_grad():
            for b0 in range(0, len(sel), 32):
                ids = sel[b0:b0 + 32]
                bt = [ds[int(i)] for i in ids]
                x = torch.stack([d["x"] for d in bt]).to(dev).float()
                y = torch.stack([d["y"] for d in bt]).to(dev).float()
                if name == "mean":
                    lam = x.mean(1, keepdim=True).expand(-1, OUT_BINS, -1, -1, -1)
                elif name == "geo_causal":
                    lam = geo({"x": x, "gyro": torch.stack([d["gyro"] for d in bt])})
                else:
                    c = torch.stack([d["c"] for d in bt]).to(dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        lam = torch.exp(model(torch.log1p(x), c).float().clamp(-12, 8))
                obj = torch.zeros_like(y)
                for k, i in enumerate(ids):
                    if objs[int(i)] is not None:
                        obj[k] = torch.from_numpy(objs[int(i)].astype(np.float32)).to(dev)
                d = deviance(y + obj, lam.float()).sum(2)  # (B,5,H,W)
                flat = d.flatten(1)
                wscore[b0:b0 + len(ids)] = flat.topk(TOPK, 1).values.sum(1).cpu().numpy()
                lab = (obj.sum(2) > 0).flatten(1).cpu().numpy()
                fl = flat.cpu().numpy()
                for k in range(len(ids)):
                    if lab[k].any():
                        pap[b0 + k] = ap(fl[k], lab[k])
        store[name] = (wscore, pap)
        print(name, "done", flush=True)

    boot = np.random.default_rng(1)
    for name, (ws, pap) in store.items():
        for region, m in (("all", np.ones(len(sel), bool)), ("near strike", near[sel]), ("elsewhere", ~near[sel])):
            s, l = ws[m], has[m]
            au = auroc(s, l)
            bs = [auroc(s[j], l[j]) for j in (boot.integers(0, m.sum(), m.sum()) for _ in range(500))]
            pm = pap[m & has]
            rows.append({"predictor": name, "region": region, "window_auroc": au,
                         "auroc_ci_lo": np.percentile(bs, 2.5), "auroc_ci_hi": np.percentile(bs, 97.5),
                         "pixel_ap_mean": float(np.nanmean(pm)),
                         "false_alarm_score_median": float(np.median(s[~l])), "n_windows": int(m.sum())})
    df = pd.DataFrame(rows)
    out = ROOT.parent / "results/phase5"
    df.to_csv(out / "imo_residual.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
