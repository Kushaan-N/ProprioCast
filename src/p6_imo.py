"""Phase 6.2/6.3: residual-based moving-object detection with all seeds, paired bootstrap, and an
uncertainty-normalized residual.

Scores per window (top-200 sum over the 5 target bins, both polarities summed), for each family member:
  dev_s{k}    : Poisson deviance under seed k's rate (Phase 5 score, now for every seed)
  dev_ens     : Poisson deviance under the seed-ensemble mean rate mu
  pear_k{K}   : squared Pearson residual (y - mu)^2 / (mu + K * var_seeds), var_seeds = variance of the 3 seeds'
                rates (epistemic uncertainty). K = 0 is plain Poisson; K > 0 normalizes by model uncertainty.
                K is chosen on val (synthetic objects), never on test.
Pixel AP (object pixels vs residual) is stored per window for each score.

Two label sources:
  --labels synthetic : Phase 5 synthetic objects (src/imo_residual.py make_object, same 6000 balanced windows
                       for test; 2000 for val)
  --labels <json>    : real moving objects from results/phase6/real_imo/labels.json (boxes per target bin)
Output: results/phase6/imo/<labels>_<split>_<family>.npz

usage: python src/p6_imo.py --split test --labels synthetic --family A B C E AL BL CL EL
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import IN_BINS, OUT_BINS  # noqa: E402
from geo_baseline import GyroWindows  # noqa: E402
from imo_residual import TOPK, ap, deviance, make_object  # noqa: E402
from preprocess import H, W  # noqa: E402
from train import CACHE, RUNS, get_norm, make_model  # noqa: E402

OUT = ROOT.parent / "results/phase6/imo"
KS = [0, 1, 3, 10, 30, 100]


def synthetic_set(ds, n, seed=0):
    sdt = np.stack([ds.seqs[si].strike_dt[st + IN_BINS:st + IN_BINS + OUT_BINS] for si, st in ds.idx])
    near = ((sdt >= 0) & (sdt < 0.03)).any(1)
    rng = np.random.default_rng(seed)
    sel = np.sort(np.r_[rng.choice(np.flatnonzero(near), n // 2, replace=False),
                        rng.choice(np.flatnonzero(~near), n // 2, replace=False)])
    objs = {int(i): make_object(i) for i in sel}
    return sel, near[sel], objs


def real_set(ds, labels):
    """labels: list of {seq, start, boxes: {h: [[x0,y0,x1,y1], ...]}} on the 160x120 grid. Windows without
    boxes are negatives. Returns sel (dataset indices), near, masks {i: (5,H,W) bool or None}."""
    key = {(ds.seqs[si].root.name, int(st)): k for k, (si, st) in enumerate(ds.idx)}
    sel, masks = [], {}
    for L in labels:
        k = key.get((L["seq"], int(L["start"])))
        if k is None:
            continue
        sel.append(k)
        m = np.zeros((OUT_BINS, H, W), bool)
        for h, bxs in L.get("boxes", {}).items():
            for x0, y0, x1, y1 in bxs:
                m[int(h), int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
        masks[k] = m if m.any() else None
    sel = np.array(sel)
    sdt = np.stack([ds.seqs[ds.idx[i][0]].strike_dt[ds.idx[i][1] + IN_BINS:ds.idx[i][1] + IN_BINS + OUT_BINS]
                    for i in sel])
    return sel, ((sdt >= 0) & (sdt < 0.03)).any(1), masks


def load_model(run, dev):
    cfg = json.load(open(RUNS / run / "config.json"))
    m = make_model(cfg).to(dev).eval()
    m.load_state_dict(torch.load(RUNS / run / "model.pt", map_location=dev))
    return m, cfg


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--split", default="test")
    ap_.add_argument("--labels", default="synthetic")
    ap_.add_argument("--family", nargs="*", default=["A", "B", "C", "E", "AL", "BL", "CL", "EL"])
    ap_.add_argument("--n", type=int, default=None)
    a = ap_.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.load(open(ROOT.parent / "configs/split.json"))
    norm = get_norm(split, CACHE / "norm_split.json")
    seed = 2000 if a.split == "test" else 1000
    base = GyroWindows(CACHE, split[a.split], norm, "none", stride=5, seed=seed)
    if a.labels == "synthetic":
        sel, near, objs = synthetic_set(base, a.n or (6000 if a.split == "test" else 2000))
        lab_tag = "synthetic"
        masks = None
    else:
        labels = json.load(open(a.labels))
        sel, near, masks = real_set(base, labels)
        objs = {int(i): None for i in sel}
        lab_tag = Path(a.labels).stem
    has = np.array([(objs[int(i)] is not None) if masks is None else (masks[int(i)] is not None) for i in sel])
    print(f"{a.split} {lab_tag}: {len(sel)} windows, {has.sum()} with an object, {near.sum()} near-strike", flush=True)

    for fam in a.family:
        runs = sorted(p.name for p in RUNS.glob(f"{fam}_s[0-9]") if (p / "model.pt").exists())
        models = [load_model(r, dev) for r in runs]
        cond, fmt = models[0][1]["cond"], models[0][1].get("cond_format", "flat")
        ds = GyroWindows(CACHE, split[a.split], norm, cond, stride=5, seed=seed, cond_format=fmt)
        names = [f"dev_s{k}" for k in range(len(models))] + ["dev_ens"] + [f"pear_k{K}" for K in KS]
        wscore = {k: np.zeros(len(sel)) for k in names}
        pap = {k: np.full(len(sel), np.nan) for k in names}
        calib = []  # val only: (mu, var, y) samples for reliability
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for b0 in range(0, len(sel), 32):
                ids = sel[b0:b0 + 32]
                bt = [ds[int(i)] for i in ids]
                x = torch.stack([d["x"] for d in bt]).to(dev).float()
                y = torch.stack([d["y"] for d in bt]).to(dev).float()
                c = torch.stack([d["c"] for d in bt]).to(dev)
                lams = []
                for m, _ in models:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        lams.append(torch.exp(m(torch.log1p(x), c).float().clamp(-12, 8)).float())
                lams = torch.stack(lams)  # (S,B,5,2,H,W)
                obj = torch.zeros_like(y)
                lab = torch.zeros(len(ids), OUT_BINS, H, W, dtype=torch.bool, device=dev)
                for k, i in enumerate(ids):
                    if masks is None and objs[int(i)] is not None:
                        obj[k] = torch.from_numpy(objs[int(i)].astype(np.float32)).to(dev)
                        lab[k] = obj[k].sum(1) > 0
                    elif masks is not None and masks[int(i)] is not None:
                        lab[k] = torch.from_numpy(masks[int(i)]).to(dev)
                yo = y + obj
                mu, var = lams.mean(0), lams.var(0, unbiased=True) if len(lams) > 1 else torch.zeros_like(lams[0])
                maps = {f"dev_s{k}": deviance(yo, lams[k]).sum(2) for k in range(len(lams))}
                maps["dev_ens"] = deviance(yo, mu).sum(2)
                for K in KS:
                    maps[f"pear_k{K}"] = ((yo - mu) ** 2 / (mu + K * var + 1e-6)).sum(2)
                labf = lab.flatten(1).cpu().numpy()
                for k_, mp in maps.items():
                    fl = mp.flatten(1)
                    wscore[k_][b0:b0 + len(ids)] = fl.topk(TOPK, 1).values.sum(1).cpu().numpy()
                    fn = fl.cpu().numpy()
                    for j in range(len(ids)):
                        if labf[j].any():
                            pap[k_][b0 + j] = ap(fn[j], labf[j])
                if a.split == "val" and masks is None:
                    clean_ = ~(obj.sum((1, 2, 3, 4)) > 0)
                    if clean_.any():
                        m_, v_, y_ = mu[clean_].flatten(), var[clean_].flatten(), y[clean_].flatten()
                        pick = torch.from_numpy(rng.choice(len(m_), min(len(m_), 20000), replace=False)).to(dev)
                        calib.append(torch.stack([m_[pick], v_[pick], y_[pick]], 1).cpu().numpy())
        np.savez_compressed(OUT / f"{lab_tag}_{a.split}_{fam}.npz", sel=sel, near=near, has=has, runs=np.array(runs),
                            score_names=np.array(names), wscore=np.stack([wscore[k] for k in names]),
                            pixel_ap=np.stack([pap[k] for k in names]),
                            seq=np.array([base.idx[i][0] for i in sel]), start=np.array([base.idx[i][1] for i in sel]),
                            calib=np.concatenate(calib) if calib else np.zeros((0, 3)))
        print(fam, runs, "done", flush=True)


if __name__ == "__main__":
    main()
