"""Phase 6.2: build real moving-object labels from human annotations (protocol: results/phase6/real_imo/PROTOCOL.md).

Human input (pass 1, in EVENTS below): for each candidate clip judged to contain an independently moving object,
the sequence, the bin range in which the object is visible, and one or more regions of interest (ROI) on the
160x120 grid that contain its whole path (each ROI with its own bin range). Everything else is derived:
  per-bin box  : bounding box (+1 px) of all 8-connected components of >= 4 active pixels (either polarity) inside
                 the ROIs active in that bin
  positive     : a stride-5 evaluation window whose target bins contain at least one per-bin box
  buffer       : windows within 20 bins of an event but without a box are dropped (not used as negatives)
  hard negative: every window of a candidate clip judged object-free (pass 1 verdicts in VERDICTS)
  random negative: 600 random stride-5 test windows at least 200 bins away from every candidate clip
Writes results/phase6/real_imo/labels.json (and labels_no_flicker.json without the flicker clips) plus counts.

usage: python scripts/p6_imo_labels.py [--pass2 results/phase6/real_imo/pass2.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import IN_BINS, OUT_BINS, WIN  # noqa: E402
from train import CACHE  # noqa: E402

OUT = ROOT / "results/phase6/real_imo"

# pass 1 annotations: (event id, sequence, [(bin_lo, bin_hi, x0, y0, x1, y1), ...], candidate clip ids)
EVENTS = [
    ("E1", "classroom_hdr_comb", [(1058, 1086, 0, 12, 155, 42)], [0]),
    ("E2", "classroom_hdr_trot", [(1056, 1088, 10, 20, 140, 48)], [33]),
    ("E3", "classroom_well-lit_comb", [(1109, 1137, 0, 10, 159, 40)], [37]),
    ("E4", "classroom_well-lit_trot", [(1090, 1123, 0, 10, 159, 52)], [38]),
    ("E5", "home2_well-lit_comb", [(1172, 1196, 60, 0, 159, 25), (1190, 1212, 10, 8, 75, 55)], [43, 44]),
    ("E6", "home2_well-lit_trot", [(1147, 1176, 20, 15, 150, 55)], [55]),
    ("E7", "kitchen_well-lit_comb", [(1115, 1147, 10, 20, 135, 48)], [65]),
    ("E8", "kitchen_well-lit_trot", [(1116, 1152, 10, 15, 150, 58)], [66]),
    ("E9", "lab2_well-lit_comb", [(1131, 1166, 0, 5, 159, 40)], [68]),
    ("E10", "lab2_well-lit_trot", [(709, 716, 0, 0, 20, 10)], [69]),
    ("E11", "lab2_well-lit_trot", [(734, 744, 120, 0, 159, 15)], [70]),
]
# pass 1 verdicts for the other candidate clips
FLICKER = [39, 40, 41, 42, 45, 46, 47, 48, 49, 50, 52, 53, 57, 58, 59, 60, 61, 62, 63, 64]  # static blinking spot, home2
UNSURE = [32, 51, 54, 56]  # sudden scene-wide onset / tiny spots / textured flicker: excluded from everything
# all remaining candidate clips (1-31, 34-36, 67): static bright structures in HDR scenes moving with ego-motion


def boxes_for(seq, rois, b):
    ev = np.load(CACHE / seq / "events.npy", mmap_mode="r")
    act = np.asarray(ev[b]).sum(0) > 0
    out = []
    for lo, hi, x0, y0, x1, y1 in rois:
        if not lo <= b <= hi:
            continue
        m = np.zeros_like(act)
        m[y0:y1 + 1, x0:x1 + 1] = act[y0:y1 + 1, x0:x1 + 1]
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        if n == 0:
            continue
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 4))
        if keep.any():
            ys, xs = np.nonzero(keep)
            out.append([max(int(xs.min()) - 1, 0), max(int(ys.min()) - 1, 0), min(int(xs.max()) + 1, 159),
                        min(int(ys.max()) + 1, 119)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=None, help="json with an EVENTS list to use instead (pass 2)")
    ap.add_argument("--out", default="labels")
    a = ap.parse_args()
    events = EVENTS if a.events is None else [tuple(e) for e in json.load(open(a.events))]
    cand = pd.read_csv(OUT / "candidates.csv")
    split = json.load(open(ROOT / "configs/split.json"))
    T = {n: np.load(CACHE / n / "events.npy", mmap_mode="r").shape[0] for n in split["test"]}
    labels, rows = [], []
    used = set()
    pos_clips = {c for e in events for c in e[3]}
    for eid, seq, rois, clips in events:
        lo = min(r[0] for r in rois)
        hi = max(r[1] for r in rois)
        for st in range((max(lo - IN_BINS - OUT_BINS - 20, 0) // 5) * 5, hi + 21, 5):
            if st + WIN > T[seq]:
                continue
            bx = {h: boxes_for(seq, rois, st + IN_BINS + h) for h in range(OUT_BINS)}
            bx = {str(h): v for h, v in bx.items() if v}
            used.add((seq, st))
            if bx:
                labels.append({"seq": seq, "start": st, "kind": "positive", "event": eid, "boxes": bx})
            # windows without a box near an event are a buffer: not used
        rows.append({"event": eid, "seq": seq, "bins": f"{lo}-{hi}",
                     "positive_windows": sum(L["event"] == eid for L in labels if L["kind"] == "positive")})
    for _, r in cand.iterrows():
        cid = int(r.clip_id)
        if cid in pos_clips or cid in UNSURE or (r.seq, int(r.start)) in used:
            continue
        kind = "flicker_negative" if cid in FLICKER else "hard_negative"
        labels.append({"seq": r.seq, "start": int(r.start), "kind": kind, "clip": cid, "boxes": {}})
        used.add((r.seq, int(r.start)))
    rng = np.random.default_rng(0)
    pool = []
    for n in split["test"]:
        cs = cand[cand.seq == n].start.values
        ev_b = [e for e in events if e[1] == n]
        for st in range(0, T[n] - WIN + 1, 5):
            if len(cs) and np.abs(cs - st).min() < 200:
                continue
            if any(abs(st - min(r[0] for r in e[2])) < 200 or abs(st - max(r[1] for r in e[2])) < 200 for e in ev_b):
                continue
            pool.append((n, st))
    for k in rng.choice(len(pool), 600, replace=False):
        n, st = pool[int(k)]
        labels.append({"seq": n, "start": int(st), "kind": "random_negative", "boxes": {}})
    json.dump(labels, open(OUT / f"{a.out}.json", "w"))
    json.dump([L for L in labels if L["kind"] != "flicker_negative"], open(OUT / f"{a.out}_no_flicker.json", "w"))
    kinds = pd.Series([L["kind"] for L in labels]).value_counts()
    print(pd.DataFrame(rows).to_string(), "\n", kinds.to_string())
    pd.DataFrame(rows).to_csv(OUT / f"{a.out}_events.csv", index=False)
    kinds.to_csv(OUT / f"{a.out}_counts.csv")


if __name__ == "__main__":
    main()
