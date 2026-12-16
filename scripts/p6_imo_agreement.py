"""Phase 6.2: agreement between labeling pass 1 (scripts/p6_imo_labels.py) and the blind pass 2
(results/phase6/real_imo/pass2.json) on a random 20% of candidate clips.
Verdict agreement (4 classes and object vs not) with Cohen's kappa; for clips that are objects in both passes, mean
IoU of the derived per-bin label boxes over the bins where either pass has a box.
usage: python scripts/p6_imo_agreement.py -> results/phase6/real_imo/agreement.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p6_imo_labels import EVENTS, FLICKER, UNSURE, boxes_for  # noqa: E402

D = ROOT / "results/phase6/real_imo"


def p1_verdict(cid):
    if any(cid in e[3] for e in EVENTS):
        return "object"
    return "flicker" if cid in FLICKER else "unsure" if cid in UNSURE else "static"


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    a, b = np.array(a), np.array(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def iou(b1, b2):
    if not b1 and not b2:
        return np.nan
    if not b1 or not b2:
        return 0.0
    def u(bs):
        return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
    x, y = u(b1), u(b2)
    iw, ih = max(0, min(x[2], y[2]) - max(x[0], y[0]) + 1), max(0, min(x[3], y[3]) - max(x[1], y[1]) + 1)
    inter = iw * ih
    ua = (x[2] - x[0] + 1) * (x[3] - x[1] + 1) + (y[2] - y[0] + 1) * (y[3] - y[1] + 1) - inter
    return inter / ua


def main():
    key = json.load(open(D / "pass2_key.json"))
    p2 = json.load(open(D / "pass2.json"))["items"]
    rows = []
    for item, k in key.items():
        v1, v2 = p1_verdict(k["clip"]), p2[item]["verdict"]
        r = {"item": item, "clip": k["clip"], "seq": k["seq"], "pass1": v1, "pass2": v2, "box_iou": np.nan}
        if v1 == "object" and v2 == "object":
            ev = next(e for e in EVENTS if k["clip"] in e[3])
            rois2 = [(k["bin0"] + lo, k["bin0"] + hi, x0, y0, x1, y1) for lo, hi, x0, y0, x1, y1 in p2[item]["rois"]]
            lo = min(min(r_[0] for r_ in ev[2]), min(r_[0] for r_ in rois2))
            hi = max(max(r_[1] for r_ in ev[2]), max(r_[1] for r_ in rois2))
            ious = [iou(boxes_for(k["seq"], ev[2], b), boxes_for(k["seq"], rois2, b)) for b in range(lo, hi + 1)]
            r["box_iou"] = float(np.nanmean(ious))
            r["bins_compared"] = int(np.isfinite(ious).sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    obj1, obj2 = (df.pass1 == "object").tolist(), (df.pass2 == "object").tolist()
    summ = pd.DataFrame([{"item": "SUMMARY", "n_items": len(df), "verdict_agreement_4class": float((df.pass1 == df.pass2).mean()),
                          "kappa_4class": kappa(df.pass1.tolist(), df.pass2.tolist()),
                          "object_agreement": float(np.mean(np.array(obj1) == np.array(obj2))),
                          "kappa_object": kappa(obj1, obj2), "mean_box_iou_objects": float(df.box_iou.mean())}])
    out = pd.concat([df, summ], ignore_index=True)
    out.to_csv(D / "agreement.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
