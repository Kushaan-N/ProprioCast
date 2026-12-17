"""Phase 6 weakness-2 fix, step 3: a blinded labelling kit for an independent HUMAN annotator, and its scorer.

The two automatic checks (src/p6_imo_rgb_labels.py, src/p6_imo_verify_events.py) are independent of the event
stream but are not people. This kit lets someone who has not seen my labels redo them blind.

make : samples test windows (seed 0) from my labels: 40 positives, 30 hard negatives, 30 flicker negatives,
       60 random negatives, plus every positive of the automatic RGB labeller (labels_rgbdet.json, if present),
       shuffles them under random ids, and writes for each a sheet (input bins 0, 5, 9 and the 5 target bins as
       event images, ON red / OFF blue, plus the nearest RGB frame if one is on disk).
       Writes human_kit/README.md (instructions), form.csv (to fill in), key.json (answers; do not show the annotator)
       and sheets/<id>.png (not committed; regenerate with this script).
score: reads the filled form.csv; Cohen's kappa of moving-object yes/no vs my labels and vs the RGB labeller,
       and per-kind agreement. Writes human_kit/agreement_human.csv.

usage: python scripts/p6_imo_human_kit.py make
       python scripts/p6_imo_human_kit.py score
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
sys.path.insert(0, str(ROOT / "scripts"))
from p6_imo_agreement import kappa  # noqa: E402

W = Path("/scratch4/workspace/knaskar_umass_edu-proprio")
D = ROOT / "results/phase6/real_imo"
K = D / "human_kit"
N = {"positive": 40, "hard_negative": 30, "flicker_negative": 30, "random_negative": 60}
RS_OFFSET_US = 4611

README = """# Blind moving-object labelling kit

You are checking short clips from an event camera on a walking quadruped robot. Do not look at `key.json`.

Each `sheets/<id>.png` shows one 150 ms clip:
- Top row: 3 of the 10 input bins (10 ms each). Bottom row: the 5 target bins.
- Red = brightness increase (ON) events, blue = decrease (OFF) events. Last panel: the nearest RGB frame, if any.

For each id in `form.csv`, fill in `moving_object`:
- `yes`: something in the scene moves on its own or is thrown (a ball, a person, a door), visible in the target bins.
- `no`: only the static scene moving because the camera moves, or nothing.
- `unsure`: cannot tell.

Do not count a light that blinks without moving (flicker). Optionally give a box on the 160x120 event grid
(`x0,y0,x1,y1`) around the object in the target bins, and add notes.

Then run `python scripts/p6_imo_human_kit.py score`.
"""


def sheet(seq, start, out, rgb_dirs):
    ev = np.load(W / "cache" / seq / "events.npy", mmap_mode="r")
    tb = np.load(W / "cache" / seq / "proprio.npz")["t_bins"]
    bins = [start, start + 5, start + 9] + [start + 10 + h for h in range(5)]
    fig, ax = plt.subplots(2, 5, figsize=(12, 4.4))
    for k, b in enumerate(bins):
        a = ax[0, k] if k < 3 else ax[1, k - 3]
        f = np.asarray(ev[b], np.float32)
        img = np.stack([np.clip(f[0] / 2, 0, 1), np.zeros_like(f[0]), np.clip(f[1] / 2, 0, 1)], -1)
        a.imshow(img, interpolation="nearest")
        a.set_title(("input" if k < 3 else "target") + f" bin {b - start}", fontsize=8)
    t_mid = tb[start + 12] + 5_000
    best = None
    for d in rgb_dirs:
        for p in d.glob("*_rgb.png") if d.exists() else []:
            dt = abs(int(p.name.split("_")[0]) + RS_OFFSET_US - t_mid)
            if best is None or dt < best[0]:
                best = (dt, p)
    a = ax[0, 3]
    if best is not None and best[0] < 150_000:
        a.imshow(plt.imread(best[1]))
        a.set_title(f"RGB ({best[0] / 1e3:.0f} ms away)", fontsize=8)
    ax[0, 4].axis("off")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def make():
    rng = np.random.default_rng(0)
    mine = json.load(open(D / "labels.json"))
    items = []
    for kind, n in N.items():
        pool = [L for L in mine if L["kind"] == kind]
        pick = rng.choice(len(pool), min(n, len(pool)), replace=False)
        items += [{"seq": pool[i]["seq"], "start": int(pool[i]["start"]), "source": "manual", "manual_kind": kind}
                  for i in pick]
    if (D / "labels_rgbdet.json").exists():
        items += [{"seq": L["seq"], "start": int(L["start"]), "source": "rgbdet", "manual_kind": None}
                  for L in json.load(open(D / "labels_rgbdet.json")) if L["kind"] == "positive"]
    seen, uniq = set(), []
    for it in items:
        if (it["seq"], it["start"]) not in seen:
            seen.add((it["seq"], it["start"]))
            uniq.append(it)
    order = rng.permutation(len(uniq))
    (K / "sheets").mkdir(parents=True, exist_ok=True)
    key = {}
    for n, i in enumerate(order):
        it = uniq[i]
        cid = f"c{n:03d}"
        key[cid] = it
        rd = [W / "raw" / it["seq"] / "rgb"] + sorted((W / "raw" / it["seq"] / "rgb_events").glob("E*"))
        sheet(it["seq"], it["start"], K / "sheets" / f"{cid}.png", rd)
    json.dump(key, open(K / "key.json", "w"), indent=1)
    pd.DataFrame({"id": sorted(key), "moving_object": "", "x0": "", "y0": "", "x1": "", "y1": "",
                  "notes": ""}).to_csv(K / "form.csv", index=False)
    (K / "README.md").write_text(README)
    print(len(key), "items")


def score():
    key = json.load(open(K / "key.json"))
    f = pd.read_csv(K / "form.csv", dtype=str).fillna("")
    f = f[f.moving_object.str.lower().isin(["yes", "no"])]
    rgb = {}
    if (D / "labels_rgbdet.json").exists():
        rgb = {(L["seq"], int(L["start"])): L["kind"] for L in json.load(open(D / "labels_rgbdet.json"))}
    mine = {(L["seq"], int(L["start"])): L["kind"] for L in json.load(open(D / "labels.json"))}
    rows = []
    for _, r in f.iterrows():
        it = key[r.id]
        k = (it["seq"], it["start"])
        rows.append({"id": r.id, "human": r.moving_object.lower() == "yes",
                     "manual": mine.get(k) == "positive" if k in mine else None,
                     "manual_kind": mine.get(k), "rgbdet": (rgb[k] == "positive") if k in rgb else None})
    df = pd.DataFrame(rows)
    out = []
    for ref in ("manual", "rgbdet"):
        m = df[ref].notna()
        if m.sum():
            out.append({"reference": ref, "n": int(m.sum()),
                        "agreement": float((df.human[m] == df[ref][m].astype(bool)).mean()),
                        "kappa": kappa(list(df.human[m]), list(df[ref][m].astype(bool)))})
    for kind, g in df[df.manual_kind.notna()].groupby("manual_kind"):
        out.append({"reference": f"manual:{kind}", "n": len(g), "human_yes_rate": float(g.human.mean()),
                    "kappa": np.nan})
    pd.DataFrame(out).to_csv(K / "agreement_human.csv", index=False)
    print(pd.DataFrame(out))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
