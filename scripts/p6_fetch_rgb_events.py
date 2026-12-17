"""Phase 6 weakness-2 fix, step 1: download full-rate (60 Hz) RealSense RGB frames around each manually labelled
real moving-object event (results/phase6/real_imo/labels_events.csv), 0.5 s before to 0.5 s after the event's bins,
for the independent detector check in src/p6_imo_verify_events.py. Small: a few hundred frames per event.

Output: $W/raw/<seq>/rgb_events/<E#>/*_rgb.png

usage: python scripts/p6_fetch_rgb_events.py
"""
import csv
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import download_cear as dc  # noqa: E402

W = Path("/scratch4/workspace/knaskar_umass_edu-proprio")
CACHE = W / "cache"
RS_OFFSET_US = 4611  # RealSense -> event clock (CEAR calibration page)
PAD_US = 500_000


def main():
    ids = {r["name"]: r["drive_id"] for r in csv.DictReader(open(ROOT / "configs/cear_manifest.csv"))}
    evs = list(csv.DictReader(open(ROOT / "results/phase6/real_imo/labels_events.csv")))
    s = requests.Session()
    dc.CHUNK = 256 << 10
    by_seq = {}
    for e in evs:
        by_seq.setdefault(e["seq"], []).append(e)
    for seq, es in by_seq.items():
        tb = np.load(CACHE / seq / "proprio.npz")["t_bins"]
        f = io.BufferedReader(dc.HttpRangeFile(dc.URL.format(id=ids[seq]), s), buffer_size=1 << 18)
        zf = zipfile.ZipFile(f)
        rgb = [i for i in zf.infolist() if Path(i.filename).parent.name == "rgb" and i.filename.endswith("_rgb.png")]
        t_rgb = np.array([int(Path(i.filename).name.split("_")[0]) for i in rgb], np.int64) + RS_OFFSET_US
        for e in es:
            lo, hi = (int(x) for x in e["bins"].split("-"))
            t0, t1 = tb[lo] - PAD_US, tb[hi] + 10_000 + PAD_US
            dst = W / "raw" / seq / "rgb_events" / e["event"]
            dst.mkdir(parents=True, exist_ok=True)
            sel = [m for m, t in zip(rgb, t_rgb) if t0 <= t <= t1]
            for m in sel:
                target = dst / Path(m.filename).name
                if target.exists() and target.stat().st_size == m.file_size:
                    continue
                for attempt in range(12):  # Drive returns transient 503s; back off and retry
                    try:
                        with zf.open(m) as src:
                            target.write_bytes(src.read())
                        break
                    except dc.QuotaError:
                        print("503, retry", attempt, flush=True)
                        time.sleep(30 * (attempt + 1))
                else:
                    raise RuntimeError(f"gave up on {m.filename}")
            print(seq, e["event"], len(sel), "frames", flush=True)


if __name__ == "__main__":
    main()
