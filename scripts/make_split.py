"""Write configs/split.json from the sequences present in the cache.

Split by ENVIRONMENT so test scenes are never seen in training:
  test : lab2, kitchen, home2, classroom
  val  : home1
  train: everything else (dininghall, CSbuilding, LGRCbuilding, learningcenter, lab1, mocap1-3)
mocap1/2/3 are kept together (same capture room) in train.
Excluded from modeling: *_blinking_* (flickering lights create events not caused by
ego-motion, violating the premise) and backflip sequences (no steady gait).
"""
import json
import os
from pathlib import Path

CACHE = Path(os.environ.get("PROPRIO_CACHE", "/scratch4/workspace/knaskar_umass_edu-proprio/cache"))
ROOT = Path(__file__).resolve().parents[1]
TEST = {"lab2", "kitchen", "home2", "classroom"}
VAL = {"home1"}

names = sorted(p.parent.name for p in CACHE.glob("*/meta.json"))
split = {"train": [], "val": [], "test": [], "excluded": []}
for n in names:
    m = json.loads((CACHE / n / "meta.json").read_text())
    if m["kind"] != "indoor" or m["light"] == "blinking":
        split["excluded"].append(n)
        continue
    env = m["env"]
    split["test" if env in TEST else "val" if env in VAL else "train"].append(n)
dur = {k: round(sum(json.loads((CACHE / n / "meta.json").read_text())["duration_s"] for n in v) / 60, 1)
       for k, v in split.items()}
split["minutes"] = dur
split["rule"] = __doc__.strip().splitlines()[0]
(ROOT / "configs" / "split.json").write_text(json.dumps(split, indent=1))
print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in split.items()}, indent=1))
