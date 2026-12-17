"""Phase 6 fix for weakness 1 (only 4 test environments): evaluate the existing checkpoints, unchanged, on the 26
sequences that configs/split.json excluded from every split (no model was trained, tuned or selected on them):
  - 16 backflip sequences in 8 environments never seen in training (env1..env8; out-of-distribution motion with
    large landing impacts),
  - 10 blinking-light sequences (classroom, kitchen, mocap1..3; a lighting condition never seen in training).
Same windows as the test evaluation (stride 5, seed 2000), same normalization (train split), same tau (from val).
Writes $RUNS/<run>/eval_excluded.npz (a new file; eval_test.npz is untouched).

usage: python src/p6_eval_excluded.py A_s0 B_s0 ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import EventWindows  # noqa: E402
from train import CACHE, ROOT, RUNS, evaluate, get_norm, make_model  # noqa: E402


def main():
    split = json.load(open(ROOT / "configs/split.json"))
    names = split["excluded"]
    norm = get_norm(split, CACHE / "norm_split.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    for r in sys.argv[1:]:
        run = RUNS / r
        out = run / "eval_excluded.npz"
        if out.exists():
            print("exists", out, flush=True)
            continue
        cfg = json.load(open(run / "config.json"))
        ds = EventWindows(CACHE, names, norm, cfg["cond"], stride=5, seed=2000,
                          cond_format=cfg.get("cond_format", "flat"))
        model = make_model(cfg).to(dev).eval()
        model.load_state_dict(torch.load(run / "model.pt", map_location=dev))

        def predict(bt):
            x = torch.log1p(bt["x"].to(dev, non_blocking=True).float())
            with torch.autocast("cuda", dtype=amp, enabled=dev.type == "cuda"):
                return torch.exp(model(x, bt["c"].to(dev)).float().clamp(-12, 8))

        with torch.no_grad():
            ev = evaluate(predict, ds, dev)
        ti = int(np.load(run / "eval_test.npz")["tau_idx"])
        np.savez_compressed(out, **ev, tau_idx=ti, seq_names=np.array(names))
        print(r, "windows", len(ds), "nll", float(ev["nll"].mean()), flush=True)


if __name__ == "__main__":
    main()
