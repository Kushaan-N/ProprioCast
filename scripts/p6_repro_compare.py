"""Phase 6 audit item 10: compare the clean reproduction (fresh clone, venv from requirements.txt, cache rebuilt
from raw, normalization recomputed; jobs/repro_prep.sbatch, jobs/repro_train.sbatch) with the original artifacts.

Compares byte-for-byte every cached sequence file of the 40 split sequences and the normalization file, and the
test metrics, weights and B-vs-A NLL difference for seed 0. Output: results/phase6/repro/repro.json

usage: python scripts/p6_repro_compare.py
"""
import filecmp
import hashlib
import json
from pathlib import Path

W = Path("/scratch4/workspace/knaskar_umass_edu-proprio")
ROOT = Path(__file__).resolve().parents[1]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    split = json.load(open(ROOT / "configs/split.json"))
    names = split["train"] + split["val"] + split["test"]
    cache = {}
    for n in names:
        for f in ("events.npy", "proprio.npz"):
            cache[f"{n}/{f}"] = filecmp.cmp(W / "cache" / n / f, W / "repro/cache" / n / f, shallow=False)
    norm_same = filecmp.cmp(W / "cache/norm_split.json", W / "repro/cache/norm_split.json", shallow=False)
    runs = {}
    for r in ("A_s0", "B_s0"):
        o = json.load(open(W / "runs" / r / "summary.json"))
        n = json.load(open(W / "repro/runs" / r / "summary.json"))
        runs[r] = {"original": o, "reproduced": n, "weights_md5_original": md5(W / "runs" / r / "model.pt"),
                   "weights_md5_reproduced": md5(W / "repro/runs" / r / "model.pt"),
                   "abs_diff_test_nll": abs(o["test_nll"] - n["test_nll"])}
    res = {"cache_files_compared": len(cache), "cache_files_identical": int(sum(cache.values())),
           "cache_files_different": [k for k, v in cache.items() if not v], "norm_identical": norm_same,
           "runs": runs,
           "B_minus_A_test_nll_original": runs["B_s0"]["original"]["test_nll"] - runs["A_s0"]["original"]["test_nll"],
           "B_minus_A_test_nll_reproduced": runs["B_s0"]["reproduced"]["test_nll"] - runs["A_s0"]["reproduced"]["test_nll"],
           "environment": "fresh git clone at 678fe80, venv built from requirements.txt ($W/venv-clean), new cache dir"}
    out = ROOT / "results/phase6/repro"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "repro.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
