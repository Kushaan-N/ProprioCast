"""Phase 6.1 verifier on the tracking contrasts (scripts/p6_tracking_analyze.py outputs).

Criterion (from the Phase 6 task specification): a body-conditioned cleaner (B or C) beats BOTH the events-only cleaner (A)
and the timing-shuffled cleaner (E) in the 0-30 ms post-strike window, with the sequence-resampled 95% CI excluding
0, and the per-environment near-strike CI excluding 0 in the same direction in at least 3 of 4 test environments.
Checked per cleaning kind (sub, mask, keep) and metric (loss = track-loss rate, fb = forward-backward error).
Also reports whether each cleaner beats no cleaning (raw) near strikes and elsewhere.

Sign: estimate > 0 means the first-named condition is better (lower loss / error).
Outputs: results/phase6/tracking/verifier.csv, verifier_vs_raw.csv

usage: python scripts/p6_tracking_verify.py
"""
from pathlib import Path

import pandas as pd

TR = Path(__file__).resolve().parents[1] / "results/phase6/tracking"


def main():
    c = pd.read_csv(TR / "test_contrasts.csv")
    e = pd.read_csv(TR / "test_per_env.csv")
    seq = c[c["resample"] == "sequence"]
    rows = []
    for kind in ("sub", "mask", "keep"):
        for metric in ("loss", "fb"):
            for x in ("B", "C"):
                r = {"kind": kind, "metric": metric, "cleaner": x}
                ok_all = True
                for y in ("A", "E"):
                    name = f"{x}:{kind} vs {y}:{kind}"
                    s = seq[(seq.contrast == name) & (seq.metric == metric) & (seq.region == "near")].iloc[0]
                    pe = e[(e.contrast == name) & (e.metric == metric) & (e.region == "near")]
                    n_env = int((pe.ci_lo > 0).sum())
                    sig = bool(s.ci_lo > 0)
                    r.update({f"vs_{y}_near": s.estimate, f"vs_{y}_ci_lo": s.ci_lo, f"vs_{y}_ci_hi": s.ci_hi,
                              f"vs_{y}_seq_ci_excludes_0_positive": sig, f"vs_{y}_envs_positive": n_env,
                              f"vs_{y}_envs_total": int(len(pe))})
                    ok_all &= sig and n_env >= 3
                r["passes"] = ok_all
                rows.append(r)
    v = pd.DataFrame(rows)
    v.to_csv(TR / "verifier.csv", index=False)
    raw = []
    for kind in ("sub", "mask", "keep"):
        for x in ("A", "B", "C", "E", "geo"):
            for metric in ("loss", "fb"):
                for reg in ("near", "else"):
                    s = seq[(seq.contrast == f"{x}:{kind} vs raw") & (seq.metric == metric) & (seq.region == reg)]
                    if len(s):
                        s = s.iloc[0]
                        raw.append({"cleaner": f"{x}:{kind}", "metric": metric, "region": reg,
                                    "gain_vs_raw": s.estimate, "ci_lo": s.ci_lo, "ci_hi": s.ci_hi})
    pd.DataFrame(raw).to_csv(TR / "verifier_vs_raw.csv", index=False)
    pd.set_option("display.width", 250)
    print(v.round(5).to_string(index=False))
    print(pd.DataFrame(raw).round(5).to_string(index=False))
    print("ANY PASS:", bool(v.passes.any()))


if __name__ == "__main__":
    main()
