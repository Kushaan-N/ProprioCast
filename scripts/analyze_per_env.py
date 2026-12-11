"""Per-test-environment relative contrasts (% NLL/MSE reduction near strikes vs elsewhere), seed-averaged.

Checks whether pooled Phase 4 contrasts are driven by one environment. Writes results/phase4/per_env_contrasts.csv.
usage: python scripts/analyze_per_env.py [suffix]   (e.g. 2 or L for the v2 / large runs)
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from analyze import load, RUNS
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
d={r:[load(RUNS/f"{r}{SUF}_s{s}") for s in range(3)] for r in "ABCDE"}
names=d["A"][0][1]; base=d["A"][0][0]
env=np.array([str(n).split("_")[0] for n in names])[base.seq.values.astype(int)]
avg=lambda r,m: np.mean([x[0][m].values for x in d[r]],0)
rows=[]
for x,y in [("B","A"),("C","B"),("D","C"),("E","A")]:
    for m in ("nll","mse"):
        diff=avg(y,m)-avg(x,m); ref=avg(y,m)
        for e in sorted(set(env)):
            k=env==e
            n=k&base.near.values; o=k&~base.near.values
            rows.append(dict(c=f"{x}-{y}",m=m,env=e,rel_near=100*diff[n].sum()/ref[n].sum(),rel_else=100*diff[o].sum()/ref[o].sum()))
r=pd.DataFrame(rows); r["near_minus_else"]=r.rel_near-r.rel_else
print(r.round(2).to_string())
r.round(3).to_csv(Path(__file__).resolve().parents[1] / ("results/phase4/per_env_contrasts.csv" if not SUF else f"results/phase5/per_env_contrasts_{SUF}.csv"),index=False)
