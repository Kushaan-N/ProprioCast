#!/bin/bash
# Copy finished Modal run directories (from volume proprio-runs) into $PROPRIO_RUNS on the cluster.
# usage: bash jobs/modal_fetch.sh C2_s0 D2_s1 ...
set -euo pipefail
MODAL=${MODAL:-/scratch4/workspace/knaskar_umass_edu-proprio/venv-modal/bin/modal}
RUNS=${PROPRIO_RUNS:-/scratch4/workspace/knaskar_umass_edu-proprio/runs}
for r in "$@"; do
  mkdir -p "$RUNS/$r"
  for f in config.json norm.json log.csv summary.json eval_val.npz eval_test.npz model.pt; do
    "$MODAL" volume get --force proprio-runs "/$r/$f" "$RUNS/$r/$f" >/dev/null
  done
  echo "fetched $r"
done
