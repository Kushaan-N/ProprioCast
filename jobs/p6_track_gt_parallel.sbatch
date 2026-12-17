#!/bin/bash
#SBATCH --job-name=p6-track-gt
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=08:00:00
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
# Phase 6 weakness-3 fix: ground-truth-scored tracking (src/p6_tracking_gt.py), one process per predictor in $1.
set -euo pipefail
hostname; date
W=/scratch4/workspace/knaskar_umass_edu-proprio
source $W/venv/bin/activate
which python && python --version
export PYTHONPATH=$W/p6libs OMP_NUM_THREADS=1
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
while read -r PRED; do
  [ -f results/phase6/tracking_gt/${PRED}.npz ] && continue
  python -u src/p6_tracking_gt.py --pred "$PRED" > $W/logs/p6-track-gt-${PRED}.log 2>&1 &
done < "$1"
wait
date
