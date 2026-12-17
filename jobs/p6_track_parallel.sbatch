#!/bin/bash
#SBATCH --job-name=p6-track-par
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=06:00:00
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
# Phase 6.1 stage 2 for many (pred, split) pairs at once: one single-threaded tracking process per line of $1.
set -euo pipefail
hostname; date
W=/scratch4/workspace/knaskar_umass_edu-proprio
source $W/venv/bin/activate
export PYTHONPATH=$W/p6libs OMP_NUM_THREADS=1
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
while read -r PRED SPLIT; do
  [ -f results/phase6/tracking/${PRED}_${SPLIT}.npz ] && continue
  python -u src/p6_tracking.py --pred "$PRED" --split "$SPLIT" --stage track > $W/logs/p6-track-${PRED}_${SPLIT}.log 2>&1 &
done < "$1"
wait
date
