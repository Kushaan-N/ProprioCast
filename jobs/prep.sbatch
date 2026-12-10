#!/bin/bash
#SBATCH --job-name=proprio-prep
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=06:00:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
# Phase 0 checks + Phase 1 cache for every fully downloaded sequence not processed yet.
set -euo pipefail
hostname; date
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
which python && python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
RAW=/scratch4/workspace/knaskar_umass_edu-proprio/raw
CACHE=/scratch4/workspace/knaskar_umass_edu-proprio/cache
for d in "$RAW"/*/; do
  n=$(basename "$d")
  [ -f "$d/.done" ] || continue
  [ -f "results/phase0/$n.json" ] || python -u scripts/phase0_sequence.py "$d" | tail -4
  [ -f "$CACHE/$n/meta.json" ] || python -u src/preprocess.py "$d" | tail -1
done
date
