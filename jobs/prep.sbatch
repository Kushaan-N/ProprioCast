#!/bin/bash
#SBATCH --job-name=proprio-prep
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%A_%a.out
#SBATCH --array=0-7%8
#SBATCH --time=06:00:00
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
# Array task k of 8 handles every 8th sequence. Phase 0 checks + Phase 1 cache for every fully downloaded sequence not processed yet.
set -euo pipefail
hostname; date
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
which python && python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
RAW=/scratch4/workspace/knaskar_umass_edu-proprio/raw
CACHE=/scratch4/workspace/knaskar_umass_edu-proprio/cache
i=0
for d in "$RAW"/*/; do
  n=$(basename "$d")
  i=$((i+1)); [ $(( (i-1) % 8 )) -eq "${SLURM_ARRAY_TASK_ID:-0}" ] || continue
  [ -f "$d/.done" ] || continue
  [ -f "results/phase0/$n.json" ] || python -u scripts/phase0_sequence.py "$d" | tail -4
  [ -f "$CACHE/$n/meta.json" ] || python -u src/preprocess.py "$d" | tail -1
done
date
