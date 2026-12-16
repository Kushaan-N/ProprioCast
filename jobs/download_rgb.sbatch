#!/bin/bash
#SBATCH --job-name=cear-rgb
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --array=0-3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
# Every 15th RealSense RGB frame (~2 Hz) for the test sequences, for the Phase 6 real moving-object search.
set -euo pipefail
hostname; date
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
SEQS=$(python -c "import json; s=json.load(open('configs/split.json')); n=s['test']; print(','.join(n[${SLURM_ARRAY_TASK_ID}::4]))")
echo "$SEQS"
python -u scripts/download_cear.py configs/cear_manifest.csv /scratch4/workspace/knaskar_umass_edu-proprio/raw --only "$SEQS" --depth-every 15 --kind rgb --max-hours 11
date
