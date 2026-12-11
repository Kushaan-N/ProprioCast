#!/bin/bash
#SBATCH --job-name=cear-depth
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=cpu
#SBATCH --array=0-3
# Every 6th RealSense depth frame (~5 Hz) for the val + test sequences; array task k takes every 4th sequence.
set -euo pipefail
hostname; date
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
SEQS=$(python -c "import json; s=json.load(open('configs/split.json')); n=s['val']+s['test']; print(','.join(n[${SLURM_ARRAY_TASK_ID}::4]))")
echo "$SEQS"
python -u scripts/download_cear.py configs/cear_manifest.csv /scratch4/workspace/knaskar_umass_edu-proprio/raw --only "$SEQS" --depth-every 6 --max-hours 11
date
