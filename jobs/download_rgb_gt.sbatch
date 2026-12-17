#!/bin/bash
#SBATCH --job-name=cear-rgb-gt
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --array=0-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
# Finish every-15th-frame RealSense RGB (~4 Hz) for the test sequences that have Faster-LIO ground truth and whose
# RGB download was cut short (Phase 6 independent moving-object labeller). Resumes: existing frames are skipped.
set -euo pipefail
hostname; date
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
which python && python --version
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
SEQS=(classroom_well-lit_comb classroom_well-lit_trot lab2_hdr_comb lab2_hdr_trot lab2_well-lit_comb lab2_well-lit_trot)
python -u scripts/download_cear.py configs/cear_manifest.csv /scratch4/workspace/knaskar_umass_edu-proprio/raw --only "${SEQS[$SLURM_ARRAY_TASK_ID]}" --depth-every 15 --kind rgb --max-hours 11
date
