#!/bin/bash
#SBATCH --job-name=p6-track
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%A_%a.out
#SBATCH --time=08:00:00
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
# Phase 6.1 stage 2: cleaning + KLT tracking (CPU). Array task k runs line k of the task list given as $1
# (each line: "<pred> <split>").
set -euo pipefail
hostname; date
W=/scratch4/workspace/knaskar_umass_edu-proprio
source $W/venv/bin/activate
export PYTHONPATH=$W/p6libs OMP_NUM_THREADS=1
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
read -r PRED SPLIT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
echo "$PRED $SPLIT"
python -u src/p6_tracking.py --pred "$PRED" --split "$SPLIT" --stage track
date
