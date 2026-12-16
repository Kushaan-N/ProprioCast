#!/bin/bash
#SBATCH --job-name=p6-predict
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=06:00:00
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=sm_80
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# Phase 6.1 stage 1: horizon-10 ms rate predictions for every val/test bin, for each predictor given as arguments.
# Finished predictors are skipped (marker .done), so a requeued job resumes.
set -euo pipefail
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv
W=/scratch4/workspace/knaskar_umass_edu-proprio
source $W/venv/bin/activate
export PYTHONPATH=$W/p6libs OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
which python && python --version
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
for p in "$@"; do for s in val test; do python -u src/p6_tracking.py --pred $p --split $s --stage predict; echo "$p $s predicted"; done; done
date
