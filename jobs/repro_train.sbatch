#!/bin/bash
#SBATCH --job-name=p6-repro-train
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=08:00:00
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=sm_80
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# Phase 6 reproducibility check, step 2: train one run from the fresh clone, fresh venv and rebuilt cache
# (normalization recomputed, since the new cache has no norm file). usage: sbatch jobs/repro_train.sbatch A 0
set -euo pipefail
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv
W=/scratch4/workspace/knaskar_umass_edu-proprio
source $W/venv-clean/bin/activate
which python && python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" PROPRIO_CACHE=$W/repro/cache PROPRIO_RUNS=$W/repro/runs
cd $W/repro/ProprioCast
python -u src/train.py --config configs/runs/$1.yaml --seed $2
date
