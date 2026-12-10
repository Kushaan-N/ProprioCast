#!/bin/bash
#SBATCH --job-name=proprio-train
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=04:00:00
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=sm_80
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# usage: sbatch jobs/train.sbatch <config.yaml> <seed> [extra args]
set -euo pipefail
hostname; date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
which python && python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
python -u src/train.py --config "$1" --seed "$2" "${@:3}"
date
