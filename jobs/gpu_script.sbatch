#!/bin/bash
#SBATCH --job-name=proprio-gpu
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=02:00:00
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=sm_80
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# Run one evaluation-only python script on a GPU, e.g. sbatch jobs/gpu_script.sbatch src/geo_baseline.py
set -euo pipefail
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
which python && python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
python -u "$@"
date
