#!/bin/bash
#SBATCH --job-name=proprio-cpu
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=04:00:00
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Run one CPU python script, e.g. sbatch jobs/cpu_script.sbatch scripts/phase6_audit.py
set -euo pipefail
hostname; date
source "${PROPRIO_VENV:-/scratch4/workspace/knaskar_umass_edu-proprio/venv}/bin/activate"
which python && python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
python -u "$@"
date
