#!/bin/bash
#SBATCH --job-name=p6-repro-prep
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --array=0-7
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
# Phase 6 reproducibility check, step 1: rebuild the cache from raw data with a fresh clone and a fresh
# venv (built from requirements.txt) into a new cache directory. Array task k takes every 8th split sequence.
set -euo pipefail
hostname; date
W=/scratch4/workspace/knaskar_umass_edu-proprio
source $W/venv-clean/bin/activate
which python && python --version
export PROPRIO_CACHE=$W/repro/cache
cd $W/repro/ProprioCast
SEQS=$(python -c "import json; s=json.load(open('configs/split.json')); n=s['train']+s['val']+s['test']; print(' '.join(n[${SLURM_ARRAY_TASK_ID}::8]))")
for n in $SEQS; do python -u src/preprocess.py $W/raw/$n | tail -1; done
date
