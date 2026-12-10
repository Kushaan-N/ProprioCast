#!/bin/bash
#SBATCH --job-name=cear-download
#SBATCH --output=/scratch4/workspace/knaskar_umass_edu-proprio/logs/%x-%j.out
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=cpu
# Long-running but nearly idle: retries Google Drive quota errors every 20 min.
set -euo pipefail
hostname; date
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
which python && python --version
cd /work/pi_donghyunkim_umass_edu/kushaan/ProprioCast
python -u scripts/download_cear.py configs/cear_manifest.csv /scratch4/workspace/knaskar_umass_edu-proprio/raw --max-hours 47
date
