# ProprioCast

Does proprioception (IMU, joint encoders) improve short-horizon event-camera prediction on a
legged robot, especially around footstrikes? Data: CEAR (Mini Cheetah, DVXplorer Lite).

Status and findings: see `REPORT.md`.

## Layout

| path | what |
|---|---|
| `src/cear_io.py` | raw readers (aedat4 via dv-processing, vectornav.txt, mini_cheetah_joint.txt), clock offsets |
| `src/footstrike.py` | IMU footstrike detector, joint-FK touchdown proxy, joint impact lag check |
| `src/preprocess.py` | per-sequence cache: 10 ms event count maps (2×120×160, uint8 memmap), causal proprio, footstrike timing, gait labels |
| `src/data.py` | windowed dataset (10 in / 5 out bins), conditioning variants A–E, train-only normalization |
| `src/model.py` | SimVP-gSTA (vendored from OpenSTL) + FiLM conditioning |
| `src/train.py` | training (Poisson NLL), val threshold calibration, test evaluation |
| `src/baselines.py` | repeat-last and mean-of-inputs baselines |
| `scripts/download_cear.py` | downloads only needed members of each Drive zip via HTTP range reads |
| `scripts/phase0_sequence.py`, `scripts/phase0_report.py` | Phase 0 checks and figures |
| `scripts/plot_window.py` | Phase 1 gate figure |
| `scripts/make_split.py` | environment-level split |
| `scripts/analyze.py` | Phase 2/4 analysis and figures from cached eval files |
| `configs/runs/{A..E}.yaml` | one config per run; identical except `cond` |
| `jobs/*.sbatch` | SLURM jobs (download, prep, train) |

Large artifacts live in the scratch workspace `/scratch4/workspace/knaskar_umass_edu-proprio`
(`raw/`, `cache/`, `runs/`, `venv/`). Small results (json/csv/png) are in `results/`.

## Reproduce

```bash
source /scratch4/workspace/knaskar_umass_edu-proprio/venv/bin/activate
sbatch jobs/download.sbatch                    # raw data (Google Drive, retries on quota)
sbatch jobs/prep.sbatch                        # Phase 0 per-sequence checks + Phase 1 cache
python scripts/phase0_report.py <seq>          # Phase 0 figures/tables
python scripts/make_split.py                   # configs/split.json
for r in A B C D E; do for s in 0 1 2; do sbatch jobs/train.sbatch configs/runs/$r.yaml $s; done; done
python src/baselines.py                         # (GPU job or CPU)
python scripts/analyze.py                       # Phase 4 tables + figures
```
