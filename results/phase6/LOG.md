# Phase 6 log

Every Phase 6 result can be regenerated from the commands below.

Environment:
- Repo: `/work/pi_donghyunkim_umass_edu/kushaan/ProprioCast`.
- Scratch workspace: `W=/scratch4/workspace/knaskar_umass_edu-proprio`, holding `raw/`, `cache/`, `runs/` and the venvs.
- Job scripts: `jobs/gpu_script.sbatch` (1 GPU, sm_80, existing venv) and `jobs/cpu_script.sbatch` (CPU; set
  `PROPRIO_VENV` to switch venv).
- Commit hashes are the HEAD at submission. Scripts committed later carry their own commit in `git log`.

| date | command | commit | what changed | outcome |
|---|---|---|---|---|
| 2026-12-16 | `uv pip freeze` of `$W/venv` into `requirements.txt` | 678fe80 | Pinned environment for the clean reproduction | 74 packages |
| 2026-12-16 | `sbatch -J p6-audit jobs/cpu_script.sbatch scripts/phase6_audit.py` | 678fe80 | New audit script (CPU only, reads cached evals) | `results/phase6/audit/*` |
| 2026-12-16 | `sbatch -J p6-sync --export=ALL,FS_OUT=$PWD/results/phase6/sync jobs/cpu_script.sbatch scripts/footstrike_events.py` | 678fe80 | `footstrike_events.py` output directory made configurable (`FS_OUT`); analysis unchanged | `results/phase6/sync/*`, identical to `results/phase5/footstrike_sync_gyro.csv` |
| 2026-12-16 | `sbatch jobs/download_rgb.sbatch` | 678fe80 | `download_cear.py --kind rgb` (every 15th RealSense RGB frame, test sequences) | RGB frames for the real moving-object search |
| 2026-12-16 | `sbatch -J p6-imo-val --time=02:00:00 jobs/gpu_script.sbatch src/p6_imo.py --split val --labels synthetic --family A C AL CL` | 678fe80 | Uncertainty-normalized residual: K chosen on val | `results/phase6/imo/synthetic_val_*.npz` |
| 2026-12-16 | `python scripts/p6_imo_analyze.py val` | ea7f63b | Choose the uncertainty weight K on val; reliability figure | `results/phase6/imo/val_choice.json` (K = 30), `val_scores.csv`, `val_reliability.csv`, `figs/val_reliability.png` |
| 2026-12-16 | `sbatch -J p6-cand jobs/cpu_script.sbatch scripts/p6_imo_candidates.py` (run twice: the first run failed on a pandas column name, then fixed) | ea7f63b | Model-free candidate search for real movers | `results/phase6/real_imo/candidates.csv`, `all_windows_stats.csv.gz`, `sheets/` (not committed, regenerable) |
| 2026-12-16 | `python scripts/p6_imo_labels.py` | ea7f63b | Pass-1 labels from the annotations in the script | `results/phase6/real_imo/labels.json`, `labels_no_flicker.json`, `labels_events.csv`, `labels_counts.csv` |
| 2026-12-16 | `python scripts/p6_imo_agreement.py` | after ea7f63b | Blind pass 2 on 20% of clips (`pass2.json`, `pass2_key.json`) | `results/phase6/real_imo/agreement.csv` |
| 2026-12-16 | `sbatch -J p6-imo-syn --time=04:00:00 jobs/gpu_script.sbatch src/p6_imo.py --split test --labels synthetic` | ea7f63b | All seeds, ensemble and Pearson scores on synthetic objects | `results/phase6/imo/synthetic_test_*.npz` (local) |
| 2026-12-16 | `sbatch -J p6-imo-real --time=02:00:00 jobs/gpu_script.sbatch src/p6_imo.py --split test --labels results/phase6/real_imo/labels.json` | ea7f63b | Same scores on the real labels | `results/phase6/imo/labels_test_*.npz` (local) |
| 2026-12-16 | `sbatch -J p6-imoan jobs/cpu_script.sbatch scripts/p6_imo_analyze.py test --labels labels [--exclude-kind flicker_negative]` (first attempt failed: the FPR quantile is undefined in regions without positives, fixed to NaN) | see git log | Real-object AUROC, paired bootstrap, FPR | `results/phase6/imo/labels_test_*.csv`, `labels_excl_flicker_negative_test_*.csv` |
| 2026-12-16 | `sbatch -J p6-imoan-syn jobs/cpu_script.sbatch scripts/p6_imo_analyze.py test --labels synthetic` | see git log | Synthetic-object AUROC, paired bootstrap, FPR | `results/phase6/imo/synthetic_test_*.csv` |
| 2026-12-16 | `sbatch jobs/p6_predict.sbatch <pred>` for A_s0..E_s2 and geo_causal (two multi-predictor jobs, then one job per predictor; `.lock` added so jobs cannot overlap) | see git log | Horizon-10 ms predictions for every val/test bin (GPU, about 7 min to 45 min per predictor) | `$W/p6_pred/<pred>_<split>/*.npy` (scratch) |
| 2026-12-16 | `sbatch --array=0-26%14 jobs/p6_track.sbatch jobs/lists/p6_track_all.txt` (after all predictions) | see git log | Cleaning + KLT tracking (CPU) | `results/phase6/tracking/<pred>_<split>.npz` (local) |
| 2026-12-16 | `scancel` of array tasks 15-26, then `sbatch jobs/p6_track_parallel.sbatch jobs/lists/p6_track_rest.txt` | see git log | The array ran one task at a time under the queue limit; the remaining 12 tracking runs ran as background processes in one 12-CPU job (skips outputs that already exist) | all 28 `results/phase6/tracking/<pred>_<split>.npz` (local) |
| 2026-12-17 | `sbatch -J p6-trackan -p cpu,cpu-preempt -c 4 --mem=48G --wrap "bash -c '... python scripts/p6_tracking_analyze.py val && python scripts/p6_tracking_analyze.py test'"` | caadafb | Thresholds on val (mask@1.2 and keep@0.1 for every family); test contrasts and figure (b) | `results/phase6/tracking/val_choice.json`, `test_summary.csv`, `test_contrasts.csv`, `test_per_env.csv`, `test_curves.csv`, `figs/tracking_vs_footstrike.png` |
| 2026-12-17 | `python scripts/p6_tracking_verify.py` (login node, reads CSVs only) | see git log | 2.1 verifier and every cleaner vs raw events | `results/phase6/tracking/verifier.csv`, `verifier_vs_raw.csv`: passes only for the mask cleaner (B and C beat A and E near strikes); every learned cleaner loses more tracks than raw |
| 2026-12-16 | `python scripts/p6_figures.py d` (login node, small) and `sbatch jobs/cpu_script.sbatch scripts/p6_figures.py a|c|d` | see git log | Paper figures (a), (c), (d), cross-size contrasts | `results/phase6/figs/*` |
| 2026-12-16 | `sbatch jobs/repro_prep.sbatch` then `sbatch jobs/repro_train.sbatch A 0` and `... B 0` | see git log | Clean reproduction: fresh clone, venv from `requirements.txt`, cache rebuilt from raw, normalization recomputed | `$W/repro/runs/{A,B}_s0/summary.json`, compared in `results/phase6/repro/repro.json` |
| 2026-12-17 | `sbatch -J p6-repro-cmp jobs/cpu_script.sbatch scripts/p6_repro_compare.py` (after both repro runs) | see git log | Compare clean reproduction with originals | `results/phase6/repro/repro.json`: 80/80 cache files identical; B_s0 bit-identical; A_s0 test NLL differs by 6.35981559753418e-05 |
| 2026-12-16 | `scancel` of `jobs/download_rgb.sbatch` | n/a | Not needed: labels were made from events | partial RGB frames on scratch, unused |

Notes:
- **OpenCV for tracking** is installed into a separate directory (`$W/p6libs`, via `uv pip install --target ... opencv-python-headless==4.10.0.84 --no-deps`) and put on `PYTHONPATH`. The working venv is untouched.
- **GPU use:** prediction jobs about 4 GPU-hours in total, IMO scoring under 1 GPU-hour, clean reproduction about 2.5 GPU-hours (two training runs). All on Unity, no paid compute.
