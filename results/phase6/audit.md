# Phase 6 audit

Every number below comes from a file in `results/` (named per item), produced by `scripts/phase6_audit.py`
unless stated otherwise. Verdicts:
- **PASS:** the check holds.
- **FAIL:** the check does not hold.
- **UNCLEAR:** cannot be settled with the available data.

I fixed nothing. Every FAIL or UNCLEAR is listed in the summary at the end, and none has been fixed.

## 1. Split leakage: PASS (one naming caveat)
Evidence: `results/phase6/audit/split_check.json`.
- **Environments:** train {CSbuilding, LGRCbuilding, dininghall, lab1, learningcenter, mocap1–3}, val {home1},
  test {classroom, home2, kitchen, lab2}.
- **No shared recordings or environments:** the environment and sequence overlaps between train, val and test
  are all empty. Windows are cut within sequences, so no time window can appear in two splits. The excluded
  sequences (blinking light, backflips) are used to train no model.
- **Normalization is train-only:**
  - `norm_split.json` matches a fresh recompute from the training sequences exactly (max abs difference 0.0
    for IMU, joint angle and joint velocity channels).
  - It differs from a train+val recompute (max abs difference 0.074 on IMU channels).
  - All 45 runs checked store this same normalization.
- **Caveat (not verifiable here):** the pairs lab1/lab2 (train/test) and home1/home2 (val/test) share a name
  stem. CEAR treats them as separate environments. I cannot tell from the data whether they are different rooms
  of the same building.

## 2. Shuffle control (run E): PASS
Evidence: `results/phase6/audit/shuffle_check.csv`; code: `src/data.py` (`partner`).
- **How the shuffle works:** each window takes its whole conditioning vector from one fixed partner window in
  the same sequence, drawn uniformly at least 100 bins (1 s) away. This is per sample, not a constant shift.
- **The offset is large:**
  - Minimum offset 100 bins and median 3,536 bins (35 s) on test; 0% of partners are closer than 1 s.
  - The median strike interval is 152.5 ms on test and 236 ms on train, so the minimum offset is 4 or more gait
    cycles.
- **Timing is broken:**
  - Footstrike phase (time since the last strike) agrees within 10 ms for 7.2% of test windows against 6.9% if
    independent (train: 6.5% vs 6.0%).
  - The correlation of phase between window and partner is 0.10 on test and 0.08 on train. That is a weak
    sequence-level similarity, not alignment.
- **Marginal distribution is preserved:** partners are real windows of the same sequence, so the
  per-sequence marginal of the body signals is kept.

## 3. Future joint angles (run D): UNCLEAR (no event leakage, but more than a plan would contain)
Evidence: code `src/data.py` (`cond="future"`, `cond_tokens`), `src/preprocess.py`.
- **What D sees:** the 12 joint angles at the end of each of the 5 target bins. Each is the last encoder sample
  at or before 10, 20, 30, 40 and 50 ms after the last input bin.
- **Overlap:** this window overlaps the whole prediction window; nothing beyond 50 ms is used.
- **No event leakage:** D never sees future events, IMU or joint velocities.
- **Why UNCLEAR:** these are measured angles, so they include the passive joint deflection at touchdown. A
  planner would not know that; it is hindsight information about contact timing. D is therefore an upper bound
  on what planned motion could add.
- **Consequence:** D's gain over C is small. Its near-strike concentration (near-else) is not significant once
  sequences or environments are resampled (item 7). No headline claim rests on D.

## 4. Footstrike detection and circularity: UNCLEAR (detector validation weak in mixed gaits; circularity check passes)
Evidence: `src/footstrike.py`, `results/phase6/audit/footstrike_vs_kinematic.csv`, `kin_offset.json`,
`contrasts_kinematic_near.csv`.
- **Detector:** peaks of the vertical specific force, i.e. the accelerometer projected on a 0.5 Hz low-passed
  gravity direction. The signal is high-passed at 2 Hz. Peaks must be ≥ 120 ms apart, with height and
  prominence ≥ 2 robust SDs (`k_mad = 2.0`, 1.4826 × MAD).
- **Kinematic reference:** foot anterior-extreme touchdowns from sagittal forward kinematics of the joint
  angles. Pairs within 40 ms are merged, then shifted by the training-set median offset (−31.8 ms).
- **Agreement with IMU strikes on test (±20 ms):**
  - Trot sequences: recall 0.51–0.85, precision 0.54–0.88.
  - Mixed-gait sequences: poor. classroom_well-lit_comb 0.10 / 0.07, kitchen_well-lit_comb 0.01 / 0.01,
    kitchen_hdr_comb 0.05 / 0.04.
  - Mean over test sequences: recall 0.484, precision 0.514 (±40 ms: 0.565, 0.597).
- **Phase 0 overstated this:** its validation (recall 0.92, precision 0.91) was on one training trot sequence and
  does not carry over to pronk/bound-heavy sequences. With no contact sensor, I cannot tell whether the IMU
  detector or the kinematic proxy (with one global offset) is wrong there.
- **Circularity check:** "near" was redefined as 0–30 ms after a kinematic touchdown (11.6% of test bins vs 11.9%
  for IMU). Paired NLL contrasts with the Phase 4 bootstrap:

| contrast | near-else, IMU near | near-else, kinematic near | rel. near, IMU | rel. near, kinematic |
|---|---|---|---|---|
| C vs B (small) | 0.0024 [0.0018, 0.0031] | 0.0014 [0.0009, 0.0019] | 1.23% | 1.04% |
| CL vs BL (large) | 0.0029 [0.0022, 0.0037] | 0.0015 [0.0009, 0.0021] | 1.25% | 0.97% |
| B vs A (small) | 0.0056 [0.0043, 0.0069] | 0.0030 [0.0021, 0.0039] | 4.96% | 4.60% |

- **Reading the check:** the post-strike concentration of the joint-state gain survives an IMU-free strike
  definition, with CIs excluding zero. It drops from 0.0024 to 0.0014 (small) and from 0.0029 to 0.0015
  (large), so part of the original effect came from defining footstrikes with the same IMU signal B and C are
  conditioned on.

## 5. Fair comparisons: PASS
Evidence: `results/phase6/audit/fairness.csv`, `configs/runs/*.yaml`.
- **Identical settings:** at each size and conditioning version, every run has the same architecture,
  optimizer (AdamW lr 1e-3, wd 0.05, 500 warm-up steps, cosine), batch 16 and 20,000 steps. The logged final step
  is 20,000 for all 45 runs.
- **No early stopping:** the final checkpoint is always used. Only the IoU threshold τ is chosen on val, and every
  run picked 0.3.
- **Parameter counts, with the conditioning branch:**

| | total | conditioning |
|---|---|---|
| A, C, E | 3,069,506 | 151,424 |
| B | 3,054,146 | 136,064 |
| D | 3,073,346 | 155,264 |
| AL, CL, EL | 47,354,370 | 584,064 |
| BL | 47,339,010 | 568,704 |
| DL | 47,358,210 | 587,904 |
| v2 tokens (A2–E2) | 3,817,154 | 899,072 |

- B has slightly fewer parameters than A (its IMU-only input is narrower), so B beating A is not a capacity effect.
- The large runs were trained on Modal A100s and the small ones on Unity A100/sm_80 GPUs, with the same code.

## 6. Geometric warp baseline: PASS (calibration-best, lightly tuned)
Evidence: `src/geo_baseline.py`, `src/geo_depth.py`, `runs/baseline_geo*_split/summary.json` (on scratch),
REPORT.md 5a and 5j.
- **Calibration:** CEAR's published DVXplorer intrinsics and radtan distortion
  (`configs/calib/dvxplorer_lite.yaml`), and the event-IMU extrinsic rotation (`configs/calib/event_imu.yaml`).
- **IMU integration:** 400 Hz gyro on the event clock (published offset −4,012 µs), integrated at 2.5 ms.
  The causal version holds the last angular velocity over the horizon.
- **Depth version:** adds leg-odometry translation and RealSense depth registered to the event camera.
- **Tuned on val only:**
  - Rotation sign: +1 for causal.
  - Translation sign: −1 for both modes.
  - IoU threshold τ.
- **Not tuned:** a gyro-event time-offset sweep, gyro bias or a scale factor. "Best available calibration" holds;
  "best possible warp" is not established.

## 7. Confidence intervals: PASS (after adding cluster-level resampling)
Evidence: `results/phase6/audit/contrasts_cluster_levels.csv`, `leave_one_env_out.csv`.
- **Phase 4 method:** resampled windows (2,000 window blocks, bins weighted equally). Windows within a sequence
  are correlated.
- **Now added:** the same contrasts resampled by sequence (14 clusters) and by environment (4 clusters).

| NLL contrast | near-else, window | near-else, sequence | near-else, environment |
|---|---|---|---|
| B vs A | 0.0056 [0.0043, 0.0069] | 0.0056 [0.0008, 0.0116] | 0.0056 [0.0003, 0.0094] |
| C vs B | 0.0024 [0.0018, 0.0031] | 0.0024 [0.0007, 0.0051] | 0.0024 [0.0002, 0.0056] |
| CL vs BL | 0.0029 [0.0022, 0.0037] | 0.0029 [0.0013, 0.0050] | 0.0029 [0.0010, 0.0051] |
| D vs C | 0.0002 [0.0000, 0.0004] | 0.0002 [−0.0001, 0.0005] | 0.0002 [−0.0001, 0.0004] |
| DL vs CL | 0.0005 [0.0003, 0.0007] | 0.0005 [0.0002, 0.0008] | 0.0005 [0.0003, 0.0008] |
| E vs A | −0.0001 [−0.0003, 0.0001] | −0.0001 [−0.0006, 0.0005] | −0.0001 [−0.0005, 0.0003] |

- **Overall gains survive every level:**
  - Relative NLL gain elsewhere, B vs A: 4.46% [4.37, 4.56] (window), 4.46% [3.91, 4.85] (sequence),
    4.46% [3.67, 4.86] (environment).
  - C vs B: 0.78% [0.57, 0.96] (sequence), 0.78% [0.50, 0.99] (environment).
- **Leave-one-environment-out:** C vs B near-else stays positive whichever environment is dropped. It falls to
  0.0010 [0.0003, 0.0016] without classroom.
- **Caveat:** 4 environments make an environment-level bootstrap crude. These CIs are indicative, not exact.
- **Policy:** sequence-level CIs are the default for the paper.

## 8. home2: explained (evidence, not a fix)
Evidence: `results/phase6/audit/home2_stats.csv`, `footstrike_vs_kinematic.csv`.
- **No event response to footstrikes:**
  - home2: strike-triggered event count, peak in 0–30 ms over the baseline 150–100 ms before, is 0.98 (comb) and
    1.03 (trot).
  - Other well-lit test sequences: 1.47–1.92 (comb) and 1.06–1.12 (trot).
  - With no impact-induced visual change, there is nothing post-strike for joint state to explain.
- **Many IMU "strikes" outside steady locomotion:**
  - home2_comb has 4.83 strikes/s against 2.14–2.28/s for the classroom and kitchen comb sequences (lab2
    comb: 3.92 and 4.06).
  - 49.6% (comb) and 49.4% (trot) of home2 bins have gait label "other" (standing, turning), against 12–44%
    elsewhere.
  - IMU-kinematic precision in home2 is 0.62 / 0.84.
- **Scene:** home2_comb is the closest of all test sequences (median depth 1.43 m; home2_trot 2.05 m; others
  1.58–2.62 m), with a blinking light source in view (see `results/phase6/real_imo/PROTOCOL.md`).
- **Kept in every aggregate:** leave-one-out shows the near-strike effect gets stronger without home2 (C vs B
  near-else 0.0032 [0.0025, 0.0042]).

## 9. Timestamp sync: PASS (well-lit), UNCLEAR (HDR and dark)
Evidence: `results/phase6/sync/footstrike_sync_gyro.csv`, reproduced by rerunning `scripts/footstrike_events.py`.
The per-sequence lags are identical to `results/phase5/footstrike_sync_gyro.csv`. Lag of the event rate behind
gyro speed (cross-correlation):
- **Well-lit (26 sequences):** median 1.92 ms, IQR 0.89–3.25 ms, range −0.48 to 14.61 ms; median
  within-sequence SD over 30 s blocks 1.40 ms.
- **HDR (8 sequences):** median 21.0 ms, IQR 17.1–23.4 ms; block SD median 14.2 ms.
- **Dark (6 sequences):** median 46.3 ms.
- **Interpretation of the HDR/dark lag:** it could be real (DVS pixel latency grows in low light) or an estimator
  failure (the event response to motion is weak there). I cannot separate the two without a hardware-synced
  IMU. 6 of the 14 test sequences are HDR.

## 10. Reproducibility from a clean environment: PASS
Procedure:
1. A fresh `git clone` of the repository.
2. A fresh venv built from `requirements.txt` (`$W/venv-clean`).
3. The cache rebuilt from raw data for all 40 split sequences into a new directory (`jobs/repro_prep.sbatch`),
   with normalization recomputed.
4. Runs A and B, seed 0, retrained with `src/train.py` (`jobs/repro_train.sbatch`), and test NLL compared.

Result (`results/phase6/repro/repro.json`, written by `scripts/p6_repro_compare.py`):
- **Cache:** 80 of 80 cached files (events and proprioception for all 40 sequences) are byte-identical to the
  originals, and the normalization file is identical.
- **B, seed 0:** weights are bit-identical (same md5) and test NLL is 0.3509809672832489 in both.
- **A, seed 0:** weights differ, and the test NLL is 0.36737048625946045 originally vs 0.3674340844154358
  reproduced (absolute difference 6.35981559753418e-05). The likely cause is nondeterministic GPU kernels; I did
  not investigate further.
- **Headline contrast:** B minus A test NLL is -0.016389518976211548 originally and -0.01645311713218689
  reproduced.

## Summary of FAIL / UNCLEAR items (raised, not fixed)
- **Item 3, D:** measured future joint angles include impact response, so D overestimates what a plan could
  provide. No headline claim depends on D.
- **Item 4, footstrikes:** IMU strikes and kinematic touchdowns agree poorly in mixed-gait sequences. The
  joint-state post-strike effect survives an IMU-free footstrike definition but shrinks (C vs B near-else 0.0024 to
  0.0014, `results/phase6/audit/contrasts_kinematic_near.csv`).
- **Item 9, sync:** event lag of 17–46 ms in HDR and dark sequences, cause unknown.
- **Item 1 (minor):** whether home1/home2 and lab1/lab2 are physically distinct spaces cannot be confirmed from
  the data.
