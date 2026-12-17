# Feeling the Next Footstep: Proprioception-Conditioned Event Prediction on a Legged Robot

*Workshop paper draft. Every number names its source file under `results/`. CIs are 95% bootstrap intervals that
resample whole test sequences, unless marked "window" (resampling windows, which understates uncertainty) or
"environment".*

## Claims table

| # | Claim | Evidence file | Fig./Table | Status |
|---|---|---|---|---|
| 1 | Past IMU improves 50 ms event prediction over events alone (B vs A), at both model sizes | `results/phase6/audit/contrasts_cluster_levels.csv` | Tab. 1, Fig. (a) | supported |
| 2 | The gain uses the timing of the body signal: timing-shuffled proprioception (E) does not beat events alone | `results/phase6/audit/contrasts_cluster_levels.csv` | Tab. 1 | supported |
| 3 | Joint state adds a gain beyond IMU that is larger in the 30 ms after a footstrike (C vs B, near minus elsewhere) | `results/phase6/audit/contrasts_cluster_levels.csv`, `contrasts_kinematic_near.csv`, `leave_one_env_out.csv` | Tab. 1, Fig. (a) | supported for 47M models, partially for 3M (small; near-else 0.0024 with IMU footstrike times vs 0.0014 with kinematic ones, `contrasts_kinematic_near.csv`; with consensus footstrikes 47M 0.0022 [0.0002, 0.0039], 3M 0.0016 [-0.0002, 0.0031], `results/phase6/footstrike_robust/consensus_test.csv`; absent in home2) |
| 4 | Recorded future joint angles (D) add a near-strike gain over C | `results/phase6/audit/contrasts_cluster_levels.csv` | Tab. 1 | not supported (small model: CI includes 0 at sequence level) |
| 5 | Learned predictors beat a calibrated geometric warp with rotation, translation and depth by 46.2% to 52.2% relative NLL | `results/phase4/contrasts.csv`, `results/phase5/large/contrasts.csv` | Tab. 2 | supported |
| 6 | A 3M-parameter model with IMU and joint state (C) beats a 47M events-only model (AL) | `results/phase6/figs/fig_d_cross_size_contrasts.csv` | Fig. (d) | supported |
| 7 | A 3M model with IMU only (B) beats the 47M events-only model (AL) | `results/phase6/figs/fig_d_cross_size_contrasts.csv` | Fig. (d) | partially supported (window CI excludes 0; sequence CI does not) |
| 8 | The prediction residual detects synthetic independently moving objects, and body signals improve detection (C vs A, C vs E; CL vs AL, CL vs EL) | `results/phase6/imo/synthetic_test_auroc.csv`, `synthetic_test_paired.csv` | Tab. 3 | supported |
| 9 | Joint state improves synthetic-object detection specifically near footstrikes (C vs B near; zero elsewhere) | `results/phase6/imo/synthetic_test_paired.csv` | Tab. 3 | supported |
| 10 | On real moving objects in CEAR, body signals improve residual detection (large models) | `results/phase6/imo/labels_test_paired.csv`, `labels_test_auroc.csv` | Tab. 4, Fig. (c) | supported for 47M models (CL vs AL and vs EL); partially supported for 3M models (C vs A yes, C vs E CI includes 0); small set: 11 events, 72 positive windows |
| 11 | Normalizing the residual by seed-ensemble uncertainty reduces false positives after footstrikes | `results/phase6/imo/val_choice.json`, `synthetic_test_fpr.csv` | Sec. 5.3 | not supported |
| 12 | Cleaning events with body-conditioned predictions keeps feature tracking working through footstrikes | `results/phase6/tracking/test_summary.csv`, `verifier.csv`, `verifier_vs_raw.csv` | Fig. (b), Tab. 5 | not supported: every learned cleaner raises track loss vs raw events. The 2.1 check passes only relatively: B or C masks lose fewer tracks than A or E masks near strikes, in 4 of 4 environments for B, but also elsewhere. Against ground-truth poses on 9 sequences (`results/phase6/tracking_gt/contrasts.csv`, Sec. 5.5), the keep cleaner gives B and C +0.0076 more verified tracks than raw near strikes, but the geometric warp gives +0.0277 |
| 13 | Footstrikes produce an event-rate response within a few ms of the IMU impact in well-lit scenes | `results/phase6/sync/footstrike_sync_gyro.csv` | Sec. 6 | supported for well-lit (median lag 1.92 ms); unclear for HDR and dark |
| 14 | The IMU gain carries over to sequences never used in training | `results/phase6/footstrike_robust/excluded_contrasts.csv`, `excluded_per_env.csv` | Sec. 5.6 | supported for blinking-light sequences (B vs A +0.0207, 3M); contradicted for backflips in 8 unseen environments (B vs A -0.0671 3M, -0.1047 47M, negative in 8 of 8 environments) |

## Abstract

On a legged robot, the camera moves because the body moves: footstrikes shake it and the gait rocks it. We ask
whether a robot can predict the next 50 ms of its own event-camera output from 100 ms of past events plus its
own body signals, and whether that helps most around footstrikes.
- **Setup:** on CEAR (MIT Mini Cheetah, DVXplorer Lite), a SimVP-gSTA forecaster conditioned on past IMU
  improves Poisson NLL over an events-only model by 4.5% between footstrikes and 5.0% just after them (claim 1).
- **Timing matters:** a timing-shuffled control gives no gain (claim 2).
- **Joint state:** adding joint angles and velocities gives a further gain that is larger in the 30 ms after a
  footstrike (claim 3).
- **Against geometry:** all learned models beat a geometric warp that uses calibrated gyro rotation,
  leg-odometry translation and registered depth by 46.2% to 52.2% in relative NLL (Table 2; claim 5).
- **Size:** a 3M-parameter model with body signals beats a 47M-parameter events-only model (claim 6).
- **Moving objects:** used as a forward model, the predictor's residual flags synthetic independently moving
  objects, and body signals improve detection (claim 8). Joint state helps detection only right after
  footstrikes (claim 9).
- **Real movers:** on a small set of real moving objects found without any model, body signals improve
  detection for the 47M model (claim 10).

## 1 Introduction

Event cameras report per-pixel brightness changes with microsecond latency, which makes them attractive for
agile legged robots. On a walking robot, most events come from the robot's own motion. A forecaster that knows
how the body is moving should predict the event stream better than one that sees events alone. Its error, the
part it could not predict, should then point at things the robot did not cause. This is the logic of an
efference copy or forward model.

**What is expected and what is not.** That IMU conditioning helps ego-motion prediction is expected: events from
a moving camera are dominated by rotation, and IMU-based motion compensation is standard. We report it as the
baseline effect, not the contribution. The findings we consider non-obvious are:
- **Learned beats geometry by a wide margin.** It does so even against a warp with rotation, translation and
  depth (Sec. 5.1), so most of the predictable signal on a legged robot is not rigid-warp predictable.
- **Small and conditioned beats large and unconditioned.** A 3M model with IMU and joint state beats a 47M
  events-only model.
- **Joint state helps beyond IMU specifically after footstrikes.** This holds both for prediction and for
  detecting synthetic moving objects, though the effect is small and partly tied to how footstrikes are
  defined.
- **The residual is useful downstream.** It detects synthetic and real independently moving objects. Cleaning
  events with the prediction does not help feature tracking: every learned cleaner loses more tracks than raw
  events. Body-conditioned masks only hurt less than events-only ones (Sec. 5.4).
- **A better predictor is not a better cleaner.** The geometric warp, which loses to every learned model by
  46.2% to 52.2% in NLL, masks events with fewer lost tracks than B or C elsewhere (Sec. 5.4).

## 2 Related work

From `reports/Proprioceptive event prediction novelty.md`. No published work we found forecasts dense future
event output from the proprioception of the robot carrying the camera. The nearest work falls into five groups:
- **Event-only forecasting.** F3 (arXiv 2509.25146), E-Motion (arXiv 2410.08649) and E-TIDE
  (arXiv 2603.27757) predict future events from past events only. F3's training data includes Spot quadruped
  sequences, so event prediction on a quadruped is not new in itself.
- **Suppressing self-induced events.** Pellerito et al. (RSS 2026, arXiv 2602.23204) segment independently
  moving objects and forecast their flow from events alone. DEWM (arXiv 2612.09639) is an action-conditioned
  event world model in simulation with a static camera.
- **Efference copy on a robot head.** Vasco et al. (ICAR 2017, arXiv 1706.08713) learned how event-corner
  motion on the iCub head depends on joint velocities, and flagged mismatches as independently moving objects.
  This is the closest conceptual precedent, without locomotion or impacts.
- **Event-inertial fusion.** These methods run in the estimation direction (events plus IMU to pose).
  IMU-aided rotation compensation (arXiv 2103.05903, arXiv 2307.10593) is the basis of our geometric baseline.
  CEAR (arXiv 2404.04698) provides the data.
- **Body-conditioned world models.** These condition RGB video on commands or poses at horizons of seconds:
  PEVA (arXiv 2506.21552), Aero-World (arXiv 2605.19728), DECOWAM (arXiv 2608.20114). "Does the Action
  Matter?" (arXiv 2611.24840) finds that executed actions add little when history predicts them, which matches
  our null for future joint angles.

Robot ego-noise suppression in audio predicts self-generated sound from joint state and subtracts it. It is the
closest template outside vision. Several of these 2026 citations were seen only as abstracts and must be checked
before submission (novelty report, "Several load-bearing citations must be checked before use").

## 3 Method

- **Data.** CEAR provides events at 320×240, a 400 Hz VectorNav IMU and 100 Hz joint encoders. No contact,
  torque or command signals are logged.
  - Events are binned into 10 ms count maps, 2 polarities, 160×120.
  - The split is by environment: train has 8 environments, val 1 (home1), test 4 (classroom, home2, kitchen,
    lab2; 14 sequences, well-lit and HDR) (`results/phase6/audit/split_check.json`).
  - Blinking-light and backflip sequences are excluded.
  - Normalization statistics come from train only (audit item 1).
- **Task.** From 10 past bins (100 ms), predict the rate of the next 5 bins (50 ms). The loss is Poisson NLL on
  counts.
- **Model.** SimVP-gSTA. Conditioning is a FiLM MLP on a flat vector of the body signals, applied after every
  translator block, at 3.07M or 47.35M parameters (`results/phase6/audit/fairness.csv`).
- **Runs.** Every run uses identical training (20,000 steps, batch 16, AdamW, final checkpoint, 3 seeds); only
  the input differs:
  - A: zeros, same width as C.
  - B: past IMU (4 samples per bin).
  - C: B plus past joint angles and velocities.
  - D: C plus recorded joint angles at the end of each target bin, a hindsight stand-in for planned motion.
  - E: C's vector taken from a random window at least 1 s away in the same sequence.
- **Footstrikes.** Footstrikes are peaks of high-passed vertical specific force from the IMU (audit item 4).
  "Near" means 0 to 30 ms after the nearest footstrike, which covers 11.9% of test bins
  (`results/phase6/audit/contrasts_kinematic_near.csv`).
- **Geometric baselines.**
  - Gyro rotation integrated at 2.5 ms on the event clock with CEAR's published calibration (causal: angular
    velocity held over the horizon).
  - Plus leg-odometry translation and RealSense depth registered to the event camera.
  - Rotation and translation signs are chosen on val (audit item 6).
- **Residual detector.** For each window, the score is the sum of the 200 largest per-pixel residuals over the
  5 target bins.
  - Residuals are Poisson deviance (per seed, or under the 3-seed ensemble mean), or a squared Pearson residual
    $(y-\mu)^2/(\mu + K\sigma^2_{\text{seeds}})$, with K chosen on val.
  - Window AUROC tests "is there an object"; pixel AP tests "where".

## 4 Experiments

1. **Prediction:** test NLL, near and elsewhere, paired contrasts on identical bins with seeds averaged.
2. **Synthetic movers:** a disc 2 to 6 px in radius, static before the target period, starts moving at
   0.3 to 2 px/ms. It is inserted into half of 6,000 balanced test windows (3,000 near a footstrike).
3. **Real movers:**
   - Candidates are found without any evaluated model: robot still and events concentrated, or compact bursts
     without whole-image motion.
   - Labeled by protocol (`results/phase6/real_imo/PROTOCOL.md`): 11 events, 72 positive windows, plus 52
     static-structure hard negatives, 62 flicker negatives and 600 random negatives
     (`results/phase6/real_imo/labels_counts.csv`).
   - A blind second pass on 20% of the 71 candidate clips agreed on 13 of 14 verdicts (Cohen's kappa 0.889),
     object-or-not on 14 of 14, and gave a mean label-box IoU of 0.892 on the 2 object clips in the sample
     (`results/phase6/real_imo/agreement.csv`).
4. **Uncertainty normalization:** K is chosen on synthetic val objects (`results/phase6/imo/val_choice.json`).
5. **Impact cleanup and tracking:**
   - For every test bin, each predictor gives the 10 ms-ahead rate.
   - Cleaning variants: (a) subtract the prediction and clip at zero; (b) mask pixels where the prediction
     exceeds a val-chosen threshold; (c), added by us, keep only events the prediction expects.
   - Tracker: OpenCV pyramidal Lucas-Kanade with Shi-Tomasi corners on 30 ms event frames, with a 1 px
     forward-backward check. We chose it as a standard, public, untrained tracker that runs on the same 10 ms
     count maps the cleaning acts on.
   - CEAR's sequence archives contain no ground-truth poses, so metrics are track-loss rate, forward-backward
     error and track life.
   - Conditions: raw, and cleaned with A, B, C, E (3 seeds each) and with the geometric warp.

## 5 Results

### 5.1 Prediction (Table 1, Table 2, Fig. (a), Fig. (d))

**Table 1.** Relative test NLL reduction, seeds averaged. Source: `results/phase6/audit/contrasts_cluster_levels.csv`.

| contrast | near footstrike | elsewhere | near minus elsewhere (absolute NLL), sequence CI | same, environment CI |
|---|---|---|---|---|
| B vs A (3M) | 4.96% [3.65, 6.00] | 4.46% [3.91, 4.85] | 0.0056 [0.0008, 0.0116] | [0.0003, 0.0094] |
| C vs B (3M) | 1.23% [0.70, 1.93] | 0.78% [0.57, 0.96] | 0.0024 [0.0007, 0.0051] | [0.0002, 0.0056] |
| CL vs BL (47M) | 1.25% [0.73, 1.82] | 0.62% [0.38, 0.82] | 0.0029 [0.0013, 0.0050] | [0.0010, 0.0051] |
| D vs C (3M) | 0.11% [0.03, 0.20] | 0.08% [0.01, 0.14] | 0.0002 [−0.0001, 0.0005] | [−0.0001, 0.0004] |
| E vs A (3M) | −0.17% [−0.27, −0.04] | −0.18% [−0.24, −0.10] | −0.0001 [−0.0006, 0.0005] | [−0.0005, 0.0003] |

- **IMU helps, and timing matters.** B beats A everywhere; E is slightly worse than A.
- **Joint state helps more after footstrikes.** C's gain over B is larger in the 30 ms after a footstrike, and
  the difference survives sequence- and environment-level resampling.
- **The joint-state effect is robust but partly circular:**
  - It stays positive whichever test environment is left out; without classroom it is 0.0010 [0.0003, 0.0016]
    (window CI) (`results/phase6/audit/leave_one_env_out.csv`).
  - When footstrike times come from joint kinematics instead of the IMU, it shrinks from 0.0024 to
    0.0014 [0.0009, 0.0019] (window CI) (`results/phase6/audit/contrasts_kinematic_near.csv`).
- **Time course (Fig. (a)):** the IMU gain is roughly flat between strikes. The 3M joint-state gain (C vs B) rises
  from the strike and peaks in the +30 ms bin (`results/phase6/figs/fig_a_gain_vs_footstrike.csv`).

**Table 2.** Learned vs geometric warp with rotation, leg-odometry translation and depth (causal), relative
NLL reduction, window CIs. Sources: `results/phase4/contrasts.csv` (3M), `results/phase5/large/contrasts.csv` (47M).

| contrast | near footstrike | elsewhere |
|---|---|---|
| A vs warp | 46.9% [46.2, 47.5] | 46.2% [45.8, 46.5] |
| C vs warp | 50.1% [49.5, 50.8] | 49.0% [48.7, 49.3] |
| AL vs warp | 49.0% [48.3, 49.6] | 48.5% [48.2, 48.8] |
| CL vs warp | 52.2% [51.5, 52.8] | 51.1% [50.8, 51.4] |

**Model size (Fig. (d)).** Test NLL, from `results/phase6/figs/fig_d_size_vs_nll.csv`:

| model | test NLL |
|---|---|
| A (3M) | 0.3675 |
| B (3M) | 0.3508 |
| C (3M) | 0.3479 |
| AL (47M) | 0.3520 |
| BL (47M) | 0.3357 |
| CL (47M) | 0.3333 |

Paired on identical bins (`results/phase6/figs/fig_d_cross_size_contrasts.csv`):
- C beats AL by 0.0041 NLL [0.0025, 0.0055] (sequence).
- B beats AL by 0.0011, with CI [0.0007, 0.0015] by window but [−0.0001, 0.0024] by sequence.
- Adding IMU to the 3M model (A to B) gains slightly more than growing events-only from 3M to 47M (B beats AL,
  though not at sequence level), and adding IMU plus joints gains clearly more (C beats AL).

### 5.2 Detecting moving objects with the residual (Table 3, Table 4, Fig. (c))

**Table 3.** Synthetic objects, 6,000 windows (3,000 with an object), window AUROC (deviance, mean over 3 seeds)
and pixel AP. Paired differences with sequence CIs. Sources: `results/phase6/imo/synthetic_test_auroc.csv`,
`synthetic_test_paired.csv`.

| model | AUROC | pixel AP |
|---|---|---|
| A | 0.685 | 0.344 |
| B | 0.712 | 0.376 |
| C | 0.716 | 0.382 |
| E | 0.683 | 0.342 |
| AL | 0.715 | 0.384 |
| BL | 0.750 | 0.429 |
| CL | 0.755 | 0.438 |
| EL | 0.715 | 0.383 |

Paired AUROC differences:

| contrast | all windows | near footstrike | elsewhere |
|---|---|---|---|
| C − A | +0.031 [0.020, 0.043] | | |
| C − E | +0.033 [0.022, 0.045] | | |
| E − A | −0.002 [−0.004, −0.0001] | | |
| CL − AL | +0.040 [0.027, 0.053] | | |
| C − B | | +0.009 [0.004, 0.015] | −0.000 [−0.004, 0.004] |
| CL − BL | | +0.010 [0.005, 0.017] | −0.002 [−0.006, 0.003] |
| C − AL | +0.001 [−0.006, 0.009] | | |

- **Body signals improve detection** at both sizes, and the shuffled control does not.
- **Joint state helps detection only right after footstrikes**, the same pattern as for prediction.
- **Small C detects as well as the 47M events-only model.**

**Table 4.** Real moving objects: 786 windows, 72 positive (11 events, all while the robot stands still).
Sources: `results/phase6/imo/labels_test_auroc.csv`, `labels_test_paired.csv`.

Window AUROC (deviance, mean over 3 seeds):

| model | AUROC |
|---|---|
| A | 0.822 |
| B | 0.836 |
| C | 0.839 |
| E | 0.830 |
| AL | 0.743 |
| BL | 0.814 |
| CL | 0.817 |
| EL | 0.735 |

Paired AUROC differences (sequence CIs):

| contrast | difference |
|---|---|
| CL − AL | +0.074 [0.045, 0.098] |
| CL − EL | +0.082 [0.046, 0.112] |
| EL − AL | −0.008 [−0.016, 0.001] |
| C − A | +0.017 [0.006, 0.024] |
| B − A | +0.014 [0.006, 0.021] |
| C − E | +0.010 [−0.002, 0.019] |
| E − A | +0.007 [0.004, 0.010] |

Excluding the flicker negatives leaves the conclusions unchanged
(`results/phase6/imo/labels_excl_flicker_negative_test_paired.csv`). On real data:
- **Body signals clearly help the 47M models.**
- **For the 3M models the shuffled control already gains**, so the gain cannot be attributed to timing.
- **The 47M events-only models detect worse than the 3M ones.** Fig. (c) suggests why: the models extrapolate
  real movers that were already visible in the input, and a better events-only predictor explains more of the
  object away.
- **Small set:** this is 11 events, and none falls near a footstrike, so it cannot test the post-strike case.

### 5.3 Uncertainty-normalized residual

- **Uncertainty adds almost nothing.** We used the 3-seed ensemble variance as the uncertainty, the cheapest
  option, with no retraining. On val, the best weight K = 30 raised mean synthetic AUROC from 0.8219 (K = 0,
  plain Pearson) to 0.8228 (`results/phase6/imo/val_choice.json`).
- **The scoring function matters much more than uncertainty.** The Pearson residual itself raises test AUROC
  over deviance: A 0.759 vs 0.695, CL 0.811 vs 0.768 for the ensemble (`results/phase6/imo/synthetic_test_auroc.csv`).
- **Post-strike false positives are not reduced:**
  - At 80% TPR, the normalized score's false-positive rate is higher than the ensemble deviance's.
  - Near footstrikes the CIs mostly include zero (e.g. A +0.036 [−0.024, 0.096]).
  - Elsewhere it is significantly higher (A +0.107 [0.048, 0.157]) (`results/phase6/imo/synthetic_test_fpr.csv`).
  - The ROC curves cross: the AUROC gain comes from the low-threshold regime.
- **Calibration (val, no objects; `results/phase6/imo/figs/val_reliability.png`):** the predicted occupancy
  1 − exp(−μ) tracks the observed occupancy closely. The Pearson residual is overdispersed at high rates, and
  K = 30 over-corrects there.

### 5.4 Impact cleanup and feature tracking (Fig. (b), Table 5)

Sources:
- `results/phase6/tracking/test_summary.csv` (Table 5).
- `test_contrasts.csv` and `test_per_env.csv` (paired contrasts).
- `verifier.csv` and `verifier_vs_raw.csv` (written by `scripts/p6_tracking_verify.py`).
- `val_choice.json` (thresholds).
- `figs/tracking_vs_footstrike.png` (Fig. (b)).

Contrasts resample whole test sequences unless marked otherwise. A positive estimate means the first-named
condition has the lower track-loss rate.

**Thresholds.** For every predictor family, val chose the grid edge that removes the fewest events: mask@1.2 and
keep@0.1. Val already preferred as little cleaning as the grid allowed.

**Table 5.** Track-loss rate and forward-backward (FB) error (px) of surviving tracks, test, mean over 3 seeds
(1 for the warp). Near is the 0 to 30 ms window after a footstrike. "Kept" is the fraction of events kept, over
all bins.

| condition | loss, near | loss, elsewhere | FB, near | FB, elsewhere | kept |
|---|---|---|---|---|---|
| raw events | 0.0213 | 0.0191 | 0.0937 | 0.0840 | 1.0000 |
| subtract, A | 0.0440 | 0.0362 | 0.1333 | 0.1221 | 0.5217 |
| subtract, B | 0.0452 | 0.0360 | 0.1360 | 0.1241 | 0.5087 |
| subtract, C | 0.0452 | 0.0356 | 0.1357 | 0.1234 | 0.5101 |
| subtract, E | 0.0436 | 0.0363 | 0.1330 | 0.1220 | 0.5231 |
| subtract, warp | 0.0643 | 0.0590 | 0.1365 | 0.1297 | 0.6042 |
| mask, A | 0.0556 | 0.0458 | 0.1502 | 0.1360 | 0.4850 |
| mask, B | 0.0518 | 0.0438 | 0.1502 | 0.1358 | 0.4776 |
| mask, C | 0.0525 | 0.0436 | 0.1510 | 0.1356 | 0.4782 |
| mask, E | 0.0566 | 0.0463 | 0.1508 | 0.1363 | 0.4856 |
| mask, warp | 0.0484 | 0.0396 | 0.1344 | 0.1221 | 0.5014 |
| keep, A | 0.0230 | 0.0207 | 0.0895 | 0.0715 | 0.8667 |
| keep, B | 0.0231 | 0.0207 | 0.0894 | 0.0713 | 0.8688 |
| keep, C | 0.0230 | 0.0207 | 0.0895 | 0.0713 | 0.8691 |
| keep, E | 0.0231 | 0.0207 | 0.0895 | 0.0715 | 0.8664 |
| keep, warp | 0.0207 | 0.0200 | 0.0863 | 0.0708 | 0.8669 |

**Findings:**
- **No learned cleaner beats raw events on track loss.**
  - Every learned cleaner raises track loss, near strikes and elsewhere, with sequence CIs excluding zero
    (`verifier_vs_raw.csv`).
  - Subtracting B's prediction changes near-strike loss by -0.0236 [-0.0364, -0.0123]. Masking with B changes it
    by -0.0304 [-0.0415, -0.0191].
  - The only near-strike loss estimate above zero is keep with the warp, +0.00051 [-0.00086, 0.00161], whose
    CI includes zero.
- **Keep-only lowers FB error but costs tracks.** It reduces FB error for every predictor, e.g. B elsewhere
  +0.0127 px [0.0100, 0.0160]. It slightly raises track loss (B elsewhere -0.0030 [-0.0043, -0.0020]).
- **The 2.1 check passes, but only in a relative sense** (`verifier.csv`):
  - With the mask cleaner, B and C both lose fewer tracks near strikes than A and E.
  - B vs A: +0.0035 [0.0015, 0.0058]. B vs E: +0.0045 [0.0024, 0.0066].
  - C vs A: +0.0029 [0.0012, 0.0050]. C vs E: +0.0039 [0.0022, 0.0059].
  - Per-environment CIs exclude zero in 4 of 4 environments for B against both A and E. For C, they exclude
    zero in 3 of 4 against A (not home2) and 4 of 4 against E.
  - No other kind and metric pair passes; subtract and keep show no reliable B or C advantage.
- **Three qualifications of that pass:**
  1. The body-conditioned masks only damage tracking less. They are still worse than not cleaning.
  2. The advantage is not specific to footstrikes at sequence level. B over A is also positive elsewhere
     (+0.0020 [0.0007, 0.0031]). The near-minus-elsewhere difference has a CI including zero for B vs A, C vs A
     and C vs E. It excludes zero only for B vs E (+0.0021 [0.0001, 0.0040]).
  3. The geometric warp is a better masker than B or C elsewhere. B mask vs warp mask, elsewhere:
     -0.0042 [-0.0078, -0.0012]. Near strikes the CI includes zero.
- **Interpretation.** In this setup, removing predicted events removes the edges LK tracks, and better event
  prediction (lower NLL) does not make a better cleaner. Ego-motion events are signal for a tracker, not noise.
  A cleaner would need to target impact-specific events, such as vibration texture, rather than everything
  the model predicts. We did not test this.

Claim 12 is therefore not supported as stated. The narrower result, that body-conditioned masks hurt tracking
less than events-only or shuffled masks, holds.

### 5.5 Tracking scored against ground-truth poses

Sec. 5.4 scores tracks by survival and forward-backward consistency only. Here every track is checked against
CEAR's FasterLIO poses (10 Hz), which cover 9 of the 14 test sequences (all classroom and lab2 sequences and
kitchen_hdr_trot; none for home2 and three kitchen sequences).

Sources:
- `src/p6_tracking_gt.py` (tracking with ids, ground-truth reprojection).
- `scripts/p6_tracking_gt_analyze.py`.
- `results/phase6/tracking_gt/gt_lag.json`, `convention.json`, `summary.csv`, `contrasts.csv`.

**Ground truth.**
- The poses are of the IMU frame, not the lidar frame. The camera pose is the IMU pose times the inverse of
  the event-to-IMU extrinsic.
- They lag the IMU clock. Per sequence, the shift that best matches the gyro is between -20000 and -10000 us.
  It lowers the rotation RMSE against the integrated gyro from 0.65 to 1.09 deg unshifted to 0.46 to 0.84 deg
  (`gt_lag.json`).
- A track endpoint is reprojected with the depth camera (nearest depth frame within 60 ms) and the two poses.
  On raw-event tracks, the median error is 1.476702094078064 px, against a median track displacement of
  2.631218671798706 px, which is what a zero-motion prediction would score (`convention.json`).

**Metric.** For each pair of consecutive 30 ms frames: survival (fraction of tracks kept), and verified (fraction
of starting tracks that survive and land within 2 px of the ground-truth reprojection). A strike interval holds at
least one IMU footstrike (4419 of 10865 intervals). Contrasts resample whole sequences; positive means the first
condition has more verified tracks.

**Two new cleaners aimed at impacts,** added because Sec. 5.4 found that removing all predicted events hurts:
- **gate:** the mask cleaner applied only in the 0 to 30 ms after an IMU footstrike; raw events elsewhere.
- **bodydiff:** subtract only the part of B's (or C's) prediction that exceeds the events-only prediction A of
  the same seed, i.e. the events the body signal adds.

**Findings** (`contrasts.csv`, verified tracks, strike intervals unless stated):
- **subtract and mask still hurt.** B subtract vs raw: -0.1110 [-0.1320, -0.0855]. B mask vs raw:
  -0.2039 [-0.2712, -0.1347].
- **The impact-targeted cleaners do not help.**
  - gate is the worst cleaner near strikes. B gate vs raw: -0.3454 [-0.4744, -0.2173]; survival -0.4838
    [-0.6402, -0.3174]. Masking whole impact frames removes the frames the tracker needs.
  - bodydiff removes little and still costs tracks. B bodydiff vs raw: -0.0059 [-0.0085, -0.0029].
  - C is not better than B for either: C gate vs B gate -0.0024 [-0.0037, -0.0011]; C bodydiff vs B bodydiff
    -0.0009 [-0.0027, 0.0004].
- **keep is the only learned cleaner that beats raw events, and only slightly.** B keep vs raw: +0.0076 [0.0049,
  0.0099]; C keep +0.0076 [0.0058, 0.0094]. Elsewhere the CIs include zero. With ground truth, keep's lower FB
  error in Sec. 5.4 turns into more correct tracks near strikes.
- **Body signals make keep better than events-only or shuffled keep, mainly near strikes.**
  - B keep vs A keep: +0.0028 [0.0009, 0.0047]. C keep vs A keep: +0.0028 [0.0012, 0.0045].
  - B keep vs E keep: +0.0021 [0.0006, 0.0038]. C keep vs E keep: +0.0020 [0.0005, 0.0037].
  - For C, near minus elsewhere excludes zero against A (+0.0031 [0.0015, 0.0046]) and E (+0.0022 [0.0007,
    0.0036]). For B, it does not.
- **The geometric warp is the best cleaner.** geo keep vs raw: +0.0277 [0.0182, 0.0376]. B keep vs geo keep:
  -0.0201 [-0.0283, -0.0122]. The warp also beats B and C as a masker near strikes (B mask vs geo mask
  -0.0195 [-0.0295, -0.0100]).
- **The Sec. 5.4 relative pass for masks reappears.** B mask vs A mask, near minus elsewhere: +0.0108 [0.0056,
  0.0155]; C mask vs E mask +0.0114 [0.0081, 0.0147]. Masks are still far worse than raw.

So with ground truth, a body-conditioned keep cleaner gives a small, real gain over raw events near footstrikes,
and joint state makes it footstrike-specific. A calibrated geometric warp used the same way gains more (+0.0277 vs
+0.0076). Better event prediction still does not make a better cleaner.

### 5.6 Footstrike definition and never-used sequences

Sources: `scripts/p6_footstrike_robust.py`, `src/p6_eval_excluded.py`,
`results/phase6/footstrike_robust/consensus_test.csv`, `consensus_counts.csv`, `excluded_contrasts.csv`,
`excluded_per_env.csv`. Positive means the first model has lower NLL.

**Consensus footstrikes.** "Near" is redefined as 0 to 30 ms after an IMU footstrike that has a kinematic
touchdown within 20 ms. Bins near only one definition are dropped. C vs B, near minus elsewhere
(`consensus_test.csv`):
- 3M: 0.0016 [-0.0002, 0.0031] (sequences), [-0.0001, 0.0022] (environments). Not significant.
- 47M: 0.0022 [0.0002, 0.0039] (sequences), [0.0003, 0.0029] (environments). Significant.
- With kinematic footstrikes alone, both sizes exclude zero: 3M 0.0014 [0.0002, 0.0025], 47M 0.0015
  [0.0002, 0.0029] (sequences).

The post-footstrike joint-state effect therefore does not depend on the IMU strike detector for the 47M models.
For the 3M models it is not significant when only strikes both detectors agree on are counted.

**The 26 never-used sequences.** The trained checkpoints, with training normalization, were evaluated on the
sequences excluded from the split (`excluded_contrasts.csv`):
- **Blinking light** (10 sequences, 5 environments). The IMU gain holds: B vs A +0.0207 [0.0163, 0.0249] (3M)
  and +0.0172 [0.0136, 0.0208] (47M), sequence resampling. Joint state adds a little: C vs B +0.0030 [0.0022,
  0.0037] (3M), +0.0031 [0.0020, 0.0041] (47M). E is not better than A.
- **Backflips** (16 sequences, 8 environments never seen in training). **Body conditioning hurts.**
  - B vs A: -0.0671 [-0.1000, -0.0452] (3M) and -0.1047 [-0.1560, -0.0700] (47M). The sign is negative in all
    8 environments at both sizes (`excluded_per_env.csv`).
  - The damage is largest after strikes and landings: B vs A near minus elsewhere -0.0501 [-0.0875, -0.0245]
    (3M), -0.0670 [-0.1193, -0.0316] (47M).
  - Joint state recovers part of it: C vs B +0.0148 [0.0081, 0.0246] (3M), +0.0469 [0.0349, 0.0649] (47M).
    C is still worse than A: -0.0523 [-0.0756, -0.0365] (3M), -0.0579 [-0.0929, -0.0348] (47M).
  - Shuffled timing (E) is slightly worse than A: -0.0031 [-0.0037, -0.0023] (3M).

The backflip sequences combine new environments with motion far outside training (flips and hard landings), so
the two causes cannot be separated. The blinking sequences change lighting but not motion, and keep the gain. The
honest reading is that the IMU conditioning learned here does not transfer to unseen, much more violent motion,
and makes predictions worse than ignoring the body.

## 6 Footstrike signature and synchronization

**Event lag behind gyro speed** (`results/phase6/sync/footstrike_sync_gyro.csv`):
- **Well-lit (26 sequences):** median 1.92 ms, IQR 0.89 to 3.25 ms; within-sequence SD over 30 s blocks has a
  median of 1.40 ms.
- **HDR (8 sequences):** median 21.0 ms.
- **Dark (6 sequences):** median 46.3 ms.

The well-lit result supports a 10 ms binning. The HDR and dark lags may be pixel latency in low light, or the
estimator failing on a weak response; we cannot separate the two.

A CNN on 5 event maps detects IMU footstrikes from events alone with test F1 0.552 (±20 ms)
(`results/phase5/touchdown_cnn_4k.csv`).

## 7 Limitations

- **Four test environments.** Environment-level CIs from 4 clusters are crude. Effects beyond the IMU rest on
  few environments; the C vs B near-strike effect shrinks to 0.0010 NLL without classroom.
- **No transfer to violent unseen motion.** On 16 backflip sequences in 8 unseen environments, IMU conditioning
  makes prediction worse in every environment (Sec. 5.6). The blinking-light sequences, with familiar motion,
  keep the gain. We cannot tell whether the new environments or the new motion cause the failure.
- **home2 never shows the footstrike effect.** There, footstrikes produce no event-rate response (peak over
  baseline 0.98 and 1.03, against 1.06 to 1.92 in other well-lit test sequences). About half its bins are
  non-locomotion (`results/phase6/audit/home2_stats.csv`). It is kept in every aggregate.
- **Footstrikes are inferred from the IMU.**
  - Agreement with joint-kinematic touchdowns is moderate in trot (recall 0.51 to 0.85) and poor in
    mixed-gait sequences (as low as 0.01) (`results/phase6/audit/footstrike_vs_kinematic.csv`).
  - IMU-defined windows partly favour IMU-conditioned models: with kinematic footstrike times the C vs B
    near-strike effect drops from 0.0024 to 0.0014 NLL, though its CI still excludes zero (audit item 4,
    `results/phase6/audit/contrasts_kinematic_near.csv`).
  - With consensus footstrikes (both detectors agree), the effect stays significant for 47M models but not for
    3M models (Sec. 5.6). CEAR has no contact sensors, so no footstrike definition is ground truth.
- **Planned motion is approximated by recorded future joint angles,** because CEAR logs no motor commands.
  These include passive impact deflection, so D is an upper bound on what a plan could provide (audit item 3).
- **Small absolute gains beyond the IMU.** C over B is 0.78% to 1.25% NLL; D over C is not reliable.
- **Small real moving-object set.**
  - 11 events and 72 positive windows, all while the robot stands still.
  - Labeled by one annotator (the assistant), with the second pass in the same session.
  - The random negatives were checked only on a sample (48 of 600).
- **Synchronization in HDR and dark scenes** is uncertain (Sec. 6).
- **Ground-truth tracking covers 9 of 14 test sequences** and none of home2 (Sec. 5.5). The FasterLIO poses are
  lidar-inertial estimates at 10 Hz with a 10 to 20 ms clock shift we estimated ourselves, not motion capture.
- **One dataset, one robot.**

## 8 Future work

- **Condition on real motor commands.** Turn the forecaster into an action-conditioned world model, testing
  whether commanded motion carries information that history does not (Sec. 5.1, D).
- **Use the residual in closed loop,** e.g. as an obstacle and intruder signal for avoidance, where latency and
  false-alarm rate matter more than AUROC.
- **Reference-frame disambiguation.** Put the robot on a moving platform (cart, turntable, treadmill), where
  IMU and camera disagree. This separates "I moved" from "the world moved", which body-only conditioning cannot.
  It needs simulation or new recordings.
- **Other datasets:**
  - M3ED Spot sequences, a second legged platform.
  - DSEC detection labels, for real movers at scale.
  - DDD20 steering and throttle, as actions.
- **Latent-space prediction scored by downstream detection,** instead of pixel NLL. The real-object results show
  that a better pixel predictor can be a worse detector.
