# Real moving-object labels: protocol

**Goal:** a test-split set of windows that contain independently moving objects (IMOs), found without using any
model being evaluated, and labeled at the granularity of the Phase 5 metric (per target bin, pixels).

## 1. Candidate search (model-free): `scripts/p6_imo_candidates.py`
Candidates come from two sources, computed over all stride-5 test windows (the evaluation windows):
- **quiet:** the robot is still for the whole 150 ms window (max gyro norm < 0.15 rad/s and mean |joint
  velocity| < 0.3 rad/s in every bin). The target-bin event count must be > 3× the sequence's median over quiet
  windows, and the top 1% of 8×8 blocks must hold > 15% of the target events.
- **burst:** the target-bin event count is < 1.5× the sequence median (no whole-image ego-motion burst), and
  the top 1% of 8×8 blocks hold > 35% of the events.

Neither source uses runs A–E or AL–EL, the geometric warp, or any learned residual.
- **Selection bias:** both sources favour compact, high-contrast movers, and the quiet source favours moments
  when the robot stands still. In those windows ego-motion produces few events, so detection is easier for every
  predictor. This bias does not favour any one model.
- **Result:** 3,641 of 32,543 windows are quiet. Candidates: 39 quiet and 166 burst windows, merged into 71
  clips (consecutive windows ≤ 10 bins apart).

## 2. Verdicts (pass 1, the annotator viewed contact sheets: input bins 0, 5, 9 and the 5 target bins)
Each clip gets one of four verdicts:
- **object:** a compact blob that moves across the image on a trajectory inconsistent with the static scene
  (12 clips, merged into 11 events: E1–E11).
- **flicker:** a static spot of mixed polarity that blinks in place, a light source in home2 (20 clips). It is
  not motion, so it is used as a separate negative class and reported with and without.
- **static structure:** bright high-contrast structures in HDR scenes (light fixtures, door frames) that move
  only with ego-motion (35 clips). These are hard negatives.
- **unsure:** a sudden scene-wide onset when the robot starts to move, tiny 2–3 px spots, or textured flicker
  (4 clips). These are excluded from every set.

## 3. Pixel labels (derived, `scripts/p6_imo_labels.py`)
- For each event, the annotator gives the bin range in which the object is visible and one or two rectangular
  regions of interest (ROI) that contain its whole path. The flicker spot is kept outside the ROIs.
- Per target bin, the label box is the bounding box (+1 px) of all 8-connected components with ≥ 4 active
  pixels inside the ROI.
- A window is positive if at least one of its target bins has a box.
- Windows within 20 bins of an event that have no box are dropped, not used as negatives.

## 4. Negatives
- **Hard negatives:** every window of the static-structure clips (52 windows).
- **Flicker negatives:** every window of the flicker clips (62 windows).
- **Random negatives:** 600 random stride-5 test windows at least 200 bins from every candidate clip and event.
  A random 48 of them were viewed as the sum of their 5 target bins, and no IMO was seen. A small or
  low-contrast mover at that resolution cannot be ruled out.

## 5. Re-labeling and agreement
- A random 20% of the 71 candidate clips (seed 7, 14 clips) was re-labeled in a second pass from freshly
  rendered sheets, in shuffled order, with clip ids hidden and without looking at pass 1.
- Agreement is reported in `agreement.csv`: verdict agreement, and for clips that are objects in both passes,
  the mean IoU of the per-bin label boxes derived from each pass's ROIs.
- **Limitation:** both passes were made by the same annotator (the assistant) in the same session, not a few days
  apart. This measures consistency of the procedure, not inter-annotator agreement.

## 6. What this set can and cannot test
- All 72 positive windows (11 events) fall while the robot is standing still, typically about 11 s into a
  recording. None is in a post-strike window (`labels_counts.csv`, and `quiet`/`strike_near` in
  `all_windows_stats.csv.gz`).
- Most random negatives come from walking: 8.3% are quiet and 30.3% are near a strike.
- So the real set tests whether the residual separates real movers from ego-motion residuals. It cannot test
  detection during footstrikes.

## 7. Counts
- Final counts: `labels_counts.csv` (windows per kind) and `labels_events.csv` (positive windows per event).
- Every reported number also states the number of positive windows and of events.
