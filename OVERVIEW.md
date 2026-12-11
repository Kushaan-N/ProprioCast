# ProprioCast: overview

**Question.** Can a legged robot predict what its event camera will see next, using its own body signals
(IMU, joint angles)? And does that help most right after footstrikes, when impacts shake the camera?

**Setup**
- **Data:** CEAR dataset (MIT Mini Cheetah, DVXplorer Lite event camera, 400 Hz IMU, 100 Hz joint angles), split
  by environment into train, val and test.
- **Task:** from 100 ms of past events (10 bins of 10 ms, 2 polarities, 160×120), predict the next 50 ms
  (5 bins).
- **Model:** a SimVP-gSTA video-prediction backbone, conditioned on proprioception with FiLM, and in later
  versions also cross-attention. There are two sizes: 3M and 47M parameters.
- **Runs:**
  - A: events only
  - B: + past IMU
  - C: + past joint angles and velocities
  - D: + future joint angles, a stand-in for planned motion
  - E: proprioception with its timing shuffled (control)
- **Metrics:** Poisson NLL, MSE and IoU, with bootstrap CIs, broken down by time since footstrike.

## Main results

| finding | evidence |
|---|---|
| **IMU conditioning clearly helps** | B beats A by ≈5% NLL and 12–13% MSE at both sizes. Small B beats the 15× larger events-only model |
| **Joint state helps more right after footstrikes** | C over B: about 2× larger gain in the 30 ms after a strike (CI excludes 0); 3/3 seeds, 3/4 test environments |
| **Future joint angles add little** | They are 95–99% predictable from the past. A small gain appears only in "surprising" windows after strikes, with the large model |
| **The effect is real, not extra inputs** | The timing-shuffled control (E) falls back to events-only (A) every time |
| **Learning beats geometry** | Even events-only beats the best geometric warp (rotation + translation + depth) by ≈47% NLL; C and CL by 50–52% |

## Follow-ups (Phase 5)
- **Moving-object detection:** the prediction residual works as an "efference copy" for spotting things the
  robot did not cause. On synthetic moving objects, proprioception raises AUROC by +0.03–0.04 and pixel AP by
  11–14%, about the same gain as a 15× larger model.
- **Footstrike signature:**
  - The event rate peaks about 2 ms after impact.
  - Events lag the gyro by a median 1.9 ms in well-lit scenes, which checks the timestamp sync.
  - A CNN detects touchdowns from events alone at F1 ≈ 0.55.
- **Novelty:** the literature review found no prior work that predicts event-camera output from the robot's own
  body state.

## Caveats
- There are only 4 test environments, and one of them (home2) never shows the footstrike effect.
- Footstrike times are inferred from the IMU.
- "Planned motion" is recorded future joint angles, because CEAR logs no motor commands.
- Effects beyond the IMU are small in absolute terms.

## Where things are
- `REPORT.md`: the full write-up, Phases 0–5.
- `reports/Proprioceptive event prediction novelty.md`: literature review and open directions.
- `results/`: tables and figures (`phase4/` small model, `phase5/` everything else).
- `src/`: data, model, training and baselines. `scripts/`: analyses. `README.md`: how to run.
