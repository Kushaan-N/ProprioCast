# Event-camera forecasting and IMU / ego-motion fusion: prior work relevant to proprioception-conditioned event prediction

Project being positioned: predict the next 50 ms of event-camera output (5 x 10 ms bins, 2-polarity count maps, 160x120) on a Mini Cheetah (CEAR dataset, DVXplorer Lite) with a SimVP backbone conditioned on proprioception (past IMU; IMU + joint angles/velocities; plus future joint angles; timing-shuffled control). Learned models beat a geometric IMU-rotation warp baseline.

Search date: 2026-12-11. Tools: alphaXiv (search plus full-text reads), arXiv abstract pages, web search. "Verified" means I read the paper text or abstract in this session. "From memory / not verified this session" means the citation is standard but I did not re-open it here.

---

## Q1. Event-based future prediction / forecasting: what exists, and does any of it condition on IMU, ego-motion or actions?

### Takeaway
There is now a small, fast-growing line of work that forecasts future event representations from past events only: F3 (2025), E-Motion (NeurIPS 2024), E-TIDE (2026), EventWorld (Dec 2026), LongE2V (2026). None of the papers I verified conditions the forecast on IMU, ego-motion measurements, joint state or commands. Most use static or handheld cameras (traffic, tracking benchmarks). E-TIDE explicitly lists moving-camera, ego-motion-driven forecasting as future work. The only event world models that take robot actions are simulated manipulation models (DEWM, Dec 2026). They predict object state or latents, not dense future event maps from a body-mounted camera on a moving robot.

### Cited Findings

**F3, Fast Feature Field (Das, Daniilidis, Chaudhari; UPenn; arXiv 2025-09-29)**
- What it does: learns a representation by predicting future events from past events. A multi-resolution hash encoder plus deep-sets pooling encodes past events in [t-Δt, t). A linear head predicts future events in [t, t+Δt) with a class-weighted focal loss. Default Δt = 20 ms, with timestamps discretized at 1 ms. — [arXiv 2509.25146](https://arxiv.org/abs/2509.25146)
- Platforms: data from a car, a quadruped robot (Spot, in M3ED) and a flying platform (M3ED, DSEC, MVSEC). Downstream uses are optical flow, semantic segmentation and monocular depth. It runs at 120 Hz at HD and 440 Hz at VGA. — [arXiv 2509.25146](https://arxiv.org/abs/2509.25146)
- What it does NOT do: there is no IMU, action or proprioceptive input. A full-text search of the paper for "IMU", "inertial", "action" and "proprio" found no conditioning use. Future-event prediction is a pretext task for learning a representation, not an evaluated forecasting product. The horizon is a short 20 ms window. The quadruped data is Spot (in M3ED), not an agile or flipping gait. — [arXiv 2509.25146](https://arxiv.org/abs/2509.25146)
- Venue not confirmed in this session (preprint as read).

**E-Motion: Future Motion Simulation via Event Sequence Diffusion (Wu, Zhu, Hou, Shi, Wu; Xidian / CityU HK; NeurIPS 2024; arXiv 2024-10-11)**
- What it does: fine-tunes Stable Video Diffusion to generate future event-voxel sequences (out to about t=20 frames) from a short event prompt. It adds PPO-based "motion alignment" with FVD/SSIM rewards. — [arXiv 2410.08649](https://arxiv.org/abs/2410.08649)
- Data: VisEvent (DAVIS346) and EventVOT (1280x720), which are object-tracking datasets, plus qualitative results on BS-ERGB. Inputs are cropped and resized to 128x128. Baselines include SimVP, TAU and PredRNNv2 retrained on events. — [arXiv 2410.08649](https://arxiv.org/abs/2410.08649)
- What it does NOT do: there is no IMU, ego-motion or action conditioning. The only input is the event prompt, with CLIP features of event voxels. It is not set on a robot. The model has about 1.5 B parameters and takes about 8.5 s per rollout (figures from E-TIDE's Table I). — [arXiv 2410.08649](https://arxiv.org/abs/2410.08649); [arXiv 2603.27757](https://arxiv.org/abs/2603.27757)

**E-TIDE: Fast, Structure-Preserving Motion Forecasting from Event Sequences (Sen, Cottereau, Cuperlier, Sim; NUS / CNRS; arXiv 2026-03-29, v2 2026-07-01)**
- What it does: deterministic single-pass forecasting of 2-channel (ON/OFF) binary occurrence maps. The protocol is 10 bins in to 10 bins out at 30 Hz, which is a 333 ms horizon. Inputs are 128x128. The architecture packs time into channels and uses large-kernel depthwise mixing with an activity-masked gate. The loss is polarity-aware focal loss plus a temporal-difference KL regularizer. — [arXiv 2603.27757](https://arxiv.org/abs/2603.27757)
- Data and results: eTraM (static traffic camera) and E-3DTrack. With 0.4 M parameters and 3.1 ms runtime it beats E-Motion and SimVP on mIoU/aIoU. On eTraM it scores mIoU 0.551 vs SimVP 0.534 vs E-Motion 0.362. — [arXiv 2603.27757](https://arxiv.org/abs/2603.27757)
- What it does NOT do: there is no IMU or action input. The camera is mostly fixed. The conclusion says: "Extending E-TIDE beyond fixed-camera monitoring to moving-camera settings such as driving and aerial robotics is another promising direction, where ego-motion introduces new challenges for event-native forecasting." — [arXiv 2603.27757](https://arxiv.org/abs/2603.27757)
- E-TIDE's related-work section calls E-Motion "the closest existing work" to multi-step event-frame forecasting. It also cites Bu et al. 2023 ("Predictive temporal attention on event-based video stream", IGSC 2023) as an earlier one-step next-event-frame predictor used for gating and energy saving. I did not verify Bu et al. independently. — [arXiv 2603.27757](https://arxiv.org/abs/2603.27757)

**EventWorld: Forecasting Future Geometry from Events Alone (Wuhan UT / NTU / USTC; arXiv 2026-12-02)**
- What it does: forecasts future scene geometry (depth) at a queried horizon from event streams only, using pretrained structure and motion encoders. It needs no depth or pose labels. — [arXiv 2612.03691](https://arxiv.org/abs/2612.03691)
- What it does NOT do: the abstract mentions no IMU, ego-motion or action input. The target is geometry, not future events. Datasets are not named in the abstract. — [arXiv 2612.03691](https://arxiv.org/abs/2612.03691)

**Other 2026 event-future papers (abstract-level only)**
- LongE2V (arXiv 2026-07-09): video diffusion for event-to-video reconstruction, prediction and interpolation. It predicts intensity video, not events, and is not body-state conditioned as far as the listing shows. — [arXiv 2607.08770](https://arxiv.org/abs/2607.08770)
- UniDynamics (arXiv 2026-10-02): generates future RGB, depth and flow from a single event-RGB pair, "without requiring long histories or control priors". — [arXiv 2610.03473](https://arxiv.org/abs/2610.03473)
- Event-WAM (Yonsei; arXiv 2026-11-25): a world-action model for manipulation. It uses event representations derived from RGB demonstrations as auxiliary future supervision inside joint RGB-Event latent flow matching, and works "without requiring event observations". It is a policy-learning model in which future events are a target. I could not confirm from the abstract whether action or proprio inputs condition the event branch. — [arXiv 2611.33917](https://arxiv.org/abs/2611.33917)

**DEWM: Disentangled Event World Model for Robotic Manipulation (Luo, Zhai, Cao; USTC; arXiv 2026-12-06)**
- What it does: an RSSM (Dreamer-style) event world model trained "solely from event streams and robot actions". It forecasts object trajectories and latent states over 0.1–1.2 s and decodes edge-density and event-count maps. It is evaluated on a simulated ManiSkill3 "EventManip" benchmark (with five contrast thresholds and counterfactual action branches), on threshold-thinning tests with real EVIMO2 data, and in closed-loop pushing. — [arXiv 2612.09639](https://arxiv.org/abs/2612.09639)
- It explicitly notes that arm motion itself produces dense events that standard rollout objectives confuse with object motion. This is a self-induced-event problem in manipulation. — [arXiv 2612.09639](https://arxiv.org/abs/2612.09639)
- What it does NOT do: the camera is a static third-person camera, not body-mounted. There is no IMU and no proprioceptive joint state; inputs are end-effector-level actions. Event data is mainly simulated. The metric is 3D object-position error, not dense future-event fidelity. The authors' own benchmark table says existing event datasets "record passive driving or handheld tracking without robot control signals". — [arXiv 2612.09639](https://arxiv.org/abs/2612.09639)

**Motion-aware Event Suppression (UZH RPG; RSS 2026). Also forecasts, but forecasts masks and flow (see Q2).** — [arXiv 2602.23204](https://arxiv.org/abs/2602.23204)

### Inferences
- In the event-forecasting literature, the input is always past events only, sometimes with an RGB frame or text-free diffusion priors. Conditioning the forecast on IMU, joint state or future joint commands appears to be unexplored for dense future-event prediction. The closest action-conditioned work (DEWM) is simulated, uses a static third-person camera, and targets manipulation object state.
- None of the forecasting papers uses a body-mounted camera on an agile legged robot as its main benchmark. F3 includes Spot data, but only for representation learning. The project's setting (Mini Cheetah, gait-induced impacts, backflips, 10 ms bins, 50 ms horizon) is distinct.
- The project's backbone, SimVP, is a standard strong baseline in this literature. E-TIDE and E-Motion both retrain SimVP on events, and in E-TIDE SimVP is the strongest RGB-origin baseline. This gives the project a credible, comparable architecture. Reporting mIoU/aIoU on occurrence maps, as E-TIDE and E-Motion do, would make results directly comparable.
- Horizon comparison: F3 forecasts 20 ms, the project forecasts 50 ms, Motion-aware Suppression 100 ms, E-TIDE 333 ms, and DEWM 0.1–1.2 s (object state). The project sits in the short-horizon, high-rate regime where ego-motion dominates event generation.

### Gaps
- The exact venue for F3 was not verified. EventWorld's and E-Motion's horizon in milliseconds was not confirmed (E-Motion is given in frames).
- "EventDiffusion" was not found as a distinct, verifiable paper in this session.
- I found no spiking or predictive-coding model that predicts future events conditioned on motor or IMU signals. Bu et al. 2023 is one-step and unconditioned according to E-TIDE's description, and I did not verify it.
- I did not check whether Event-WAM conditions its event branch on actions or proprioception (abstract only).

---

## Q2. Motion-aware event suppression (UZH RPG, arXiv 2602.23204, RSS 2026) and similar "predict ego-motion events, then remove them" work: what inputs do they use?

### Takeaway
UZH's Motion-aware Event Suppression uses events only. A conv-GRU network on 50 ms two-bin voxel grids segments independently moving objects (IMOs) and forecasts optical flow up to 100 ms ahead, then warps the mask forward to suppress events before they arrive. It uses no IMU and no body state. Earlier systems, such as Falanga et al.'s 2020 Science Robotics drone dodging, removed ego-motion events by geometric ego-motion compensation (from memory: IMU-based). None of these predicts the event stream itself.

### Cited Findings
- Authors: Pellerito, Messikommer, Cioffi, Cannici, Scaramuzza (UZH RPG). Accepted at RSS 2026. — [arXiv 2602.23204](https://arxiv.org/abs/2602.23204)
- Input: events in a Δt = 50 ms window, converted to a two-bin voxel grid. An n-stage conv-GRU encoder feeds two heads: a current IMO mask M_t and future dense optical flow ψ_{t→t+t_p}. The flow head is time-conditioned by cross-attention on a sinusoidal encoding of Δt_p ("Attention-based Time Conditioning"). The mask is warped forward with the predicted flow. — [arXiv 2602.23204](https://arxiv.org/abs/2602.23204)
- Losses combine supervised mask terms (BCE + Dice), supervised flow and an unsupervised contrast-maximization flow loss. Training data is EVIMO and DSEC. Results: 173 Hz, <1 GB memory, 100 ms anticipation (a "prediction age" of +94.2 ms after 5.8 ms runtime), a 67% R@0.5 improvement over an EV-IMO baseline, and an 8.7% ATE improvement when plugged into RAMP-VO. — [arXiv 2602.23204](https://arxiv.org/abs/2602.23204)
- What it does NOT do: it uses no IMU, odometry or body state; ego-motion is inferred from events. It predicts masks and flow, not future event counts. The platforms are handheld or indoor (EVIMO) and driving (DSEC), not legged robots. The paper lists "broader validation across diverse robotic platforms" and "mask misalignment under large ego-motion" as limitations. — [arXiv 2602.23204](https://arxiv.org/abs/2602.23204)
- Related event-only IMO segmentation methods cited by that paper: EV-IMO, Un-EVIMO, MSRNN, GConv, EVDodgeNet, and bio-inspired OMS filters. — [arXiv 2602.23204](https://arxiv.org/abs/2602.23204); EVDodgeNet [arXiv 1906.02919](https://arxiv.org/abs/1906.02919)
- Falanga, Kleber, Scaramuzza, "Dynamic obstacle avoidance for quadrotors with event cameras", Science Robotics 5(40), 2020 (DOI 10.1126/scirobotics.aaz9712). It separates static from dynamic events and dodges objects at about 10 m/s relative speed with about 3.5 ms latency. — [UZH news](https://www.news.uzh.ch/en/articles/2020/Moving_robot.html); [ZORA](https://www.zora.uzh.ch/entities/publication/a37f45b7-b5cc-45ea-b2c3-6c3191fb4928)
  - NOT VERIFIED this session: that the ego-motion compensation uses IMU angular rates to warp events before thresholding a time image. This is my recollection, and the PDF fetch returned 404.
- An asynchronous blob tracker for event cameras uses camera-mounted gyroscope measurements to predict ego-motion inside its filter. Without the IMU, the trajectories lag the ego-motion-compensated model. — [arXiv 2307.10593](https://arxiv.org/abs/2307.10593)
- M2E-UAV (2026) benchmarks onboard "motion-on-motion" tiny-UAV detection, where ego-motion activates background edges. — [arXiv 2605.10496](https://arxiv.org/abs/2605.10496)
- GeoIMO (2026) proposes geometry-driven, annotation-free independent-motion classification for automotive events. — [arXiv 2606.24499](https://arxiv.org/abs/2606.24499)

### Inferences
- The project inverts the suppression framing. Instead of inferring ego-motion from events and masking it, it predicts the self-induced event field from body state. A proprio-conditioned predictor could serve as the "expected ego-motion events" model in a suppression pipeline: residual = observed − predicted marks IMO or novel events. That is the "efference-copy / reafference" framing, and I did not find it in the event literature.
- The UZH paper's time-conditioned future-flow decoder and its forward mask warping are the closest architectural analogue to the project's multi-step forecast. Its flow-based forecasting is still a structured, geometry-like warp. The project's finding that learned models far beat a geometric IMU-rotation warp suggests that legged-robot event generation (impacts, translation, parallax, rolling-shutter-free sensor noise) is not well captured by rotation-only warps.

### Gaps
- I could not confirm whether any 2025–2026 suppression or segmentation paper uses IMU as an input to a learned suppression network. None turned up in searches.
- The Falanga 2020 IMU detail is unverified (see above).

---

## Q3. IMU-aided event motion compensation, contrast maximization with IMU or rotation priors, gyro-based warping, event-based VIO, and ego-motion-aware denoising: how do they relate to a learned, proprio-conditioned event predictor?

### Takeaway
IMU and events are fused extensively, but almost always in the estimation direction: events + IMU → pose, velocity or flow. Gyro-based warping (motion compensation) is the closest analogue to the project's geometric baseline. It is used inside VIO front-ends and trackers to sharpen event frames or predict feature motion. None of these methods learns to forecast the future event map from IMU or joint state. The project's IMU-rotation warp baseline is essentially this classical technique applied forward in time.

### Cited Findings
**Classical IMU-aided event processing and VIO**
- Rebecq, Horstschaefer, Scaramuzza, "Real-time visual-inertial odometry for event cameras using keyframe-based nonlinear optimization", BMVC 2017. Builds motion-compensated event frames using IMU-propagated motion, then runs keyframe VIO (my recollection of the method; the PDF link surfaced in search). — [BMVC 2017 PDF](https://bmva-archive.org.uk/bmvc/2017/papers/paper016/paper016.pdf)
- Ultimate SLAM (Vidal, Rebecq, Horstschaefer, Scaramuzza, RA-L 2018): events + frames + IMU. — [arXiv 1709.06310](https://arxiv.org/abs/1709.06310) (from memory; not re-opened)
- EVIO (Zhu, Atanasov, Daniilidis, CVPR 2017): event-based VIO with EM feature tracking. — CVPR 2017 (from memory; arXiv link not verified this session)
- ESVIO (Chen et al., RA-L 2023): stereo event VIO. — [arXiv 2212.13184](https://arxiv.org/abs/2212.13184) (from memory; ID not re-verified)
- PL-EVIO (Guan et al., T-ASE 2023): point-line event VIO. — [arXiv 2209.12160](https://arxiv.org/abs/2209.12160) (from memory; ID not re-verified)
- DEVO (Klenk et al., 3DV 2024): learned deep event VO with no IMU. — [arXiv 2312.09800](https://arxiv.org/abs/2312.09800) (from memory)
- DEIO (Guan et al., 2024): learned deep event-inertial odometry. — [arXiv 2411.03928](https://arxiv.org/abs/2411.03928) (from memory; ID not re-verified)
- IMU-Aided Event-based Stereo Visual Odometry (2024): uses gyroscope pre-integration as a prior to resolve yaw ambiguity in pose tracking. — [arXiv 2405.04071](https://arxiv.org/abs/2405.04071)
- TLEIO (ETH / Google, arXiv 2026-10-23): transformer-based tightly coupled learned event-inertial odometry. — [arXiv 2610.33356](https://arxiv.org/abs/2610.33356)
- EIPNet (arXiv 2026-11-26): uses inertial measurements for event-based 6-DoF relocalization. — [arXiv 2611.38076](https://arxiv.org/abs/2611.38076)
- EvEgoIMU (Keio / MPI, arXiv 2026-12-03): event + egocentric IMU fusion for 3D human motion capture. — [arXiv 2612.06320](https://arxiv.org/abs/2612.06320)
- Survey: "Event-based Sensor Fusion and Application on Odometry" (2024). — [arXiv 2410.15480](https://arxiv.org/abs/2410.15480)

**Contrast maximization and denoising with motion**
- ESMD, "Simultaneous Motion And Noise Estimation with Event Cameras" (Shiba et al., ICCV 2025). Jointly estimates motion (via the contrast-maximization warp) and per-event noise labels. Snippets did not show IMU use. — [arXiv 2504.04029](https://arxiv.org/abs/2504.04029); [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Shiba_Simultaneous_Motion_And_Noise_Estimation_with_Event_Cameras_ICCV_2025_paper.pdf)
- Iterative event-based motion segmentation by variational contrast maximization (2025). — [arXiv 2504.18447](https://arxiv.org/abs/2504.18447)
- Joint alignment and denoising via regret-based Pareto optimization (2026). The IMU role is unclear from the snippets. — [arXiv 2605.21096](https://arxiv.org/abs/2605.21096)

**Inverse direction (events → angular velocity)**
- Gehrig, Shrestha, Mouritzen, Scaramuzza, "Event-based angular velocity regression with spiking networks", ICRA 2020. Learns events → gyro-like rates, the inverse of the project's mapping. — [arXiv 2003.02790](https://arxiv.org/abs/2003.02790) (from memory; ID not re-verified)

**Legged-robot event perception (same lab / dataset lineage)**
- CEAR (formerly EAGLE): Zhu, Xiong, Kim (UMass), RA-L 2024. Contains DAVIS346 and DVXplorer event cameras, RGB-D, IMU, LiDAR and joint encoders on a Mini Cheetah, in more than 100 sequences (including gaits and backflips). — [arXiv 2404.04698](https://arxiv.org/abs/2404.04698); [project](https://daroslab.github.io/cear/Downloads)
- Event-camera VO for dynamic motion tracking of a legged robot using an adaptive time surface (Zhu et al., IROS 2023). Event + RGB-D direct sparse odometry on Mini Cheetah during jumping and landing. It notes that prior event estimators were not tested on legged robots. — [arXiv 2305.08962](https://arxiv.org/abs/2305.08962)
- M-SEVIQ (2026): multi-band stereo event visual-inertial quadruped dataset for rapid motion and challenging illumination. — [arXiv 2601.02777](https://arxiv.org/abs/2601.02777)
- Leg-kinematics VIO (no events): WALK-VIO [arXiv 2111.15164](https://arxiv.org/abs/2111.15164) and VILENS [arXiv 2107.07243](https://arxiv.org/abs/2107.07243).

**Event simulation from known camera motion**
- ESIM (Rebecq, Gehrig, Scaramuzza, CoRL 2018) generates events from a rendered scene plus a known camera trajectory. It is a physics- and rendering-based "events from ego-motion" generator that needs a 3D scene model. (From memory; not re-opened this session.)

### Inferences
- The relationship to the project:
  - Classical work treats the IMU as a geometric prior for warping events (rotation-only homography, or full SE(3) with depth). This is exactly the project's geometric baseline.
  - Learned event-inertial odometry (DEIO, TLEIO) fuses IMU in the estimation direction.
  - The project learns the forward generative map, body state → future events. It shows this map is substantially better than the rotation warp and that joint state adds information around footstrikes. That last point is a legged-specific signal (impact transients) with no analogue in drone or handheld VIO.
- Leg kinematics is used in legged VIO (WALK-VIO, VILENS), but I found no work using joint encoders to model or predict event output.
- A natural positioning statement follows from this. Prior IMU-event fusion compensates for ego-motion after events are observed. This work predicts self-induced events before they are observed, conditioned on proprioception: an efference-copy-style forward model.

### Gaps
- Several classic VIO citations were given from memory: Ultimate SLAM, EVIO, ESVIO, PL-EVIO, DEVO, DEIO, Gehrig 2020, ESIM and Gallego's angular velocity estimation. Their arXiv IDs should be double-checked before citing.
- I did not find a dedicated IMU-guided event denoiser paper. The search returned joint motion-and-noise methods without clear IMU use.

---

## Q4. Is there any work predicting events from robot body state (IMU, joints, commands) on any platform?

### Takeaway
I found no published work that predicts dense future event-camera output from IMU, joint state or motor commands of the robot carrying the camera, on legged robots, drones, manipulators or cars. The nearest neighbours are:
- DEWM (Dec 2026): action-conditioned event world model, simulated tabletop, static camera, object-state target.
- Event-WAM (Nov 2026): events as auxiliary future supervision in a manipulation world-action model.
- Physics- and rendering-based simulators (ESIM) that need a 3D scene.
- Gyro-driven ego-motion prediction inside trackers and VIO front-ends, which predicts feature motion, not event maps.

### Cited Findings
- DEWM is trained "solely from event streams and robot actions". It uses a static third-person view in ManiSkill3 simulation and forecasts object trajectories and latent event-count maps over 0.1–1.2 s. Its benchmark table claims that existing event datasets lack robot control signals, apart from REASSEMBLE (RSS 2025), which has real manipulation events. — [arXiv 2612.09639](https://arxiv.org/abs/2612.09639)
- Event-WAM uses event-derived futures as auxiliary supervision for robot policy learning. Whether its action or proprio inputs condition the event branch is unverified. — [arXiv 2611.33917](https://arxiv.org/abs/2611.33917)
- In a blob tracker, the gyroscope predicts ego-motion of tracked blobs, not events. — [arXiv 2307.10593](https://arxiv.org/abs/2307.10593)
- UZH Motion-aware Event Suppression predicts future flow and masks from events only, with no body state. — [arXiv 2602.23204](https://arxiv.org/abs/2602.23204)
- E-TIDE flags ego-motion forecasting on moving platforms as open. — [arXiv 2603.27757](https://arxiv.org/abs/2603.27757)
- Action-conditioned RGB world models in robotics are abundant: KineWorld, DejaWorld (UMass), GRIPWorld, and "Motion Conditioned World Modeling for Embodied Visual Tracking", which models robot-induced viewpoint change. None operates on event streams. — [arXiv 2610.06349](https://arxiv.org/abs/2610.06349); [arXiv 2612.15199](https://arxiv.org/abs/2612.15199); [arXiv 2612.04926](https://arxiv.org/abs/2612.04926); [arXiv 2611.32900](https://arxiv.org/abs/2611.32900)

### Inferences
- Novelty assessment, as of 2026-12-11 and within the limits of this search: the following combination appears unpublished:
  - a body-mounted event camera on an agile legged robot;
  - dense multi-step future event-map prediction at 10 ms resolution;
  - explicit conditioning on proprioception (IMU, joint state, future joint commands);
  - ablations that isolate which body signals help, including the timing-shuffled control.
- The pieces each exist separately:
  - event forecasting (F3, E-Motion, E-TIDE);
  - ego-motion event suppression (UZH RSS 2026);
  - IMU-event fusion for estimation (VIO);
  - action-conditioned event world models (DEWM, simulated manipulation).
- Open directions the project could claim or discuss:
  - a forward model for subtracting reafference (residual events reveal IMOs or contacts), compared head-to-head with UZH suppression;
  - why future joint angles add nothing at 50 ms, possibly because IMU history already encodes the near-future body trajectory, or because of actuation latency;
  - exploiting footstrike timing;
  - comparing against an E-TIDE- or SimVP-style events-only forecaster as the "no-proprio" baseline, using the shared mIoU/aIoU metrics;
  - transfer to M-SEVIQ or other quadruped event datasets.
- Main risk to the novelty claim: very recent preprints (Nov–Dec 2026) are appearing quickly in event world models (DEWM, Event-WAM, EventWorld). A final check close to submission is advisable.

### Gaps
- Searches were limited to alphaXiv semantic search and web search, about 16 tool calls. I did not check Google Scholar, OpenAlex citation graphs of E-Motion, F3 or UZH suppression, or the uzh-rpg event_based_vision_resources list for every entry.
- REASSEMBLE (RSS 2025) was not opened. It has real robot control plus event data, but per DEWM it is a dataset, not a predictor.
- I could not verify whether any neuromorphic or SNN robotics work (for example, iCub or other neurorobotics groups) has used motor efference copies to predict or cancel event-camera input. This is a plausible older line of work that my searches did not surface.
