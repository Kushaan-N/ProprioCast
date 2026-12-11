# Action-, Ego-motion- and Proprioception-Conditioned Video Prediction and World Models (robots / legged locomotion)

Scope note: the project predicts the next 50 ms of event-camera output on an MIT Mini Cheetah (CEAR) with a SimVP backbone. Conditioning variants are B (past IMU), C (B + joint angles/velocities), D (C + future joint angles) and E (timing-shuffled control).

Verification legend:
- **[V]** means the abstract/arXiv page was fetched or returned by search this session (Dec 2026).
- **[K]** means it comes from prior knowledge of well-known papers. The ID and venue are believed correct but the page was not re-fetched this session.
- **[U]** means unverified or uncertain.

Dates are arXiv v1 dates unless noted.

---

## 1. Robot action-conditioned video prediction: what do the main models condition on, and do any use proprioception/IMU rather than commands?

### Takeaway
Almost every robot video-prediction model or world model conditions on **commanded actions**: end-effector deltas, gripper state, navigation velocity/pose deltas, keyboard or latent actions, or steering/speed. None of the canonical models (Finn 2016 through Cosmos, V-JEPA 2 and NWM) conditions on **measured high-rate IMU or joint encoder history**. They predict RGB or latent features at horizons of 0.5 s to many seconds, not sub-100 ms event streams.

The closest 2025-2026 analogues move in the project's direction but differ in key ways:
- **Aero-World** (May 2026) conditions a video diffusion model on IMU-like acceleration and angular-velocity *commands* for drones.
- **PEVA** (Jun 2025) conditions egocentric video on whole-body 3D pose.
- **Trajectory-conditioned egocentric prediction** (arXiv 2605.20388) conditions on a future head trajectory.

None of them predicts event-camera output, and none targets the tens-of-ms impact timescale.

### Cited Findings

**Classic action-conditioned prediction (2015-2021)**
- **Oh et al. 2015, "Action-Conditional Video Prediction using Deep Networks in Atari Games."** Conditions on discrete game actions and predicts RGB frames up to about 100 steps. Atari only, no physical robot. [K] — [arXiv 1507.08750](https://arxiv.org/abs/1507.08750) (NeurIPS 2015)
- **Finn, Goodfellow, Levine 2016, "Unsupervised Learning for Physical Interaction through Video Prediction" (CDNA/STP/DNA).** Conditions on robot actions *and* the robot's commanded end-effector pose/gripper state, appended as a state vector. Predicts 64x64 RGB about 1-2 s ahead (around 8 training steps, evaluated longer) on a 7-DoF arm pushing dataset of 59k sequences. This is the earliest work where a "robot state" vector enters the predictor, but it is a slow kinematic arm state, not IMU or legged dynamics. [K] — [arXiv 1605.07157](https://arxiv.org/abs/1605.07157) (NeurIPS 2016)
- **Visual Foresight / Deep Visual Foresight.** Uses action-conditioned video prediction with MPC (CEM) for manipulation, conditioning on commanded end-effector motion. Predicts RGB over seconds. [K] — [Finn & Levine, arXiv 1610.00696](https://arxiv.org/abs/1610.00696) (ICRA 2017); [Ebert et al., arXiv 1812.00568](https://arxiv.org/abs/1812.00568) (2018)
- **SV2P (Babaeizadeh et al.).** A stochastic variational video predictor, action-conditioned on robot pushing data. Predicts RGB. [K] — [arXiv 1710.11252](https://arxiv.org/abs/1710.11252) (ICLR 2018)
- **SAVP (Lee et al.).** Stochastic adversarial video prediction, action-conditioned on BAIR pushing. [K] — [arXiv 1804.01523](https://arxiv.org/abs/1804.01523) (2018)
- **RoboNet (Dasari et al.).** Multi-robot dataset of about 15M frames from 7 platforms, with action-conditioned video prediction across embodiments. Actions are end-effector deltas, which shows how hard it is to share an action space across robots. [K] — [arXiv 1910.11215](https://arxiv.org/abs/1910.11215) (CoRL 2019)
- **FitVid (Babaeizadeh et al.).** Large action-conditioned video predictor that overfits on robot data. Predicts RGB. [K] — [arXiv 2106.13195](https://arxiv.org/abs/2106.13195) (2021)
- **Sarkar & Ghose, "Action-conditioned video data improves predictability" (ACVG).** A generator-actor architecture that conditions video generation on robot actions from an indoor mobile-robot dataset. The abstract gives no quantitative effect size for action conditioning. [V] — [arXiv 2404.05439](https://arxiv.org/abs/2404.05439) (Apr 2024)

**Foundation and world-model era (2023-2026)**
- **UniSim (Yang et al.).** Learns an interactive real-world simulator that conditions RGB video generation on text actions and low-level robot controls, mixing many datasets. [K] — [arXiv 2310.06114](https://arxiv.org/abs/2310.06114) (ICLR 2024)
- **Genie (Bruce et al.).** Uses a latent action model learned unsupervised from internet video and predicts tokenized frames. Actions are discrete latents, not measured state. [K] — [arXiv 2402.15391](https://arxiv.org/abs/2402.15391) (ICML 2024). Genie 2 (Dec 2024) is a DeepMind blog/tech announcement with keyboard/mouse actions and no arXiv paper. [K/U]
- **iVideoGPT (Wu et al.).** Interactive autoregressive video transformer for action-conditioned prediction and model-based RL. Conditions on robot actions and predicts compressed visual tokens. [K] — [arXiv 2405.15223](https://arxiv.org/abs/2405.15223) (NeurIPS 2024)
- **NVIDIA Cosmos World Foundation Models.** Diffusion and autoregressive WFMs with post-training for camera control, robot actions and driving. Predicts RGB video over seconds. [K] — [arXiv 2501.03575](https://arxiv.org/abs/2501.03575) (Jan 2025)
- **DINO-WM (Zhou et al.).** Predicts frozen DINOv2 patch features conditioned on actions, used for planning. The target is latent features, not pixels. [K] — [arXiv 2411.04983](https://arxiv.org/abs/2411.04983) (Nov 2024)
- **V-JEPA 2 / V-JEPA 2-AC.** Self-supervised video latent predictor. The action-conditioned variant is post-trained on under 62 h of DROID data, conditions on end-effector action/state, and predicts latent embeddings for planning. [K] — [arXiv 2506.09985](https://arxiv.org/abs/2506.09985) (Jun 2025)
- **Navigation World Models (NWM, Bar et al.).** A conditional diffusion transformer conditioned on navigation actions (relative translation/yaw) plus a time-shift, predicting RGB frames seconds ahead (up to about 16 s rollouts). Training data includes robot navigation datasets (e.g., SCAND, which contains legged Spot data, plus RECON and TartanDrive). The action is *planned odometry*, not proprioception. [K] — [arXiv 2412.03572](https://arxiv.org/abs/2412.03572) (CVPR 2025)
- **Driving world models** condition on ego speed/steering/trajectory and predict RGB. GAIA-1 [K] — [arXiv 2309.17080](https://arxiv.org/abs/2309.17080); Vista [K] — [arXiv 2405.17398](https://arxiv.org/abs/2405.17398) (NeurIPS 2024).

**Ego-motion, body-pose and IMU conditioning (closest analogues)**
- **PEVA, "Whole-Body Conditioned Egocentric Video Prediction" (Bai, Tran, Bar, LeCun, Darrell, Malik).** An autoregressive conditional diffusion transformer conditioned on past video plus relative 3D body pose (kinematic joint-hierarchy trajectories), predicting egocentric RGB on Nymeria. This is the closest "proprioception-like" conditioning (joint kinematics), but it is human, RGB, and second-scale. [V] — [arXiv 2506.21552](https://arxiv.org/abs/2506.21552) (Jun 2025)
- **Trajectory-conditioned egocentric prediction (Jun, Nguyen-Truong, Seminara, Torresani), "How You Move Tells What You'll Do."** Conditions on egocentric context plus a *predicted future camera/head trajectory* and predicts future actions/procedural plans, not pixels. It reports that the trajectory's advantage "widen[s] with horizon." Evaluated on Ego-Exo4D, Ego4D GoalStep, EgoPER and EPIC-Kitchens-100. No robot platform. [V] — [arXiv 2605.20388](https://arxiv.org/abs/2605.20388) (May 2026, rev. Dec 2026)
- **Aero-World (Al Radi, Li, Shang, Shah, Tian).** An image-to-video latent diffusion transformer, LoRA-finetuned, conditioned on sequences of **translational acceleration and angular velocity** (IMU-like quantities) via an action-token stream. A frozen latent "Physics Probe" trained on real video–IMU pairs provides inertial-consistency supervision.
  - Compared with AirScape it reports FVD 596.5 vs 1058.6 and Flow-IMU correlation 0.44 vs 0.20.
  - It is the closest IMU-conditioned video generator found. However, the inertial signal is a *command*, the platform is drones, the output is RGB, and the horizon is unspecified (likely seconds).
  - [V] — [arXiv 2605.19728](https://arxiv.org/abs/2605.19728) (May 2026)
- **Generated Reality (Stanford).** Interactive video generation conditioned on tracked hand and head/camera motion for XR. [V, abstract snippet only] — [arXiv 2602.18422](https://arxiv.org/abs/2602.18422) (Feb 2026)
- **E³C (Meta Reality Labs).** Egocentric video generation with 3D environmental memory and ego-exo human pose control. [V, snippet] — [arXiv 2605.26316](https://arxiv.org/abs/2605.26316) (May 2026)
- **MultiControl.** Egocentric video world model with 3D full-body pose control, multi-agent. [V, snippet] — [arXiv 2611.38893](https://arxiv.org/abs/2611.38893) (Nov 2026)
- **DuoWM.** Action-conditioned drone world model that integrates dual 6-DoF visual flows to align camera commands with visual dynamics. [V, snippet] — [arXiv 2611.33779](https://arxiv.org/abs/2611.33779) (Nov 2026)
- **UniAction (Stanford).** Unifies heterogeneous action types for conditioning world models. [V, snippet] — [arXiv 2610.32977](https://arxiv.org/abs/2610.32977) (Oct 2026)
- **"Render the Robot, Generate the World" (JHU/CMU/TRI).** Argues numerical actions are poor conditioning and instead renders the robot body as the condition. [V, snippet] — [arXiv 2611.24925](https://arxiv.org/abs/2611.24925) (Nov 2026)
- **TrAct.** Uses visual tracks instead of raw actions because robot actions are "only weakly aligned with image-space visual changes." [V, snippet] — [arXiv 2608.24101](https://arxiv.org/abs/2608.24101) (Aug 2026)
- **Name collision to avoid.** "Inertial Video World Models" (InertialWorld) uses "inertia" *conceptually*: memory carriers that persist and get transported. It does **not** use IMU sensors, so do not cite it as IMU conditioning. [V] — [arXiv 2611.22314](https://arxiv.org/abs/2611.22314) (Nov 2026)

### Inferences
- Conditioning on **measured** proprioception (IMU and joint encoders) instead of **commanded** actions is rare in visual prediction. The project's B/C conditions look new for robots, especially legged ones. Aero-World is the nearest neighbor on the "inertial signal → video" axis, and PEVA on the "joint kinematics → egocentric video" axis.
- A 2026 trend (Render-the-Robot, TrAct, UniAction, ContactFlow) says raw actions align poorly with visual change. That supports the project's choice of signals closer to the camera's actual motion, i.e., the IMU.

### Gaps
- Exact horizons and frame rates for PEVA, Aero-World and DECOWAM were not given in their abstracts. The full papers were not read.
- No paper was found that conditions a pixel/event predictor on **IMU history for a legged robot**. This search was not exhaustive (alphaXiv plus one web search).

---

## 2. Legged-robot world models and vision+proprioception internal models

### Takeaway
Legged world models (DayDreamer, WMP and its 2026 descendants) use RSSM-style latents to serve a **policy**. They predict proprioception and sometimes depth/height maps at control rates (about 20-50 Hz) in simulation or for latent learning. None of them evaluates raw camera/event prediction quality at impact timescales.

2026 brought legged/off-road world models that jointly predict vision and future proprioception. Examples are Feel-WM, DECOWAM (base-velocity-conditioned video for a legged manipulator) and LynxScenes ("imagination" benchmark). These are the nearest platform-level neighbors.

### Cited Findings
- **DayDreamer (Wu, Escontrela, Hafner, Abbeel, Goldberg).** DreamerV2 trained online on real robots. An A1 quadruped learns to walk in about 1 h from proprioception alone, while arms and other robots use images. The world model reconstructs its inputs and is used for policy learning, not as a sensor predictor. [K] — [arXiv 2206.14176](https://arxiv.org/abs/2206.14176) (CoRL 2022)
- **WMP, World Model-based Perception for Visual Legged Locomotion (Lai et al., SJTU).** Builds a world model trained in simulation and learns the policy on its latent. It claims the model "makes accurate predictions of real-world trajectories." Per my prior knowledge [K], the model is RSSM-style, predicts depth images and proprioception, and runs on a Unitree A1. That detail was not verified from the abstract this session. [V abstract] — [arXiv 2409.16784](https://arxiv.org/abs/2409.16784) (Sep 2024; CoRL 2024 per [K])
- **UA-WMP.** Uncertainty-aware world models for perceptive legged locomotion. [V, snippet] — [arXiv 2612.04822](https://arxiv.org/abs/2612.04822) (Dec 2026)
- **VIP-Loco.** Visually guided infinite-horizon planning framework for legged locomotion that combines MPC and RL with vision. [V, snippet] — [arXiv 2603.14345](https://arxiv.org/abs/2603.14345) (Mar 2026)
- **Terrain-Grounded Imagination (ETH Zürich).** Trains perceptive locomotion through a learned world model in place of simulator queries. [V, snippet] — [arXiv 2611.41771](https://arxiv.org/abs/2611.41771) (Nov 2026)
- **SWAP.** Symmetric equivariant latent world model for quadruped parkour. [V, snippet] — [arXiv 2606.19928](https://arxiv.org/abs/2606.19928) (Jun 2026)
- **LocoWM.** World-model-guided residual adaptation for high-precision locomotion. [V, snippet] — [arXiv 2609.39179](https://arxiv.org/abs/2609.39179) (Sep 2026)
- **Humanoid visual world models.** World-Model-Augmented Visual Locomotion for Humanoids on Foothold-Constrained Terrain [V, snippet] — [arXiv 2609.02542](https://arxiv.org/abs/2609.02542). DWMP dual world models for humanoid obstacle traversal [V, snippet] — [arXiv 2609.12347](https://arxiv.org/abs/2609.12347). Both Sep 2026.
- **JEPLO.** JEPA-style predictive learning for LiDAR-based legged locomotion, predicting in latent space. [V, snippet] — [arXiv 2609.15770](https://arxiv.org/abs/2609.15770) (Sep 2026)
- **DECOWAM.** Decoupled whole-body world-action model for a legged mobile manipulator. It predicts future video and actions with **base-velocity conditioning** and separate base/arm latents, uses an action-equivalent future bottleneck distilled from privileged observations, and introduces the ARMDOG dataset (video, whole-body state, action, language). The abstract does not say whether joint/IMU state is an input to the video predictor. [V] — [arXiv 2608.20114](https://arxiv.org/abs/2608.20114) (Aug 2026)
- **Feel-WM, "Feeling Terrain Before Crossing."** An action-conditioned navigation world model that predicts "what the robot will feel alongside what the camera will see": future proprioceptive state plus failure risk, together with visual futures.
  - It beats visual-only navigation world models in open-loop planning and closed-loop rough-terrain navigation.
  - Runs on a Husky wheeled robot, with additional legged and simulation experiments.
  - It is the **reverse direction** from the project (action → future proprio + vision), not proprio → future vision.
  - [V] — [arXiv 2609.19863](https://arxiv.org/abs/2609.19863) (Sep 2026)
- **LynxScenes.** Large real-world outdoor wheel-legged benchmark that includes a "future-scene reasoning / imagination" track (Deep Robotics, UIUC, MIT, et al.). [V, snippet] — [arXiv 2610.18093](https://arxiv.org/abs/2610.18093) (Oct 2026)
- **Being-M0.7.** Latent world-action model for humanoid loco-manipulation. [V, snippet] — [arXiv 2610.11283](https://arxiv.org/abs/2610.11283) (Oct 2026)
- **Vision+proprio terrain models (earlier).** Each of these uses proprioception to supervise or fuse with vision for terrain, not to predict sensor frames:
  - Miki et al., belief encoder fusing proprioception and height maps. [K] — [arXiv 2201.08117](https://arxiv.org/abs/2201.08117) (Science Robotics 2022)
  - Loquercio et al., cross-modal supervision in which proprioception-derived terrain labels supervise a vision predictor. [K] — [arXiv 2211.03785](https://arxiv.org/abs/2211.03785) (ICRA 2023)
  - Agarwal et al., egocentric-vision locomotion. [K] — [arXiv 2211.07638](https://arxiv.org/abs/2211.07638) (CoRL 2022)
  - Neural Volumetric Memory (Yang et al.), which uses SE(3)-equivariant ego-motion aggregation of depth frames. [K] — [arXiv 2304.01201](https://arxiv.org/abs/2304.01201) (CVPR 2023)
- **Future-touchdown-guided depth retrieval.** FootQuery uses *future* touchdown locations to retrieve depth history for humanoid locomotion. [V, snippet] — [arXiv 2609.21447](https://arxiv.org/abs/2609.21447) (Sep 2026)
- **CEAR dataset.** Event camera, RGB-D, IMU, LiDAR and joint encoders on a Mini Cheetah, covering trotting, bounding, pronking and acrobatics such as backflips. It was first posted as "EAGLE." Search found no prior work that predicts CEAR event output or footstrike-related vision. [V] — [arXiv 2404.04698](https://arxiv.org/abs/2404.04698) (Apr 2024)
- **M-SEVIQ.** A related later dataset: Unitree Go2 with stereo event cameras, RGB-D, IMU, RTK and 12 joint-angle sensors. It is a natural second platform for replication. [V, search snippet] — [arXiv 2601.02777](https://arxiv.org/abs/2601.02777) (Jan 2026)

### Inferences
- In legged robotics, world models serve control and the visual target is usually depth, height maps or latents. Raw exteroceptive prediction quality, especially at footstrike/impact timescales, is not studied as an end in itself. The project's framing of "proprio → near-future raw event stream" sits in an empty niche between legged world models and event-based perception.
- Feel-WM and DECOWAM show that 2026 groups are now jointly modeling vision and body state on legged/off-road platforms. The niche is open but neighbors are close, so publication timing matters.

### Gaps
- The WMP depth-prediction details and DECOWAM's conditioning inputs and horizon are unverified from full text.
- No legged world model was found that reports image/event prediction error stratified by gait phase or footstrike.

---

## 3. Very short horizons (tens of ms), contact/impact events, and camera shake from body state

### Takeaway
No work was found that learns to predict **camera-frame or event content at tens-of-ms horizons conditioned on body state around footstrikes or impacts**. Short-horizon event work focuses on object/scene motion forecasting from events alone. Camera-shake work is about *stabilization* (using gyro to undo shake), not prediction. Treat this as a likely gap, but the search was limited.

### Cited Findings
- **E-Motion.** Event-sequence video diffusion for forecasting future object motion, using events only with no ego-motion/IMU conditioning. [V, snippet] — [arXiv 2410.08649](https://arxiv.org/abs/2410.08649) (Oct 2024; NeurIPS 2024 per [K])
- **EventWorld (Yan, Kai, Sun).** Forecasts future *depth/geometry* from events alone at a queried horizon in a single pass. It reports 19.1% lower depth error than the best RGB method and a 50.4% reduction on real low-light scenes. There is no ego-motion or IMU conditioning. [V] — [arXiv 2612.03691](https://arxiv.org/abs/2612.03691) (Dec 2026)
- **E-TIDE.** Fast, structure-preserving motion forecasting from event sequences. [V, snippet] — [arXiv 2603.27757](https://arxiv.org/abs/2603.27757) (Mar 2026)
- **UniDynamics.** Diffusion framework generating future RGB, depth and optical flow from a single event-RGB pair, "without requiring ... control priors." [V, snippet] — [arXiv 2610.03473](https://arxiv.org/abs/2610.03473) (Oct 2026)
- **Event-WAM.** A world-action model that uses event-derived futures as the prediction objective for robot action learning. This is a recent neighbor on "event futures for robots." [V, snippet] — [arXiv 2611.33917](https://arxiv.org/abs/2611.33917) (Nov 2026)
- **F³ (Fast Feature Field).** Learns a predictive representation of events by predicting future events from past events, which is self-supervised event prediction without proprio. [V, snippet] — [arXiv 2509.25146](https://arxiv.org/abs/2509.25146) (Sep 2025)
- **Event + inertial fusion is about estimation, not generation.** Examples are TLEIO, learned event-inertial odometry [V, snippet] — [arXiv 2610.33356](https://arxiv.org/abs/2610.33356), and EIPNet, IMU-aided event relocalization [V, snippet] — [arXiv 2611.38076](https://arxiv.org/abs/2611.38076).
- **Gyro-based video stabilization.** Uses measured angular velocity to *undo* shake rather than predict future frames. [U] Example: Shi et al., "Deep Online Fused Video Stabilization" — [arXiv 2102.01279](https://arxiv.org/abs/2102.01279) (WACV 2022; ID unverified).
- **Predicting future sensor observations conditioned on geometry and time.** Uses a CMU predictive-coding framing for robotics. [V, snippet] — [arXiv 2404.11554](https://arxiv.org/abs/2404.11554) (Apr 2024)
- **Neuroscience framing.** Stimulus-motion studies on human visual stabilization under 100 Hz fixational jitter are a possible motivation for efference-copy-style prediction. [V, snippet] — [arXiv 2506.13506](https://arxiv.org/abs/2506.13506) (Jun 2025)

### Inferences
- The project's 50 ms horizon combined with impact-phase analysis (proprio helps more just after footstrike) looks novel. The open direction is to frame it as **learned efference-copy / sensory cancellation for event cameras**: predict ego-motion-induced events so residuals isolate independently moving objects or terrain surprises.
- Event-only forecasters (E-Motion, EventWorld, F³) are natural "no-proprio" baselines. The B/C/D conditioning would be the delta over them.

### Gaps
- Robotics-specific "camera vibration/shake prediction from body state" literature was not found. It may exist under terms such as "image jitter compensation," "visual-inertial feedforward stabilization," or "gimbal feedforward." Not searched exhaustively.
- Event simulators driven by IMU-integrated poses (e.g., ESIM/v2e) were not covered here. They are an analytic baseline: warp the past event surface by IMU-integrated rotation.

---

## 4. Does future/planned motion beat measured past state for short-horizon visual prediction, and when?

### Takeaway
Direct head-to-head evidence of "planned future action vs measured past state" for short-horizon visual prediction is scarce. The closest evidence agrees with the project's finding: **action/future-motion conditioning adds little when the future is predictable from history, and matters mainly when history does not determine the action or the horizon is long.**

### Cited Findings
- **"Does the Action Matter?" (Singh & Da Vitoria Lobo, WACV 2027 workshop), on action-conditioned semantic forecasting for driving.**
  - The executed ego action improves mid-term mIoU by at most **2.5 points (Cityscapes)** and **0.6 points (BDD100K)**.
  - A *wrong* action reduces mIoU by up to 23.2 and 7.0 points, falling below the no-action model.
  - In a synthetic setting **where history does not determine the action**, both conditioning styles depend on the action strongly.
  - The authors conclude that accuracy gains do not reveal action dependence, and propose test-time action interventions to measure it.
  - This is the closest published analogue to the project's D vs C result and E (shuffle) control.
  - [V] — [arXiv 2611.24840](https://arxiv.org/abs/2611.24840) (Nov 2026)
- **EgoHandWAM.** With recorded hand history, a visual-feature head reduces error by only 1.32% vs copying the current feature, and shuffling histories across sessions removes the gain. Adding *recorded future* hand displacements reduces visual-feature error by 3.93%, but "a trajectory predicted from the same observations adds little." In other words, true future motion helps modestly, while a predicted future adds nothing beyond the past. This mirrors the project's D result. [V] — [arXiv 2611.22151](https://arxiv.org/abs/2611.22151) (Nov 2026)
- **Trajectory-conditioned egocentric prediction.** Conditioning on the future head trajectory helps more as the horizon grows, which implies a small benefit at short horizons. [V] — [arXiv 2605.20388](https://arxiv.org/abs/2605.20388)
- **"Prediction or Persistence?"** Warns that future-prediction scores can be dominated by persistence (copy-last-frame) baselines. This is relevant for reporting 50 ms gains against copy-last-frame. [V, snippet] — [arXiv 2611.15082](https://arxiv.org/abs/2611.15082) (Nov 2026)
- **Action faithfulness is a known failure mode.** Several works add counterfactual or post-training to force models to use actions, implying models often ignore them:
  - DreamTrue, counterfactual post-training [V, snippet] — [arXiv 2610.12468](https://arxiv.org/abs/2610.12468)
  - ActRefiner [V, snippet] — [arXiv 2612.13170](https://arxiv.org/abs/2612.13170)
  - "Most of the Way There" [V, snippet] — [arXiv 2611.34435](https://arxiv.org/abs/2611.34435)
- **Aero-World.** Adding inertial-consistency supervision raises mean Action Alignment Score from 57.7 to 63.6 over action-only finetuning. This is evidence that, without explicit pressure, generators under-use IMU-like conditioning. [V] — [arXiv 2605.19728](https://arxiv.org/abs/2605.19728)

### Inferences
- The project's D ≈ C result (future joints are 95-99% predictable from the past) fits a recurring pattern: a conditioning signal can only add what history does not already determine. To show when planned motion *should* help, the project could:
  - evaluate on segments with low predictability of future joints from the past (gait transitions, backflip take-off, commanded changes), or
  - use longer horizons (100-500 ms).
- Adopting the intervention protocol of 2611.24840 (swap in wrong or shuffled conditioning at test time) would strengthen claims. The project's E condition already approximates this.

### Gaps
- No legged-robot or event-camera study comparing planned vs measured motion conditioning was found.
- No source quantified the predictability of future actions from past state in other robot video datasets.

---

## 5. Generative (diffusion / autoregressive) models conditioned on motion for event or low-level sensor streams

### Takeaway
Diffusion and autoregressive generators for event data exist: E-Motion, UniDynamics, and event-to-video reconstruction models such as E2VIDiff and EvDiff. They are conditioned on past events/RGB, not on ego-motion or proprioception. Motion-conditioned generators exist for RGB (Aero-World, PEVA, NWM, camera-control models). Combining the two, an event generator conditioned on IMU/joint state, appears unexplored.

### Cited Findings
- **E-Motion.** Event-sequence diffusion for future motion forecasting. [V, snippet] — [arXiv 2410.08649](https://arxiv.org/abs/2410.08649)
- **UniDynamics.** Diffusion from an event-RGB pair to future RGB, depth and flow. [V, snippet] — [arXiv 2610.03473](https://arxiv.org/abs/2610.03473)
- **Event-to-video reconstruction with diffusion priors (not forecasting).** E2VIDiff [V, snippet] — [arXiv 2407.08231](https://arxiv.org/abs/2407.08231) (Jul 2024); EvDiff [V, snippet] — [arXiv 2511.17492](https://arxiv.org/abs/2511.17492) (Nov 2025)
- **Camera-trajectory-conditioned video generators** (CamViG and many 2026 camera-control works) condition on 6-DoF camera pose, the integrated analogue of the IMU. They target RGB and cinematic control. [V, snippet] — [arXiv 2405.13195](https://arxiv.org/abs/2405.13195) (May 2024); TriMotion modality-agnostic camera control [V, snippet] — [arXiv 2606.20774](https://arxiv.org/abs/2606.20774)
- **Representation surveys.** Event camera representation learning survey [V, snippet] — [arXiv 2606.23078](https://arxiv.org/abs/2606.23078) (Jun 2026)
- **Measurement-prediction precedent.** Dosovitskiy & Koltun, "Learning to Act by Predicting the Future," predicts low-dimensional sensor measurements conditioned on actions. [K] — [arXiv 1611.01779](https://arxiv.org/abs/1611.01779) (ICLR 2017)

### Inferences
Open adjacent directions:
1. A stochastic (diffusion/flow) event generator conditioned on IMU/joints, to capture multimodal impact responses that a deterministic SimVP averages out.
2. Predicting future proprioception from events, the inverse of Feel-WM, using events for terrain anticipation.
3. Ego-motion cancellation for independent-motion detection on legged robots.
4. Cross-dataset replication on M-SEVIQ (Go2).
5. Joint-state "render the robot" style conditioning.

### Gaps
- No paper on IMU-conditioned event generation was found. Absence from a roughly 15-query search is suggestive, not conclusive.
- Full texts of the 2026 event-forecasting papers were not read, so conditioning details beyond the abstracts are unverified.
