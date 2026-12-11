# Event Cameras and Vision Under Locomotion-Induced Motion on Legged Robots

Scope: (1) event-camera datasets and methods on legged robots, (2) how legged-robot vision handles footstep-induced shake, vibration, and blur, (3) contact, terrain, or gait inference from vision, events, or acoustics, and (4) high-speed event-based tasks on legged robots. Research date: 2026-12-11.

Verification levels used below:
- **[V]**: I read the arXiv abstract or full HTML page myself.
- **[S]**: I saw it only in a search-result snippet or summary. The title, ID, and claims are plausible but not checked against the paper.
- **[UNVERIFIED]**: needs checking before anyone cites it.

---

## Q1. Legged-robot event datasets: CEAR/EAGLE, M-SEVIQ, others (sensors, sync, ground truth, tasks benchmarked)

### Takeaway
Only three public datasets have event cameras on legged robots and a meaningful amount of legged data: CEAR (formerly EAGLE; Mini Cheetah), M3ED (Spot, trotting only) and M-SEVIQ (Unitree Go2, Jan 2026). FusionPortable v2 (Go1) and a student DAVIS346-on-Go1 report may also count, but I have not verified either. None of these datasets has hardware sync. None logs foot contact or force, and none benchmarks anything except odometry/SLAM (CEAR) or qualitative segmentation (M-SEVIQ). None studies the event stream around footstrikes, and none sets a prediction or forecasting task.

### Cited Findings

**CEAR / EAGLE (UMass Amherst, DAROS Lab)** [V]
- The dataset first appeared on arXiv in April 2024 as "EAGLE: The First Event Camera Dataset Gathered by an Agile Quadruped Robot" (Event dataset of an AGile LEgged robot). The v3 revision renamed it "CEAR: Comprehensive Event Camera Dataset for Rapid Perception of Agile Quadruped Robots." The authors are Shifan Zhu, Zixun Xiong, and Donghyun Kim. — [arXiv 2404.04698v1](https://arxiv.org/abs/2404.04698v1); [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)
- Venue: IEEE RA-L, vol. 9, no. 10, Oct 2024, pp. 8999 onward; accepted June 21, 2024. — [Project page](https://daroslab.github.io/cear/); [RA-L PDF (UMass)](https://www.umass.edu/robotics/sites/default/files/2024-11/CEAR_Comprehensive_Event_Camera_Dataset_for_Rapid_Perception_of_Agile_Quadruped_Robots.pdf)
- Sensors [V]:
  - Event cameras: DAVIS346 (346x260, about 12 MEPS, built-in IMU, with RGB) for outdoor sequences; DVXplorer Lite (320x240, about 100 MEPS, built-in IMU, no RGB) for indoor and backflip sequences.
  - RealSense D455 RGB-D at 640x480, 60 Hz.
  - VectorNav VN-100 at 400 Hz, including orientation quaternions.
  - Velodyne VLP-16 at 10 Hz.
  - 12 Mini Cheetah joint encoders, sampled at 1 kHz and recorded at 100 Hz.
  - OptiTrack mocap: 8 PrimeX-22 cameras at 120 Hz.
  - Source: [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)
- Synchronization [V]:
  - There is no hardware sync. The authors call it impractical for outdoor, backflip, and mocap setups.
  - Each recording starts with a body-pitch swing. Streams are aligned by maximizing cross-correlation against the event camera's clock.
  - LiDAR is aligned using distance to the ground in front of the robot. Joint encoders are aligned to the event camera's IMU through knee angular velocity.
  - A thrown ball checks alignment across cameras.
  - Hardware sync is listed as future work.
  - Source: [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)
- Ground truth: OptiTrack for the mocap sequences; Faster-LIO estimates everywhere else. — [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)
- Contents: 106 sequences (50 indoor, 40 outdoor, 16 backflip) across 31 environments.
  - Gaits: trot, bound, pronk, combined gaits, and backflips (three consecutive flips per sequence).
  - Lighting: outdoor day and night (about 0.5 to 80,000 lux); indoor well-lit, dark, blinking, and HDR.
  - Source: [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3); [project page](https://daroslab.github.io/cear/)
- Benchmarks: only pose estimation. Methods tested: Faster-LIO, E-ATS (event + RGB-D), UltimateSLAM (event + frame + IMU), VINS-Fusion, and ORB-SLAM3.
  - Most methods are accurate on well-lit trotting.
  - Non-event methods degrade on bounding and pronking.
  - E-ATS fails in dark and blinking-light sequences.
  - No method survives more than one backflip.
  - Source: [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)
- The paper never discusses vibration. It notes only that backflip landings cause abrupt jumps in acceleration and angular velocity that challenge VIO, and that RGB blurs badly during backflips. LiDAR was left off backflip runs because of its weight and motion distortion. No foot contact or force signal is logged. — [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)
- The authors say no event dataset had been built for dynamic legged robots before. They call M3ED's Spot data limited: no dynamic gaits and few environments. — [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)

**M-SEVIQ (arXiv 2601.02777, Jan 6 2026)** [V]
- Full title: "M-SEVIQ: A Multi-band Stereo Event Visual-Inertial Quadruped-based Dataset for Perception under Rapid Motion and Challenging Illumination." Authors: Jingcheng Cao, Chaoran Xiong, Jianmin Song, Shang Yan, Jiachen Liu, Ling Pei. Platform: Unitree Go2. — [arXiv 2601.02777](https://arxiv.org/abs/2601.02777)
- Sensors: stereo Prophesee EVK4 (1280x720, 41.4°x23.6° FoV, NIR-sensitive); RealSense D435i (RGB, depth, 6-axis IMU); 12 joint encoders. Some sequences add active NIR illumination. The paper does not give IMU or encoder rates. — [arXiv 2601.02777 HTML](https://arxiv.org/html/2601.02777)
- Sync: no hardware sync. The robot is shaken to excite the IMUs. Encoders are aligned to the D435i IMU through knee angular velocity (the same recipe as CEAR). ROS links the cameras, with the event camera as the time reference. — [arXiv 2601.02777 HTML](https://arxiv.org/html/2601.02777)
- Ground truth: RTK-GPS according to the comparison table; the setup is not described. — [arXiv 2601.02777 HTML](https://arxiv.org/html/2601.02777)
- Size: 30+ sequences.
  - The internal counts are inconsistent: "10 indoor, 20 outdoor" in one place, but "10 outdoor environments x 4" elsewhere.
  - The claim of indoor speeds "reaching 10 m/s" looks implausible for a Go2.
  - The paper names velocity levels but not gaits.
  - Source: [arXiv 2601.02777 HTML](https://arxiv.org/html/2601.02777)
- Benchmarks: only qualitative semantic segmentation (SAM and LISA on event images). There are no quantitative results, and fine-tuning is deferred to future work. Vibration, footstep impact, and contact are not analyzed. — [arXiv 2601.02777 HTML](https://arxiv.org/html/2601.02777)
- Its related-work table lists only CEAR and M3ED as legged event datasets. — [arXiv 2601.02777 HTML](https://arxiv.org/html/2601.02777)

**M3ED (CVPRW 2023)** [S]
- Multi-robot event dataset (car, UAV, and Boston Dynamics Spot) using Prophesee EVK4 HD cameras with LiDAR-based ground truth. — [M3ED, CVPR 2023 Event Vision Workshop](https://openaccess.thecvf.com/content/CVPR2023W/EventVision/papers/Chaney_M3ED_Multi-Robot_Multi-Sensor_Multi-Environment_Event_Dataset_CVPRW_2023_paper.pdf)
- CEAR describes Spot's data as conservative trotting only, with no bounding or pronking. — [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3)

**Other candidates [UNVERIFIED]**
- FusionPortable v2 (multi-platform SLAM dataset) reportedly includes a Unitree Go1. I have not verified whether its legged sequences carry an event camera. — search snippet only; no primary link checked
- A Bachelor's report, "Collecting an event-based dataset for a quadrupedal robot," describes a DAVIS346 on a Go1 across ten scenes. The Go1 needed an external computer to read the event stream. This is not peer reviewed. — [dielof.nl BEP report](https://dielof.nl/assets/pdf/BEP_Report.pdf) [S]
- arXiv 2604.24033, "Event-based SLAM Benchmark for High-Speed Maneuvers," and arXiv 2610.07117, "R2RI: A Multi-View Event and RGB Dataset for Robot-to-Robot Interaction," appeared in searches. I did not open either, so I don't know whether they include legged platforms. — [arXiv 2604.24033](https://arxiv.org/abs/2604.24033); [arXiv 2610.07117](https://arxiv.org/abs/2610.07117) [S]
- I found no humanoid event-camera dataset. — searches returned none

### Inferences
- CEAR is the only legged event dataset that has dynamic gaits, high-rate IMU, and joint encoders together. M-SEVIQ has encoders and stereo events but no reported gait labels and no quantitative benchmarks. M3ED's Spot data lacks dynamic gaits and (as far as I can tell) proprioception.
- Both CEAR and M-SEVIQ use post-hoc cross-correlation sync. Sync accuracy is not reported in the snippets I read. A project that claims event-rate responses within about 3 ms of IMU impacts should quantify the residual sync error, because that is a likely reviewer question. Ways to do it: residual from the cross-correlation peak width, or a comparison between the DVXplorer's built-in IMU and the VN-100.
- No legged event dataset defines a predictive or forecasting task, and none provides event-level analysis tied to contact or gait phase. That is the open slot.

### Gaps
- I could not confirm CEAR's per-sensor sync residuals or whether the DVXplorer's built-in IMU stream is released.
- FusionPortable v2's event-camera coverage on the Go1 is unverified.
- I did not open arXiv 2604.24033 or 2610.07117.

---

## Q2. Event-based VO/SLAM/state estimation on legged robots; leg kinematics fused with events?

### Takeaway
Event-based state estimation on legged robots mostly comes from one group (Zhu & Kim, UMass): E-ATS VO (2023) and the CEAR benchmark. These methods fuse events with RGB-D, not with leg kinematics. Leg-kinematics fusion is mature for frame-camera VIO (VILENS, VILO, and others), but I found no paper that fuses events with leg kinematics or joint encoders.

### Cited Findings
- **E-ATS** [V]: "Event Camera-based Visual Odometry for Dynamic Motion Tracking of a Legged Robot Using Adaptive Time Surface." Authors: Shifan Zhu, Zhipeng Tang, Michael Yang, Erik Learned-Miller, Donghyun Kim. arXiv 2305.08962, May 2023, published at IROS 2023 (going by the UMass-hosted PDF name). — [arXiv 2305.08962](https://arxiv.org/abs/2305.08962); [UMass PDF](https://www.umass.edu/robotics/sites/default/files/2023-10/shifanIROS.pdf)
  - Method: direct sparse VO. A pixel-wise adaptive time surface sets decay rates from scene complexity and motion speed. Pixel sampling comes from the event data. 3D-2D alignment runs on both the RGB and event maps.
  - It fuses events with RGB-D only: no leg kinematics and no IMU in the core method. — [arXiv 2305.08962](https://arxiv.org/abs/2305.08962)
  - Prior event methods diverged in the aerial phase, and VINS-Fusion failed on bounding. Search summaries attribute this to touchdown impacts and jerky motion. — [arXiv 2305.08962 PDF](https://arxiv.org/pdf/2305.08962) [S for the exact wording]
- CEAR itself says joint-angle data can provide odometry through forward kinematics, but it does not benchmark an event + leg-kinematics method. — [arXiv 2404.04698](https://arxiv.org/abs/2404.04698)
- Frame-based visual + leg-odometry fusion, for context (none uses events):
  - **VILENS** (Wisth, Camurri, Fallon; IEEE T-RO): tightly couples visual, inertial, and leg odometry. It models leg-odometry drift, which comes partly from leg compression at impact, as a velocity bias estimated in a factor graph. — [arXiv 2107.07243](https://arxiv.org/abs/2107.07243) [S]
  - "Visual-Inertial and Leg Odometry Fusion for Dynamic Locomotion" (arXiv 2210.02127): notes that leg + IMU odometry cannot observe yaw or absolute position, which is why vision is added. — [arXiv 2210.02127](https://arxiv.org/abs/2210.02127) [S]
  - Nobili et al., RSS 2017, "Heterogeneous Sensor Fusion for Accurate State Estimation of Dynamic Legged Robots" (HyQ). — [RSS 2017 p07](https://www.roboticsproceedings.org/rss13/p07.pdf) [S]
  - Multi-IMU leg odometry (arXiv 2507.11447): the flying trot drifts the most because of large touchdown impacts. — [arXiv 2507.11447](https://arxiv.org/abs/2507.11447) [S]
  - LVI-Q (arXiv 2510.15220): fuses camera, LiDAR, IMU, and joint encoders for quadrupeds. — [arXiv 2510.15220](https://arxiv.org/abs/2510.15220) [S]
  - "Learning Contact Representation for Leg Odometry" (arXiv 2606.05501): replaces a binary contact switch with continuous contact confidence. — [arXiv 2606.05501](https://arxiv.org/abs/2606.05501) [S, UNVERIFIED details]
- Generic event-inertial odometry that is not legged-specific (ESVO2, T-RO 2025; Deep Event VO, arXiv 2312.09800; Gaussian-process event-inertial odometry, arXiv 2412.08909) is not evaluated on dynamic quadruped gaits as far as the snippets show. — [uzh-rpg event-based vision resources](https://github.com/uzh-rpg/event-based_vision_resources); [arXiv 2312.09800](https://arxiv.org/abs/2312.09800); [arXiv 2412.08909](https://arxiv.org/abs/2412.08909) [S]
- Closest neuromorphic analogue to proprioception-conditioned event modelling: on the iCub humanoid (stereo ATIS), Vasco et al. (ICAR 2017) learn how event-corner motion depends on the robot's joint velocities. Events that break this learned ego-motion model are flagged as independently moving objects. — [arXiv 1706.08713](https://arxiv.org/abs/1706.08713); [ICAR17 PDF](https://rpg.ifi.uzh.ch/docs/ICAR17_Vasco.pdf) [S]

### Inferences
- "Event + leg kinematics" fusion is an open gap; my searches turned up no paper that does it.
- The iCub work (2017, head and arm joints, not locomotion) is the nearest precedent for "predict event statistics from proprioception." It predicts corner-velocity statistics, not future event frames, and it handles no impacts. That makes it the right prior work to cite and contrast with a project that forecasts 50 ms of event output conditioned on IMU and joints during locomotion.

### Gaps
- I did not find a legged event-inertial method that uses the IMU-impact signature or gait phase inside the estimator.
- I could not verify the authors or venues of 2210.02127, 2507.11447, 2510.15220, or 2606.05501 beyond the snippets.

---

## Q3. How legged-robot vision handles impact-induced shake; is degradation at footstrikes quantified?

### Takeaway
Known mitigations fall into four groups:
- Mechanical/active stabilization: pan-tilt heads, gimbals, springs, soft necks.
- Gait-periodicity priors in SLAM.
- Impact-aware bias terms in leg odometry.
- Simply switching to event cameras.

Footstrike-induced degradation is reported qualitatively (blur, VO failures on mis-timed steps, divergence on bound, pronk, and backflip). I found no study that measures perception degradation, or the event-stream response, as a function of time since touchdown. Nor did I find frame dropping keyed to touchdown or a learned, proprioception-driven compensation for events.

### Cited Findings
- **Active camera stabilization on HyQ** (Bazeille et al., ~2015, Robotica): a fast pan-tilt head with a wide-angle stereo camera. Camera motion was measured with and without stabilization during trotting and walking. The paper states that legged locomotion produces vibrations and impacts that cause large changes between consecutive frames. — [IIT DLS PDF](https://iit-dlslab.github.io/papers/bazeille15robo.pdf); [ResearchGate](https://www.researchgate.net/publication/284227334_Active_camera_stabilization_to_enhance_the_vision_of_agile_legged_robots) [S; pre-2018 background]
- **MIT Cheetah head camera with a 3-axis gimbal plus spring suspension** (JSME ROBOMECH 2016, Japanese): the passive suspension reportedly cuts vibration amplitude to about 1/3. — [J-STAGE PDF](https://www.jstage.jst.go.jp/article/jsmermd/2016/0/2016_2P2-14a1/_pdf) [S]
- **Patent: legged-robot neck** with a shock absorber, a camera + IMU platform, and a dynamic vibration absorber tuned to gait frequency. — [USPTO 12583134](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12583134) [S; assignee not verified]
- **Humanoid gaze and head stabilization**:
  - Roncone et al.'s framework (arXiv 1411.3525) uses a head IMU as feedback plus a feedforward term derived from torso motor commands. This is a proprioceptive-feedforward precedent, but for gaze control rather than for perception models. — [arXiv 1411.3525](https://arxiv.org/abs/1411.3525) [S]
  - Soft robotic neck on the TEO humanoid (2024). — [PMC11048281](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11048281/) [S]
  - Falotico et al. review of humanoid head stabilization (2016). — [Falotico 2016 PDF](https://vislab.isr.tecnico.ulisboa.pt/wp-content/uploads/2016/09/falotico2016ar.pdf) [S]
  - AIBO gaze stabilization (RoboCup 2006). — [Marcinkiewicz et al.](https://www.sci.brooklyn.cuny.edu/~sklar/papers/marcinkiewicz-et-al-rc06.pdf) [S]
- **Periodic SLAM** (Kumar et al., ICRA 2021 VINS workshop): uses the gait's cyclic structure as a SLAM constraint and treats features differently across gait phases. Tested in simulation with a hopping, pitching camera. — [Periodic SLAM PDF](https://udel.edu/~ghuang/icra21-vins-workshop/papers/04-Kumar_PeriodicSLAM.pdf) [S]
- **Nobili et al., RSS 2017 (HyQ)**: ground impacts and aggressive turns cause motion blur, especially in low light, and a mis-timed footstep degraded VO. This is an anecdotal report, not a curve of degradation versus time since touchdown. — [RSS 2017 p07](https://www.roboticsproceedings.org/rss13/p07.pdf) [S]
- **CEAR and E-ATS**: event methods stay stable on bound and pronk while frame methods degrade. Backflip landings (abrupt acceleration and angular velocity) break every tested estimator after one flip. — [arXiv 2404.04698v3](https://arxiv.org/html/2404.04698v3); [arXiv 2305.08962](https://arxiv.org/abs/2305.08962) [V]
- **VILENS**: compensates leg-odometry drift from impact compression with a bias term. This mitigates the proprioceptive side, not the visual side. — [arXiv 2107.07243](https://arxiv.org/abs/2107.07243) [S]
- A vendor blog describes torso camera shake from walking, IMU corruption from foot impacts, and timestamp misalignment amplifying attitude error. It is non-academic, so treat it as anecdotal. — [daischsensor.com](https://daischsensor.com/biped-robot-imu-odometry-vision-fusion/) [S, low reliability]

### Inferences
- Event cameras are usually pitched as the fix for blur from footstrikes. Nobody appears to have characterized the event stream itself at footstrikes: rate spikes, polarity bursts, latency relative to the IMU impact, or dependence on illumination. The project's finding of a sharp event-rate response within about 3 ms of the IMU impact in well-lit scenes looks like a new empirical characterization.
- Gait-phase awareness exists in frame SLAM (Periodic SLAM) and in leg odometry (impact bias), but not in event processing. Possible new framings:
  - gating or reweighting events by time since touchdown;
  - predicting the impact-induced event burst from proprioception, then subtracting it or using it as a prior.
- Gimbals and mechanical isolation reduce shake but add mass. CEAR excluded LiDAR from backflips for exactly that reason. That gives a concrete argument for software compensation driven by proprioception on agile platforms.

### Gaps
- I found no quantitative "perception error vs. time-since-touchdown" curve for any legged robot, frame-based or event-based. Absence from a 15-call search is weak evidence; a targeted RA-L/ICRA search is recommended.
- I found no paper on discarding or down-weighting frames at touchdown, and none on learned, IMU-conditioned event compensation on legged robots.

---

## Q4. Contact / slip / terrain / gait inference from vision, events, or acoustics; event-based foot-contact detection

### Takeaway
Contact and terrain sensing on legged robots uses proprioception (GRF thresholds, learned contact probability), tactile or in-foot cameras, or acoustic paws. External cameras appear only in recent foothold-instability prediction. I found no work that detects foot contact, slip, or gait phase from a body-mounted event camera. Nor did I find any that uses events as an exteroceptive contact sensor.

### Cited Findings
- **TRACEPaw** (arXiv 2311.03855): a sensorized paw that recognizes terrain and estimates contact force. Its network uses the acoustic signatures of paw-terrain interaction, and the paw includes a camera. — [arXiv 2311.03855](https://arxiv.org/abs/2311.03855) [S]
- A vision-based sensorized foot (transparent sole with markers and an internal camera) estimates foot pose and contact force and identifies terrain type. Mentioned in search snippets; I did not get the specific paper link. — [UNVERIFIED]
- Soft-surfaced vision-based tactile sensing in each foot of a biped classifies terrain from tactile images (arXiv 2602.18638, 2026). — [arXiv 2602.18638](https://arxiv.org/abs/2602.18638) [S]
- **TACOS** (arXiv 2610.37806, 2026): predicts foothold instability from cameras pointed at the feet, with self-supervision from state-estimation residuals. — [arXiv 2610.37806](https://arxiv.org/abs/2610.37806) [S, UNVERIFIED details]
- Proprioceptive terrain and contact estimation:
  - "Learning Contact Representation for Leg Odometry" (arXiv 2606.05501): continuous contact confidence. — [arXiv 2606.05501](https://arxiv.org/abs/2606.05501) [S]
  - Proprioceptive base and terrain-elevation estimation (arXiv 2611.24310). — [arXiv 2611.24310](https://arxiv.org/abs/2611.24310) [S]
  - Haptic terrain classification; haptic Monte Carlo localization (arXiv 2108.08015). — [Haptic Terrain Classification](https://www.researchgate.net/publication/221076517_Haptic_Terrain_Classification_for_Legged_Robots); [arXiv 2108.08015](https://arxiv.org/abs/2108.08015) [S]
- **SandWorm** (arXiv 2601.14128, 2026): event-based visuotactile perception with active vibration on a screw-actuated (not legged) robot in granular media. The event camera stays sharp under high-frequency vibration, even when reconstructed at 1000 Hz. — [arXiv 2601.14128](https://arxiv.org/abs/2601.14128) [S]
- Vibration as a source of events: rigidly mounted event cameras produce no events in static scenes, and deliberate vibration or microsaccade mechanisms keep events flowing. This is the reverse view, in which locomotion shake is a feature. — [Microsaccade-inspired event camera (ResearchGate)](https://www.researchgate.net/publication/380976193_Microsaccade-inspired_event_camera_for_robotics) [S]
- Review: "Neuromorphic Perception and Navigation for Mobile Robots" (ACM CSUR) frames event changes as ego-motion versus independently moving objects. — [ACM 10.1145/3656469](https://dl.acm.org/doi/10.1145/3656469) [S]

### Inferences
- Using the body-mounted event stream to detect footstrikes is apparently unexplored. Given the reported 3 ms event-rate response, it could serve as an exteroceptive contact or impact detector. This matters for platforms like CEAR's, which has no contact or force logs.
- "Locomotion shake as a free microsaccade" is an intriguing framing: footstrikes regenerate events in otherwise static scenes. It ties the project's footstrike-event finding to the microsaccade literature.

### Gaps
- I found no event-based gait recognition of the robot's own gait, and no event-based slip detection. These searches were bounded, so this is not exhaustive.
- I did not find the original vision-based sensorized-foot paper.

---

## Q5. Event cameras on legged robots for high-speed tasks (catching, avoidance, agile/perceptive locomotion)

### Takeaway
The flagship result is event-based catching on ANYmal (ICRA 2023). The only event-based perceptive-locomotion policy I found is ES-Parkour (arXiv, Mar 2025; event camera + SNN). I found no event-based dodging on legged robots: quadruped and humanoid evasion work uses LiDAR or RGB-D, and event-based dodging so far is on drones. None of these works models how the robot's own impacts contaminate the event stream.

### Cited Findings
- **Event-based Agile Object Catching with a Quadrupedal Robot** (Forrai, Miki, Gehrig, Hutter, Scaramuzza; ICRA 2023; arXiv 2303.17479):
  - Setup: ANYmal C carrying a net and a VGA DVXplorer with a 90° FoV.
  - Speed: the pipeline runs at 100 Hz on a Jetson Orin.
  - Results: catches objects at up to 15 m/s from 4 m with an 83% success rate; reported success varies with speed and distance.
  - The robot tilts and side-steps to place the net. Code: uzh-rpg/event-based_object_catching_anymal.
  - Sources: [arXiv 2303.17479](https://arxiv.org/abs/2303.17479); [project page](https://danielgehrig18.github.io/publication/forrai23icra) [S]
- **ES-Parkour** (Qiang Zhang, Jiahang Cao, Jingkai Sun, Yecheng Shao, Gang Han, Wen Zhao, Yijie Guo, Renjing Xu; arXiv 2503.09985, Mar 13 2025, v2 Mar 19; no venue on the abstract page):
  - Event camera + spiking neural network for quadruped parkour.
  - Reports 11.7% of the ANN baseline's energy use.
  - The abstract names neither the platform nor whether events are real or simulated.
  - Source: [arXiv 2503.09985](https://arxiv.org/abs/2503.09985) [V]
- **EV-Catcher** (arXiv 2304.07200): event-based high-speed catching, not on a legged robot. — [arXiv 2304.07200](https://arxiv.org/abs/2304.07200) [S]
- Event-based dodging on quadrotors (Falanga et al., Science Robotics 2020): 3.5 ms latency, up to 10 m/s relative speed. This is the reference point; it has not been ported to legged robots. — [Sci. Robotics aaz9712](https://www.science.org/doi/10.1126/scirobotics.aaz9712) [S]
- Quadruped reflexive evasion **without** events: APREBot (arXiv 2509.24733; LiDAR + RGB-D). Humanoid Dodgeball (arXiv 2610.40003). — [arXiv 2509.24733](https://arxiv.org/abs/2509.24733); [arXiv 2610.40003](https://arxiv.org/abs/2610.40003) [S]
- Possibly related, but not verified to use event cameras on legged robots:
  - FLEET, token-based event-camera RL (arXiv 2608.16523).
  - Spatiotemporal Agility, quadruped interception (arXiv 2608.06907; multi-camera, cites event catching).
  - REAL, extreme agility (arXiv 2603.17653).
  - Sources: [arXiv 2608.16523](https://arxiv.org/abs/2608.16523); [arXiv 2608.06907](https://arxiv.org/abs/2608.06907); [arXiv 2603.17653](https://arxiv.org/abs/2603.17653) [UNVERIFIED relevance]

### Inferences
- Event catching on ANYmal used a slow-moving robot (tilt and side-step) with a 4 m catch distance, so self-induced impacts were probably mild. Agile gaits (bound, pronk, flip) combined with event-based exteroception and explicit proprioceptive conditioning are still untested.
- An action/proprioception-conditioned event forecaster could act as an ego-motion and impact "self-model." That would separate self-induced events from object events, which catching and dodging pipelines need. It is the locomotion analogue of Vasco et al. 2017 on iCub.

### Gaps
- I could not check whether ES-Parkour uses real event hardware or simulated events (v2e or similar).
- I found no humanoid platform with event-based agile perception.
- FLEET, Spatiotemporal Agility, and REAL were not opened.
- The search budget was capped at about 15 calls; a follow-up pass through the uzh-rpg resources list ("Robotics" / "Legged" sections) is recommended for completeness.

---

## Cross-cutting "NOT done" list (for the novelty argument)
These follow from the above; each is supported by negative search results in a bounded search, not an exhaustive review.

1. Forecasting or predicting future event-camera output on any legged robot, conditioned on proprioception: none found.
2. Fusing events with leg kinematics or joint encoders for state estimation: none found. CEAR only notes that it is possible.
3. Characterizing the event stream around footstrikes: rate response, latency to IMU impact, dependence on lighting and gait. None found; existing work gives only qualitative "impacts break VIO" statements.
4. Gait-phase-aware or touchdown-gated event processing: none found. Periodic SLAM is frame-based and simulation-only.
5. Event-based foot-contact, slip, or own-gait detection from a body-mounted camera: none found.
6. Legged event datasets with hardware sync or contact/force ground truth: none. CEAR and M-SEVIQ both use post-hoc cross-correlation sync.
7. Nearest precedents to cite and contrast:
   - Vasco et al. 2017: joint-velocity-conditioned ego-motion model for events on iCub, without locomotion. [arXiv 1706.08713](https://arxiv.org/abs/1706.08713)
   - Roncone et al.: torso-command feedforward for gaze stabilization. [arXiv 1411.3525](https://arxiv.org/abs/1411.3525)
   - E-ATS / CEAR. [arXiv 2305.08962](https://arxiv.org/abs/2305.08962); [arXiv 2404.04698](https://arxiv.org/abs/2404.04698)
