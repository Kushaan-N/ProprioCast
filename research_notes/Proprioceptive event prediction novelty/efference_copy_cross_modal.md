# Cross-modal sensory prediction from body state: efference copy, forward models, proprioception-to-vision prediction (robotics + neuroscience), and what is open for event cameras

Context: ProprioCast predicts the next 50 ms of event-camera output on a Mini Cheetah (CEAR dataset), conditioned on proprioception. Past IMU helps a lot, joint state helps a little more right after footstrikes, and future joint angles add nothing.

Verification legend:
- No tag: the citation was checked this session, either against OpenAlex (DOI matched) or on an arXiv/PMC/publisher page returned by search.
- **[mem]**: the link or details come from prior knowledge and were not re-checked this session. Verify before citing.
- **[abstract-only]**: only the title or abstract snippet was seen.

---

## Q1. Robotics: robots predicting their own sensory consequences across modalities (sensorimotor contingencies, vision from proprioception/touch, forward models for self-other distinction, curiosity that discounts self-caused change, ego-noise cancellation)

### Takeaway
Robotics has a long tradition of action-conditioned sensory prediction: visuo-tactile and multimodal self-supervision, body-schema and self-other learning, curiosity driven by prediction error, and video prediction for control. Almost all of it uses frame cameras or touch. It predicts in order to control or to learn features, not to *cancel* reafference. Robot audition is the one clear analog where self-generated sensory input is explicitly predicted from joint state and subtracted: ego-noise suppression, since 2009. That literature is the closest methodological template for "predict self-induced events from proprioception, then subtract."

### Cited Findings
**Sensorimotor contingency, body schema, and self-other distinction**
- Sensorimotor-contingency theory (O'Regan & Noë 2001) is the classic philosophical framing: seeing is mastery of the law-like relations between movement and sensory change. **[mem]** [BBS 2001, doi:10.1017/S0140525X01000115](https://doi.org/10.1017/S0140525X01000115)
- A 2020 model survey (Univ. Hamburg / Humboldt / MPI CBS) covers sensorimotor representation learning for an "active self" in robots: forward models, sense of agency, body ownership, self-other distinction. **[abstract-only]** [arXiv:2011.12860](https://arxiv.org/abs/2011.12860)
- A June 2026 paper reports that a humanoid robot can distinguish self from others using proprioceptive-visual correspondence, i.e. by matching its own proprioception to what it sees. This is the most recent direct "proprioception-to-vision for self/other" robotics result found. **[abstract-only]** [arXiv:2606.13222](https://arxiv.org/abs/2606.13222)
- A 2025 paper studies "sensorimotor self-recognition" in robots driven by multimodal LLMs. **[abstract-only]** [arXiv:2505.19237](https://arxiv.org/abs/2505.19237)
- GeMuCo (Univ. Tokyo, 2024) is a generalized multisensory correlational model for body-schema learning that relates sensation and motion in the robot's own body. **[abstract-only]** [arXiv:2409.06427](https://arxiv.org/abs/2409.06427)
- "Teaching Robots to Build Simulations of Themselves" (Columbia, 2023) learns a self-model from vision. **[abstract-only]** [arXiv:2311.12151](https://arxiv.org/abs/2311.12151)
- Lanillos and colleagues use active inference / predictive coding for robot body estimation and self/other distinction, e.g. "Robot self/other distinction: active inference meets neural networks learning in a mirror" (ECAI 2020). **[mem]** [arXiv:2004.05473](https://arxiv.org/abs/2004.05473)

**Visuo-tactile and multimodal self-supervision**
- Lee et al., "Making Sense of Vision and Touch" (ICRA 2019), learns a multimodal representation of vision, force/torque, and proprioception through self-supervised objectives. These include predicting optical flow from action and predicting contact and time-alignment. **[mem]** [arXiv:1810.10191](https://arxiv.org/abs/1810.10191)
- DeepMind's "Learning rich touch representations through cross-modal self-supervision" learns touch features using vision/proprioception as the supervisory signal. **[abstract-only]** [arXiv:2101.08616](https://arxiv.org/abs/2101.08616)
- A 2024 paper on interpretable visuo-tactile predictive models for soft robots (BioRobotics Institute / UCL) is explicitly framed as predicting the sensory consequences of interaction. **[abstract-only]** [arXiv:2407.12197](https://arxiv.org/abs/2407.12197)
- M-TaSA (Waseda, Dec 2026) is "deep predictive learning of multi-fingertip tactile sensory attenuation". It is explicitly inspired by human sensory attenuation and distinguishes self-generated touch from object contact. This is the closest recent *robotic sensory-attenuation* paper found, but it is tactile, not visual. **[abstract-only]** [arXiv:2612.00827](https://arxiv.org/abs/2612.00827)
- A Sept 2026 paper (AIST / CNRS) anchors fingertip sensing to proprioception and proactive actions in a self-supervised way. **[abstract-only]** [arXiv:2609.29822](https://arxiv.org/abs/2609.29822)

**Curiosity / prediction-error exploration and self-caused change**
- ICM (Pathak et al. 2017) addresses self-caused versus uncontrollable change. It computes curiosity in a feature space learned by *inverse dynamics*, so that only agent-controllable aspects of the observation are predicted and uncontrollable distractors are ignored. [arXiv:1705.05363](https://arxiv.org/abs/1705.05363)
- Burda et al. 2019, "Large-scale study of curiosity-driven learning", documents the "noisy-TV" failure mode: agents are attracted to stochastic, unpredictable inputs. **[mem]** [arXiv:1808.04355](https://arxiv.org/abs/1808.04355)
- Other noisy-TV mitigations include aleatoric-uncertainty estimation (UCL, 2021; [arXiv:2102.04399](https://arxiv.org/abs/2102.04399)) and "Curiosity in Hindsight" for stochastic environments (DeepMind; [arXiv:2211.10515](https://arxiv.org/abs/2211.10515)).
- "Learning to See through Action: Predictive Curiosity for Robots" (Athena RC, Oct 2026) asks whether robots can learn vision from the visual consequences of their own actions, a developmental framing. **[abstract-only]** [arXiv:2610.14302](https://arxiv.org/abs/2610.14302)
- "Sensorimotor World Models: Perception for Action via Inverse Dynamics" (MPI-IS / ETH, June 2026) argues that latent JEPA-style world models should be shaped by action relevance through inverse dynamics. **[abstract-only]** [arXiv:2606.20104](https://arxiv.org/abs/2606.20104)
- A related 2026 paper argues that inverse-dynamics objectives preserve unstable modes in JEPA world models. **[abstract-only]** [arXiv:2610.07540](https://arxiv.org/abs/2610.07540)

**Ego-noise cancellation in robot audition (closest analog to efference-copy cancellation)**
- Ince, Nakadai, Rodemann, Hasegawa, Tsujino & Imura (2009), "Ego noise suppression of a robot using template subtraction", predicts motor noise from the current robot joint status and subtracts it, improving ASR during ego-motion. [ITU record](https://research.itu.edu.tr/en/publications/ego-noise-suppression-of-a-robot-using-template-subtraction/)
- Ince et al. (Interspeech 2010) splits audio into frames tied to the current motor status. A nearest-neighbour search over joint configurations retrieves the matching noise template. [ISCA PDF](https://www.isca-archive.org/interspeech_2010/ince10_interspeech.pdf)
- A Honda patent (US 8548802) represents motion status as joint angle, angular velocity, and angular acceleration. The closest template is retrieved from a database and subtracted from the audio. This is effectively a lookup-table forward model from proprioception to sensory input. [Google Patents](https://patents.google.com/patent/US8548802)
- A 2020 EURASIP J. Audio Speech Music Proc. paper feeds joint motor data, i.e. the robot's physical state, into ego-noise estimation weights. [Crossref 10.1186/s13636-020-00178-0](https://api.crossref.org/works/10.1186%2FS13636-020-00178-0)
- A 2018 arXiv paper feeds instantaneous motor state into DNN bottleneck features for humanoid ASR. It uses motor data as a secondary information source against ego-noise. [arXiv:1808.08702](https://arxiv.org/abs/1808.08702)
- The topic is still active for legged robots: "Open-Set Ego-Noise Separation for Legged-Robot Audition" (Univ. Tokyo, Sept 2026). **[abstract-only]** [arXiv:2609.07440](https://arxiv.org/abs/2609.07440)

**Action-conditioned video prediction (frame-based forward models)**
- Finn, Goodfellow & Levine 2016, "Unsupervised learning for physical interaction through video prediction", is action-conditioned and frame-based. **[mem]** [arXiv:1605.07157](https://arxiv.org/abs/1605.07157)
- Dosovitskiy & Koltun 2017, "Learning to act by predicting the future", predicts future measurements from sensory input plus action. **[mem]** [arXiv:1611.01779](https://arxiv.org/abs/1611.01779)

### Inferences
- **Ego-noise suppression is the closest prior art to the "cancel self-induced events" framing.** Its form is a sensory template as a function of (joint angle, velocity, acceleration), followed by subtraction, and the joint-state inputs are the same as ProprioCast's. It has been studied since 2009 and is now moving to legged robots. A ProprioCast paper should cite it as the auditory precedent and argue for what is new: vision, event cameras, spatially structured output, and much faster timescales.
- Most robotic self/other and sensory-attenuation work is tactile, or frame-based visual for manipulators. No paper was found that does self-induced-*visual*-signal prediction on a *legged* platform for cancellation or anomaly detection.
- The curiosity literature handles self-caused change implicitly, by learning features where uncontrollable change is invisible (ICM). It does not explicitly subtract predicted reafference. A ProprioCast forward model whose residual serves as an "exafference detector" is a different, more neuroscience-aligned mechanism.

### Gaps
- Some well-known sensorimotor-contingency robotics papers could not be re-verified this session (Laflaquière & Ortiz, NeurIPS 2019, on emergent spatial structure from sensorimotor prediction; Lang/Schillaci/Hafner on sense of agency in robots), so they are omitted.
- Quantitative ego-noise results (dB / WER gains) were not checked.

---

## Q2. Efference-copy-style cancellation of self-generated sensory input for event cameras: IMU/motor-based suppression, spiking forward models, ego-motion compensation and independently moving object (IMO) detection

### Takeaway
"Ego-motion compensation" for event cameras is mature. It comes in two forms:
- **Geometric:** motion compensation / contrast maximization, often IMU-aided for rotation.
- **Learned:** IMO segmentation such as EV-IMO, EMSGC, and 2026's learned Motion-aware Event Suppression.

All of it treats self-motion as rigid camera motion: a homography, rotation, or depth-dependent warp. Using *robot body state* (joints, gait) as an efference-copy-like predictor of events is nearly absent. The one clear precedent found is Vasco et al. (iCub, ICAR 2017). It learns corner velocities as a function of joint velocities and flags IMOs as mismatches, which is a literal efference-copy scheme, but it was done on a head with smooth gaze motions, not a legged robot. No work was found that predicts the *full future event stream* from proprioception, nor any that handles impact- or vibration-induced events (footstrikes), which are not rigid-warp-predictable.

### Cited Findings
**Direct proprioceptive or efference-copy precedent**
- Vasco, Glover, Mueggler, Scaramuzza, Natale & Bartolozzi, "Independent Motion Detection with Event-driven Cameras" (ICAR 2017), was done on the iCub head with an ATIS camera. It tracks event corners and "learns the statistics of their motion as a function of the robot's joint velocities when no independently moving objects are present". IMOs are flagged where measured corner velocity disagrees with the velocity predicted from ego-motion. Precision is about 90%, and the method is robust to head and target speed. [arXiv:1706.08713](https://arxiv.org/abs/1706.08713)
- A 2025 neuromorphic-vision review describes this work as using the robot's joint velocities to separate independent object motion from camera-induced motion. [arXiv:2504.08588](https://arxiv.org/abs/2504.08588)

**Geometric ego-motion compensation and IMO segmentation**
- Event-based vision survey (Gallego et al., TPAMI 2020). **[mem]** [arXiv:1904.08405](https://arxiv.org/abs/1904.08405)
- Contrast-maximization framework (Gallego, Rebecq, Scaramuzza, CVPR 2018). **[mem]** [arXiv:1804.01306](https://arxiv.org/abs/1804.01306)
- Mitrokhin et al. 2018, "Event-based moving object detection and tracking" (IROS). **[mem]** [arXiv:1803.04523](https://arxiv.org/abs/1803.04523)
- EV-IMO (Mitrokhin et al., IROS 2019), dataset and pipeline. **[mem]** [arXiv:1903.07520](https://arxiv.org/abs/1903.07520)
- Un-EVIMO, unsupervised independent motion segmentation (UPenn, 2023). [arXiv:2312.00114](https://arxiv.org/abs/2312.00114)
- Stoffregen et al., "Event-based motion segmentation by motion compensation" (ICCV 2019). **[mem]** [arXiv:1904.01293](https://arxiv.org/abs/1904.01293)
- EMSGC, "Event-based Motion Segmentation with Spatio-Temporal Graph Cuts" (Zhou et al., TNNLS). [arXiv:2012.08730](https://arxiv.org/abs/2012.08730)
- GeoIMO (Politecnico di Torino, June 2026) does geometry-driven, annotation-free independent-motion classification for automotive event data. **[abstract-only]** [arXiv:2606.24499](https://arxiv.org/abs/2606.24499)
- **Motion-aware Event Suppression** (Pellerito, Messikommer, Cioffi, Cannici, Scaramuzza; RSS 2026) calls itself "the first framework for Motion-aware Event Suppression". It jointly segments IMOs and *predicts their future motion so that dynamic events can be suppressed before they occur*. Reported results:
  - 67% better segmentation than the previous state of the art on EVIMO
  - 173 Hz inference, using under 1 GB
  - 83% faster ViT inference via token pruning
  - 13% lower VO ATE

  The arXiv page does not say whether IMU or proprioception is used; it appears to be event-only. This is the closest recent "predict events ahead of time" competitor. [arXiv:2602.23204](https://arxiv.org/abs/2602.23204)
- M²E-UAV (2026) is a benchmark for detecting a tiny UAV from a moving UAV-mounted event camera, where "ego-motion activates background edges" and swamps target events. **[abstract-only]** [arXiv:2605.10496](https://arxiv.org/abs/2605.10496)

**IMU-aided rotation compensation (common, cheap)**
- Falanga et al. use the IMU's average angular velocity to compensate rotational ego-motion before detecting dynamic obstacles on quadrotors. [arXiv:2103.05903](https://arxiv.org/abs/2103.05903)
- Later UAV works extend the warp to translation using IMU plus depth. [MDPI Drones 9(11):745](https://www.mdpi.com/2504-446X/9/11/745); [MDPI Drones 9(3):211](https://www.mdpi.com/2504-446X/9/3/211)
- An asynchronous blob tracker uses gyroscope ego-motion compensation to reduce tracking lag and overshoot, though it "still performed reasonably well without compensation". [arXiv:2307.10593](https://arxiv.org/abs/2307.10593)
- Event + IMU odometry is standard, e.g. Ultimate SLAM (Vidal et al. 2018; **[mem]** [arXiv:1709.06310](https://arxiv.org/abs/1709.06310)) and the Event-based Visual-Inertial Velometer (2023; [arXiv:2311.18189](https://arxiv.org/abs/2311.18189)).

**Bio-inspired (retina, fly, microsaccade) approaches**
- "Object Motion Sensitivity: A Bio-inspired Solution to the Ego-motion Problem for Event-based Cameras" (2023) implements retinal object-motion-sensitive (OMS) circuitry, which separates local motion from global ego-motion by center-surround *without* motor signals. **[abstract-only]** [arXiv:2303.14114](https://arxiv.org/abs/2303.14114)
- "Retina-Inspired Object Motion Segmentation for Event-Cameras" (GMU / USC / Northwestern, 2024). **[abstract-only]** [arXiv:2408.09454](https://arxiv.org/abs/2408.09454)
- An event-driven framework for fly-inspired motion detection (July 2026). **[abstract-only]** [arXiv:2607.05205](https://arxiv.org/abs/2607.05205)
- A microsaccade-inspired event camera (AMI-EV, UMD/Zhejiang, 2024) uses *deliberate* self-motion (a rotating prism) so that static texture keeps generating events. This is the reverse of cancellation: self-generated motion is induced, and its known kinematics are compensated. **[abstract-only]** [arXiv:2405.17769](https://arxiv.org/abs/2405.17769)
- VibES (Toronto, 2025) likewise induces vibration for persistent event sensing. **[abstract-only]** [arXiv:2508.19094](https://arxiv.org/abs/2508.19094)
- Motion on Demand (Nov 2026) does adaptive optical excitation along the same lines. **[abstract-only]** [arXiv:2611.30641](https://arxiv.org/abs/2611.30641)

**Legged robots with event cameras**
- M-SEVIQ (Jan 2026) is a multi-band stereo event + IMU dataset on a quadruped for perception under rapid motion. It is a possible second dataset alongside CEAR. **[abstract-only]** [arXiv:2601.02777](https://arxiv.org/abs/2601.02777)
- A general web search for "efference copy + neuromorphic/event camera + motor command" returned no event-camera work. Results were biology papers and a 2009 biped "efference copies in neural control of walking" paper ([Robotics & Autonomous Systems](https://www.sciencedirect.com/science/article/abs/pii/S0921889009000852)).

### Inferences
- **Open niche, part 1: body-state-conditioned event prediction.** The event-camera field models self-motion as a rigid 6-DoF warp, estimated from events or IMU. A legged robot adds self-induced signals that a rigid warp misses or handles poorly:
  - footstrike impacts, vibration, and rolling-shutter-like jitter
  - leg self-occlusion entering the field of view
  - gait-periodic oscillation of the event rate

  ProprioCast's result, that joint state helps specifically right after footstrikes, is evidence for exactly this component.
- **Open niche, part 2: event-level prediction, not a warp.** Vasco et al. 2017 is the only efference-copy-style precedent found. It predicts *sparse corner velocities*, not dense future event tensors, and it was done on a non-locomoting head.
- **Main competitor and natural baseline.** Pellerito et al. 2026 also predicts future events to suppress them, from events alone. Strong comparisons:
  - event-only forecasting versus event plus proprioception
  - IMU-warp compensation (rotation-only, or rotation plus depth) versus a learned proprioceptive forward model, measured as the residual event count left after subtraction
- **Testable prediction from biology.** Bio-inspired event work has used *retinal* (OMS) mechanisms but not *corollary-discharge* mechanisms. Retina-style center-surround and efference-copy subtraction are complementary, and they can be pitted against each other.

### Gaps
- No spiking-neural-network *forward model* that takes motor/IMU input to cancel events was found in the searches. It may exist in neuromorphic venues (ISCAS, Frontiers in Neuroscience: Neuromorphic Engineering) not covered here; treat this as unverified absence.
- Whether Pellerito et al. 2026 uses IMU could not be confirmed from the abstract page.
- The CEAR dataset and other legged event datasets were not checked for IMO annotations. Without them, an "exafference detection" evaluation would need synthetic insertions or new labels.

---

## Q3. Neuroscience of corollary discharge for vision during self-motion (mouse V1 locomotion and mismatch, saccadic suppression, cerebellar forward models, insect/fish efference copy, gait-locked vision), and which results give testable predictions for an event-camera robot

### Takeaway
The neuroscience strongly supports a predictive-subtraction account. Two lines of evidence:
- **Mouse V1:** layer 2/3 neurons signal *visuomotor mismatch*, i.e. visual flow different from the flow predicted by running. This prediction comes from motor cortex (M2/ACC), is learned through coupled experience, and has opposite-sign bottom-up and top-down inputs.
- **Flies, crickets, electric fish, primates:** these show cellular efference copies that are motion-specific, quantitatively matched to the expected reafference, and in some cases gated by behavioral context.

Human vision is also *stride-locked*: sensitivity oscillates about twice per stride and dips at footfall. That parallels ProprioCast's footstrike-specific effect.

### Cited Findings
**Foundations and reviews**
- von Holst & Mittelstaedt 1950, the reafference principle. [doi:10.1007/BF00622503](https://doi.org/10.1007/BF00622503)
- Crapse & Sommer 2008, "Corollary discharge across the animal kingdom" (Nat Rev Neurosci), the canonical cross-species review. [doi:10.1038/nrn2457](https://doi.org/10.1038/nrn2457) · [PMC5153363](https://pmc.ncbi.nlm.nih.gov/articles/PMC5153363/)
- Straka, Simmers & Chagnaud 2018, "A New Perspective on Predictive Motor Signaling" (Curr Biol), a review that includes locomotor efference copy. [doi:10.1016/j.cub.2018.01.033](https://doi.org/10.1016/j.cub.2018.01.033)
- Keller & Mrsic-Flogel 2018, "Predictive Processing: A Canonical Cortical Computation" (Neuron). [doi:10.1016/j.neuron.2018.10.003](https://doi.org/10.1016/j.neuron.2018.10.003)
- Cullen 2004, "Sensory signals during active versus passive movement" (Curr Opin Neurobiol). [doi:10.1016/j.conb.2004.10.002](https://doi.org/10.1016/j.conb.2004.10.002)

**Mouse V1: locomotion modulation and visuomotor mismatch**
- Niell & Stryker 2010: locomotion strongly increases visual response gain in mouse V1. [doi:10.1016/j.neuron.2010.01.033](https://doi.org/10.1016/j.neuron.2010.01.033)
- Saleem et al. 2013: V1 neurons integrate visual motion speed and running speed. [doi:10.1038/nn.3567](https://doi.org/10.1038/nn.3567)
- Keller, Bonhoeffer & Hübener 2012: in head-fixed mice coupled to VR, a subset of L2/3 V1 neurons responds strongly to sudden *mismatch* (visual flow halted while the mouse runs). [doi:10.1016/j.neuron.2012.03.040](https://doi.org/10.1016/j.neuron.2012.03.040)
- Zmarz & Keller 2016: mismatch responses have spatial "mismatch receptive fields", so they are retinotopically localized. [doi:10.1016/j.neuron.2016.09.057](https://doi.org/10.1016/j.neuron.2016.09.057)
- Leinweber et al. 2017: motor-related cortex (A24b/M2) sends visual-flow predictions to V1. These predictions are learned with visuomotor coupling. [doi:10.1016/j.neuron.2017.08.036](https://doi.org/10.1016/j.neuron.2017.08.036)
- Attinger, Wang & Keller 2017 (Cell): visuomotor coupling during development is needed for normal mismatch responses. Mice reared without coupling do not develop them. [doi:10.1016/j.cell.2017.05.023](https://doi.org/10.1016/j.cell.2017.05.023)
- Jordan & Keller 2020: visual flow and locomotion speed have opposite-sign influences on L2/3 neurons, consistent with explicit prediction-error (sensory minus predicted) computation. Mismatch was induced by 1-second flow halts. [doi:10.1016/j.neuron.2020.09.024](https://doi.org/10.1016/j.neuron.2020.09.024) · [PMC7772056](https://pmc.ncbi.nlm.nih.gov/articles/PMC7772056)
- Vasilevskaya, Widmer, Keller & Jordan 2023: locomotion-driven gain alone cannot explain mismatch responses, and coupling enhances them in an experience-dependent way. This was a rebuttal to Muzzu & Saleem (2021), who proposed mismatch = visual-halt feature selectivity. [PMC9945359](https://pmc.ncbi.nlm.nih.gov/articles/PMC9945359)
  - **Note the controversy:** Muzzu & Saleem 2021 (Cell Reports; **[mem]**) argue that much "mismatch" signal can be explained by visual feature selectivity. Mirroring this debate in robots means controlling for purely visual explanations of residuals.
- Locus coeruleus input to L2/3 facilitates learning of suppressed visual responses during locomotion (2023). [PMC10328511](https://pmc.ncbi.nlm.nih.gov/articles/PMC10328511)
- Solyga & Keller (eLife 2025): auditory cortex L2/3 shows audiomotor mismatch responses analogous to visual mismatch, a cross-modal generality. [eLife RP 95398](https://elifesciences.org/reviewed-preprints/95398.pdf)
- Schneider, Nelson & Mooney 2014 (Nature): motor cortex (M2) suppresses auditory cortex during movement, a synaptic basis of auditory corollary discharge. [doi:10.1038/nature13724](https://doi.org/10.1038/nature13724)

**Saccades and head movements in mouse and primate V1**
- Miura & Scanziani 2022 (Nature 610:135): in mouse V1, saccade-induced motion and external motion produce different responses because pulvinar supplies a non-visual saccade-related input. About half of saccade-responsive neurons (90/194) were tuned to saccade direction. [doi:10.1038/s41586-022-05196-w](https://doi.org/10.1038/s41586-022-05196-w) · [PMC9534749](https://pmc.ncbi.nlm.nih.gov/articles/PMC9534749/)
  - Caveat: a Current Biology commentary noted that the external-vs-saccade discrimination measurements were made head-fixed.
- Sommer & Wurtz 2002 (Science): in primates, the SC→MD thalamus→FEF pathway carries a corollary discharge of saccades. [doi:10.1126/science.1069590](https://doi.org/10.1126/science.1069590)
- Ross, Morrone, Goldberg & Burr 2001 review saccadic suppression and peri-saccadic perceptual changes. [doi:10.1016/S0166-2236(00)01685-4](https://doi.org/10.1016/S0166-2236(00)01685-4)
- Retinal contributions: Idrees et al. 2020, "Perceptual saccadic suppression starts in the retina" (Nat Commun). It shows part of the suppression is purely visual, not CD. **[mem]** [doi:10.1038/s41467-020-15890-w](https://doi.org/10.1038/s41467-020-15890-w)
- Parker, Brown, Smear & Niell 2020, review "Movement-related signals in sensory areas: roles in natural behavior" (Trends Neurosci). **[mem]** [doi:10.1016/j.tins.2020.05.005](https://doi.org/10.1016/j.tins.2020.05.005)
- Guitchounts et al. 2020 (Neuron), "Encoding of 3D head orienting movements in primary visual cortex". **[mem]** [doi:10.1016/j.neuron.2020.07.014](https://doi.org/10.1016/j.neuron.2020.07.014)

**Cerebellar forward models and the active-versus-passive distinction**
- Wolpert, Miall & Kawato 1998, "Internal models in the cerebellum" (TICS). [doi:10.1016/S1364-6613(98)01221-2](https://doi.org/10.1016/S1364-6613(98)01221-2)
- Blakemore, Wolpert & Frith 1998: self-tickle is attenuated by central cancellation from a forward model. [doi:10.1038/2870](https://doi.org/10.1038/2870)
- Brooks & Cullen 2013 (Curr Biol): primate cerebellar (rostral fastigial) neurons selectively encode *unexpected* self-motion. Cancellation happens only when actual proprioceptive feedback matches the expected consequence of the motor command. A motor command alone is not enough. [doi:10.1016/j.cub.2013.04.029](https://doi.org/10.1016/j.cub.2013.04.029)
- Requarth & Sawtell 2011 review cerebellum-like circuits (electric fish ELL and others) that build "negative images" of self-generated input through anti-Hebbian plasticity. [doi:10.1016/j.conb.2011.05.031](https://doi.org/10.1016/j.conb.2011.05.031)
- Bell 1981 (Science): in the mormyrid electric fish, the efference copy is *modified by reafferent input*. This is an adaptive, learned negative image. [doi:10.1126/science.7291985](https://doi.org/10.1126/science.7291985)

**Insects and fish during locomotion**
- Poulet & Hedwig 2006 (Science): a single corollary discharge interneuron inhibits the auditory pathway during singing in crickets. [doi:10.1126/science.1120847](https://doi.org/10.1126/science.1120847)
- Kim, Fitzgerald & Maimon 2015 (Nat Neurosci): in flying *Drosophila*, visual (VS/HS) neurons receive motor-related efference-copy potentials during spontaneous flight turns ("saccades"). These are of the sign and size needed to cancel the expected visual input. [doi:10.1038/nn.4083](https://doi.org/10.1038/nn.4083)
- Fujiwara, Cruz, Bohnslav & Chiappe 2016/17 (Nat Neurosci): in *walking* flies, HS cells carry a faithful internal representation of walking movements. [doi:10.1038/nn.4435](https://doi.org/10.1038/nn.4435)
- Fenk et al. 2021 (Curr Biol): in flies, motion vision is suppressed during course-changing but not course-stabilizing turns, so CD is context-gated. **[mem]** No link verified.
- Mischiati et al. 2015 (Nature, published 2014): dragonfly interception uses internal models, i.e. predictive head and body steering. [doi:10.1038/nature14045](https://doi.org/10.1038/nature14045)
- Zebrafish lateral line: motor-related efference inhibits hair cells activated by forward motion, and a single motor-nerve spike gives about 50% inhibition of glutamate release (Pichler & Lagnado). [PMC6947483](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6947483/)

**Gait-locked vision in humans**
- Davidson, Verstraten & Alais 2024 (Nat Commun): during walking in VR, visual detection accuracy, RT, and response likelihood oscillate at about 2 cycles per stride. Performance is best in swing phase and lowest around footfall. [doi:10.1038/s41467-024-45780-4](https://doi.org/10.1038/s41467-024-45780-4) · [PMC10920920](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10920920/)
- An EEG follow-up (n=37) found sensitivity phase-locked to gait, with troughs at footfall and gait-linked theta/alpha changes. [UTS repository](https://opus.lib.uts.edu.au/handle/10453/181094)
- A UNR dissertation found that heel-strike force transients increase eye velocity and reduce contrast sensitivity. It reported no overall walking effect on contrast sensitivity, a partial conflict with the other studies. [UNR](https://scholarwolf.unr.edu/entities/dissertation/e2f29a1f-9c64-4679-a826-a8b53abaa9dd)
- Blinks and saccades preferentially occur during double support. [Front Hum Neurosci 2020](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2020.561755/full)

### Inferences: testable predictions an event-camera robot study could mirror
1. **Mismatch / "halt" test (Keller 2012; Zmarz & Keller 2016).** Train a proprio→event forward model, then present decoupled episodes. Examples: external motion in the scene, or replayed visual input with a mismatched body state (swap IMU streams between episodes). Prediction: residual error spikes, and it should be spatially localized like mismatch receptive fields. Shuffled-proprioception controls give the "mismatch" condition for free.
2. **Experience-dependence (Attinger 2017; Leinweber 2017).** A model trained only on decoupled or shuffled proprio-event pairs should fail to produce selective residuals. Compare to a model trained on coupled data and measure how residual selectivity grows with training data.
3. **Signed prediction error (Jordan & Keller 2020).** Event polarity (ON/OFF) gives a natural two-signed error: predicted-but-absent versus unpredicted-present events. This maps onto the opposite-sign L2/3 populations.
4. **Feature-selectivity alternative (Muzzu & Saleem 2021 vs Vasilevskaya 2023).** Control whether "surprise" residuals can be explained by event-only predictors (e.g. Pellerito et al. 2026). The proprioceptive model should beat them specifically on self-induced events.
5. **Measured state beats commands (Brooks & Cullen 2013).** In primates, cancellation needs a match between expected and *sensed* proprioception. This is consistent with ProprioCast's finding that measured past IMU helps most and planned future joint angles add nothing. It suggests reframing the null result as biologically expected for a passive-mechanics-dominated platform.
6. **Context-gated CD (Fenk et al. 2021 **[mem]**; Kim 2015).** In flies, efference copy accompanies *voluntary course changes*, not stabilizing reflexes. Prediction: future/commanded joint angles should matter during gait transitions, turns, and backflips (the CEAR "backflip" sequences), but not during steady trot. This is a clean, testable split of the current null result.
7. **Gait-phase-locked suppression (Davidson et al. 2024).** Human visual sensitivity troughs at footfall. The robot analog is that event prediction error and the value of joint-state input concentrate around footstrike, which matches ProprioCast's observation. One could test whether "saccadic-suppression-like" gain reduction at predicted impact times (a cheap gating baseline) recovers most of the benefit of full prediction.
8. **Adaptive negative image (Bell 1981; Requarth & Sawtell 2011).** An online-updated forward model (anti-Hebbian / continual adaptation) should track changes in terrain, payload, or camera mount. Prediction: residuals return to baseline after adaptation, while external events remain detectable.
9. **Vision versus retina-level suppression (Idrees 2020 **[mem]**; OMS paper).** Contrast a purely visual mechanism (center-surround OMS) with an efference-copy mechanism, and ask which explains more variance during footstrikes versus smooth motion.

### Gaps
- No mouse study directly links V1 activity to *step-cycle phase* during natural locomotion; the search did not target this. It is a plausible further search ("V1 step cycle", "head bob mouse locomotion visual").
- Head-bob compensation literature (pigeon head-bobbing; linear VOR during walking) was not searched this session.
- Fenk et al. 2021, Idrees et al. 2020, Muzzu & Saleem 2021, Parker et al. 2020, and Guitchounts et al. 2020 are **[mem]** and need verification.

---

## Q4. Self-supervised representation learning from motion-conditioned prediction (learning features by predicting the sensory consequences of ego-motion)

### Takeaway
"Learning to see by moving" (Agrawal et al. 2015) and egomotion-equivariant features (Jayaraman & Grauman 2015) established ego-motion as a free supervisory signal. The lineage continues through unsupervised depth/ego-motion learning (frames, and events in Zhu et al. 2019) and now JEPA-style action-conditioned world models (2025–2026). No paper was found that uses *proprioception* (as opposed to camera pose or odometry) as the conditioning signal for self-supervised *event* representations on a legged robot.

### Cited Findings
- Agrawal, Carreira & Malik 2015 (ICCV), "Learning to See by Moving": a siamese CNN trained to predict camera egomotion between frames learns features competitive with class-supervised features. **[mem]** [arXiv:1505.01596](https://arxiv.org/abs/1505.01596)
- Jayaraman & Grauman 2015 (ICCV), "Learning image representations tied to ego-motion": features are trained to be equivariant to the agent's ego-motion, using odometry from KITTI and SUN. **[mem]** [arXiv:1505.02206](https://arxiv.org/abs/1505.02206)
- Zhou et al. 2017 (SfMLearner) learns depth and ego-motion self-supervised from video. **[mem]** [arXiv:1704.07813](https://arxiv.org/abs/1704.07813)
- Zhu, Yuan, Chaney & Daniilidis 2019 (CVPR) is the event-camera analog: unsupervised learning of optical flow, depth, and ego-motion from events through motion compensation. **[mem]** [arXiv:1812.08156](https://arxiv.org/abs/1812.08156)
- Self-supervised continuous-time depth and ego-motion from asynchronous events (Surrey, Nov 2026). **[abstract-only]** [arXiv:2611.27509](https://arxiv.org/abs/2611.27509)
- Lee et al. 2019 ("Making sense of vision and touch") uses action-conditioned flow prediction and contact prediction as SSL objectives for manipulation. **[mem]** [arXiv:1810.10191](https://arxiv.org/abs/1810.10191)
- Recent world-model SSL argues that representations should be shaped by action relevance: "Sensorimotor World Models: Perception for Action via Inverse Dynamics" (2026, [arXiv:2606.20104](https://arxiv.org/abs/2606.20104)) and inverse dynamics in JEPA world models (2026, [arXiv:2610.07540](https://arxiv.org/abs/2610.07540)). Both **[abstract-only]**.
- "Learning to See through Action: Predictive Curiosity for Robots" (2026) studies robots learning vision from the visual consequences of their own actions. **[abstract-only]** [arXiv:2610.14302](https://arxiv.org/abs/2610.14302)

### Inferences
- A ProprioCast SSL angle would be "learning to see events by walking". Proprioception-conditioned event forecasting is the pretext task, evaluated by linear probes on downstream tasks such as terrain classification, IMO detection, or odometry. It differs from Agrawal and Jayaraman in three ways:
  - event modality
  - a high-rate, multi-DoF body state instead of camera pose
  - the self-induced non-rigid component (impacts, leg occlusion)
- An important design point from the curiosity and inverse-dynamics literature: a *forward* model conditioned on proprioception learns features that explain self-induced change. Pairing it with an *inverse* objective (predict IMU or joint state from events) forces features to encode body-relevant structure. Comparing forward-only, inverse-only, and joint objectives would be a clean ablation.
- The project's finding that future joint angles add nothing suggests the SSL signal comes mostly from *sensed* body motion (IMU). That resembles Agrawal/Jayaraman's use of realized ego-motion rather than motor commands.

### Gaps
- No paper was found that combines (event camera) × (proprioceptive conditioning) × (self-supervised representation evaluation). This looks open, but the absence is based on about 4 targeted searches and is not exhaustive.
- Agrawal 2015 / Jayaraman 2015 arXiv IDs are from memory; verify before citing.
