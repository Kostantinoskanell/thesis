# T1 — Spiking Go2 walker on uneven ground, stairs, slopes and obstacles: PLAN

_Written 2026-12-13, before any training. Stage 0 of T1._

**Goal.** Every spiking walker so far (L3–L9, LA, LB, LRTMA, F5) was trained and tested on
**flat ground** only. The student asked to make it "walk on uneven ground, stairs and anything
else". T1 trains a rough-terrain teacher in Isaac Lab, distils it into spiking and non-spiking
students (perceptive and blind), and evaluates every arm per terrain type and level, in Isaac
and in MuJoCo (sim-to-sim).

## 1. Literature (verified 2026-12-13; full annotated list appended to `docs/references/locomotion.md`, "T1 sweep")

**Rough-terrain RL.**
* Rudin et al. 2022 (CoRL 2021, arXiv 2109.11978): massively parallel PPO with a game-inspired
  terrain curriculum. Isaac Lab's `Isaac-Velocity-Rough-Unitree-Go2-v0` is this recipe.
* Lee et al. 2020 (Sci. Robot., arXiv 2010.11251): privileged teacher → blind TCN student.
* Miki et al. 2022 (Sci. Robot., arXiv 2201.08117): height-sample teacher → recurrent
  belief-encoder student.
* Kumar et al. 2021 RMA (RSS, arXiv 2107.04034): history encoder regresses the extrinsics.
* DreamWaQ 2023 (ICRA, arXiv 2301.10602) and HIMLoco 2024 (ICLR, arXiv 2312.11460): one-stage
  blind estimators.
* Parkour: Zhuang et al. 2023 (CoRL, arXiv 2309.05665, DAgger), Cheng et al. 2024 (ICRA, arXiv
  2309.14341), Agarwal et al. 2022 (CoRL, arXiv 2211.07638).
* Stairs: Siekmann et al. 2021 (RSS, arXiv 2105.08328; blind stairs need memory); Chamorro et
  al. 2024 (arXiv 2402.06143; blind quadruped stairs).
* Current SOTA: attention-based map encoding (He et al. 2025, Sci. Robot., arXiv 2506.09588;
  AME-2, arXiv 2601.08485), and multi-expert DAgger + RL fine-tuning (Rudin et al. 2025, arXiv
  2505.11164). The latter finds that DAgger students stay below the experts on hard terrain.

**Spiking / neuromorphic terrain locomotion.**
* PopSAN (Tang et al., CoRL 2020, arXiv 2010.09635) is the architecture of our walker.
* Jiang et al. 2023 (arXiv 2310.05022) train a PopSAN-style SNN with PPO in Isaac Gym and
  evaluate it on legged_gym terrains **including stairs**. So T1 can NOT claim a "first spiking
  walker on stairs".
* ES-Parkour (Zhang et al. 2025, arXiv 2503.09985) distils a scandot ANN teacher into an SNN
  student on event-camera input.
* Atwi et al. 2026 (arXiv 2611.26074) do DAgger into an SNN for H1-2 on flat ground.
* **In our search we found no prior SNN that takes a population-coded height scan, and none
  that distils a height-scan teacher into perceptive and blind spiking students evaluated per
  terrain level with a sim-to-sim check.** This is stated as a search result, not an absolute.

**Distillation.**
* DAgger (Ross et al. 2011).
* Privileged teacher–student (Chen et al. 2019 "Learning by cheating"; Lee 2020; Miki 2022).
* rsl_rl's built-in `Distillation` (Schwarke et al. 2025, arXiv 2509.10771) is student-driven,
  online, with no aggregation buffer.

**Energy caveats.** Dampfhoffer et al. 2023 (TETCI), Yan et al. 2024 (arXiv 2409.08290) and
Lemaire et al. 2022: SNNs only win at low T and low rates once memory traffic is counted. The
repo's E1-v2 accounting already counts memory.

## 2. Design decisions (SOTA-feasible on one RTX 4060 Laptop 8 GB; trade-offs stated)

### 2.1 Teacher
Isaac Lab rough-terrain Go2 PPO (stock `UnitreeGo2RoughEnvCfg` + stock PPO 512-256-128 ELU,
lr 1e-3 adaptive, 24 steps/env), registered in our own module as `T1-Go2-Rough-Teacher-v0`
(`src/nmc/locomotion/terrain_isaac_cfg.py`, `terrain_register.py`). Two changes from stock:

1. **Asymmetric (privileged) critic.** The critic sees:
   * noise-free policy terms;
   * foot-contact flags;
   * base height above the scanned ground.

   This is SOTA practice (Lee 2020, Miki 2022, DreamWaQ) and costs nothing at deployment. The
   actor's inputs are unchanged: 235 = 48 proprio + 187 height scan (1.6 × 1.0 m grid at
   0.1 m, yaw-aligned), with stock noise.
2. **Terrain-relative anti-crouch term** (`base_height_l2`, target 0.30 m above the mean
   scanned ground, weight −10).
   * The L4 lesson: the stock flat Go2 teacher walked at 0.18 m and the student copied the
     crouch.
   * Same target and weight as L4's upright teacher, made terrain-relative with the stock
     `sensor_cfg` option.
   * Risk: on stairs the scan mean is a rough reference. Mitigation: the weight is moderate,
     and we watch the gait in GIFs.

Terrains are the stock curriculum: pyramid stairs up and down 5–23 cm, random boxes 2.5–10 cm,
random rough 1–6 cm, slopes 0–0.4 rad. There are 10 levels × 20 columns of 8 m tiles. A robot
moves up a level if it walked > 4 m in its episode and down if it walked < half the commanded
distance.

**Not chosen (trade-offs):**
* *Attention map encoding (AME, He 2025):* this is the SOTA encoder, but it needs extra memory
  and compute on an 8 GB laptop, and a spiking analogue of attention is a research project of
  its own. An MLP over the scan is the Rudin/Isaac standard and the right teacher for
  distillation into a PopSAN.
* *DreamWaQ / HIMLoco:* these are blind single-stage methods, so they are alternatives to the
  blind student, not to the teacher.
* *Depth-camera parkour / DTC:* out of scope.

**Caveat kept from stock:** the policy observes `base_lin_vel`. A real robot needs a state
estimator for it. All L-track walkers had the same input; the blind students keep it too.

**Hardware probe** (2026-12-13, `logs/probe*.log`; not training, 8 and 6 PPO iterations):
* 4096 envs use 6.7 GB of VRAM (out of 8.2 GB) and 5.9 GB of WSL RAM (out of 11 GB).
* ~10 s per PPO iteration (98k env steps), i.e. ~10k env steps/s, GPU-bound (74 % utilisation).
  2048 envs give the same throughput.
* Choice: **4096 envs** (stock), up to **3000 iterations ≈ 8.5 h**.
* Checkpoint every 50 iterations; resumable with `--resume --load_run`.

**Budget rule:** stop and report if no stairs-capable teacher is ready after about 12 h of
teacher training. "Stairs-capable" = it climbs 10 cm stairs in Isaac eval with ≥ 80 % success,
verified by GIF.

**Teacher acceptance gate** (screening seeds, before any student training):
* walks upright on flat ground (height ≥ 0.25 m, all four feet stepping, checked in a GIF);
* mean training terrain level ≥ 5 of 9;
* stairs-up 10 cm success ≥ 80 % in the eval grid.

### 2.2 Students (all distilled by DAgger in Isaac Lab from the one teacher)
| arm | network | input | temporal state |
|---|---|---|---|
| **P-SNN** (perceptive spiking) | PopSAN, 10 Gaussian fields per input dim, 3 LIF layers (256-128-128), 10 neurons per action, T = 2, carried membrane state, firing penalty λ = 0.3 on hidden + encoder (L9 `t2c_sp` recipe) | 235 (proprio + scan) | carried membrane |
| **P-MLP** (control) | ELU MLP 256-128-128 | 235 | none |
| **B-SNN** (blind spiking) | same PopSAN as P-SNN | proprio 48 × last 5 frames = 240 | carried membrane + 5-frame history |
| **B-MLP** (control) | ELU MLP 256-128-128 | 240 (same 5-frame stack) | none |
| **B-GRU** (recurrent blind control) | GRU(128) → MLP 128-128 | proprio 48 | GRU hidden state |

Justification:
* P-SNN vs P-MLP and B-SNN vs B-MLP are matched-input controls (the X2/X3/V3 lesson: always
  include a simple non-spiking control).
* B-GRU is the "memory" control the blind-stairs literature says is needed (Siekmann 2021,
  Lee 2020).
* A 5-frame history gives the feed-forward blind arms a short memory (RMA/Lee use a longer TCN
  history). This is a cost-capped compromise: 0.1 s of history. The T = 2 carried membrane
  alone has a memory of only a few control steps (d_v = 0.75 per tick), which is why the
  history is added.
* Population coding of the 187 scan points: each normalised point gets 10 Gaussian receptive
  fields, as for proprioception. There are 2350 encoder neurons for P-SNN. The encoder firing
  penalty keeps the scan encoding sparse.

**DAgger** (`scripts/t1_dagger.py`, custom, online, in the Isaac teacher env with the training
curriculum on):
* Mixture policy: β = 1 (teacher acts) for the first 10 % of iterations, then a linear decay to
  β = 0 by 40 %, then pure student. Per-env Bernoulli on each episode.
* Labels: the teacher's deterministic action on the same noisy observation.
* Aggregated ring buffer of the most recent ~2 M labelled transitions (CPU, fp16), stored as
  32-step sequences.
* Training: truncated BPTT over the 32-step sequences with burn-in 8 (the L9 recipe). Episode
  boundaries reset the state. Adam, cosine LR. MSE + λ·firing.
* We use our own loop rather than rsl_rl's `Distillation`: rsl_rl has no aggregation, no
  firing penalty, and no hook for carried spiking state.
* **Trade-off:** pure DAgger stays below the teacher on hard levels (Rudin 2025). RL fine-tuning
  of the student is a known remedy, but it is NOT done in T1: L4 showed PPO on spiking actors
  degrades gaits, so it would be a separate experiment.

Training seeds 0, 1, 2 per student arm (15 runs, about 20–40 min each).

### 2.3 Evaluation terrain set (Isaac; `T1-Go2-Eval-v0`)
The evaluation uses one column of 8 m tiles per (type, level), with fixed parameters. The
robot spawns at the tile centre (±0.25 m, yaw ±0.2 rad) with a command of forward 0.6 m/s and
heading 0. There is no push, no observation noise and nominal mass.

| family | levels | trained on? |
|---|---|---|
| flat | – | yes |
| random rough (uniform noise amplitude) | 2, 4, 6, 8 cm | yes up to 6 cm (8 = OOD) |
| slope up / slope down | 0.1, 0.2, 0.3, 0.4 rad | yes |
| stairs up / stairs down (0.3 m treads, 3 m platform, 5 steps) | 5, 10, 15, 20, 25 cm | yes up to 23 cm |
| random boxes (grid 0.45 m) | 5, 10, 15 cm | yes up to 10 cm |
| gap around platform | 10, 20, 30 cm | **no (OOD, exploratory)** |
| discrete obstacles (30 blocks) | 5, 10, 15 cm | **no (OOD, exploratory)** |

Isaac pyramid conventions are checked at evaluation time from the spawn height: "pyramid" has
its platform on top, so walking out goes down; "inverted" has it at the bottom, so walking out
goes up.

**Metrics** (per episode, 20 s):
* **success** = no fall, and the robot reaches ≥ 3.25 m from the tile centre along x. For
  stairs, that is past the last step at 3.0 m.
* **fall** = base contact (stock termination) or tilt > 60°.
* time to cross.
* **velocity tracking error**: mean |v_x − 0.6| plus |v_y| after 2 s, on survived steps.
* base height above ground.
* **CoT** = Σ max(τ q̇, 0) / (m g v).
* closed-loop spike rates → **energy per control step** (E1-v2 int8, L9 `l9_energy` /
  `la_energy.popsan_energy_nj` accounting unchanged; MLPs via `energy_v2.mlp_energy`; GRU priced
  as its MACs with the same int8 scenario).

**Sim-to-sim (MuJoCo).**
* Menagerie Go2 with torque actuators and the Isaac DC-motor PD reproduced in Python:
  kp 25, kd 0.5, 23.5 N m, torque–speed saturation at 30 rad/s.
* 200 Hz physics, 50 Hz control.
* Terrain: the Isaac tile height field, resampled at 2 cm into an MuJoCo `hfield`.
* The 187-point scan is re-created with `mj_ray` and the Isaac grid ordering.
* Teacher and students run closed loop on a subset of cells (flat, rough 4, slopes 0.2, stairs
  up/down 5/10/15, boxes 10).
* The Isaac Go2 USD and the Menagerie MJCF differ in mass, inertia and collision shapes, so a
  gap is expected. **If it is large, we report it as a finding.**

### 2.4 Statistics (repo conventions)
* Unit: training seed × episode. Hierarchical bootstrap (resample seeds, then episodes; 10,000
  reps) for 95 % CIs. Paired by episode spawn seed where both arms see the same episode.
* Holm over pre-declared families. TOST / non-inferiority via one-sided 95 % bounds (90 %
  two-sided CI).
* Screening seeds and final evaluation seeds are disjoint. Every choice (teacher checkpoint,
  student iteration count, X in H1) uses screening seeds only.

### 2.5 Pre-registration (written by `scripts/t1_prereg.py` BEFORE the final evaluation episodes)
`preregistration.json` + `.sha256` contains: hypotheses, arms, checkpoints, terrain cells,
seeds, metrics, decision rules and code hashes. Planned hypotheses (X, Y and the margins are
fixed in the prereg from screening data):
* **H1** P-SNN climbs stairs up to X cm, where X = the largest stairs-up height at which the
  teacher's screening success is ≥ 80 %. Pooled stairs-up success over heights ≤ X must be ≥
  0.8 × the teacher's. "Confirmed" if the one-sided 95 % lower bound of (P-SNN − 0.8 × teacher)
  is > 0; "supported" if only the point estimate passes.
* **H2** P-SNN is non-inferior to P-MLP in success, pooled over the in-distribution cells,
  margin −10 points (one-sided 95 % lower bound > −10).
* **H3** P-SNN energy per step (int8, closed-loop rates) < P-MLP's, in every training seed.
* **H4 (exploratory)** B-SNN keeps ≥ 80 % of the teacher's success on rough ≤ 6 cm and stairs ≤
  10 cm, but < 50 % of it on stairs ≥ 15 cm.
* Secondary, Holm-corrected: B-SNN vs B-MLP (non-inferiority, same margin); P-SNN − B-SNN on
  stairs ≥ 15 cm; MuJoCo − Isaac success gap per arm (descriptive).

## 3. Verification by watching (the L4 lesson)
* Isaac rollouts are recorded (base pose + joints) and replayed kinematically in MuJoCo on the
  same terrain geometry (the Isaac tile height field exported to MuJoCo).
* Selection rule for GIFs (no cherry-picking): for each arm × cell, the **first evaluation
  episode** (lowest env index in that cell) on screening seeds. Failure GIFs show the first
  failed episode at the hardest level the arm fails.
* Replay check: the replayed base trajectory equals the recorded one by construction. In
  closed-loop MuJoCo GIFs, the logged metrics come from the same rollout.

## 4. FPGA note
F5's walker IP (`walker_infer`) has a 48 × 10 = 480-neuron encoder. Adding the 187-point scan
makes it 2350 encoder neurons and multiplies the first-layer weights by ~4.9. We will estimate
the BRAM/DSP impact from F5's utilisation table. We will not synthesise.

## 5. Resumability
* `PROGRESS.md` holds the exact resume commands.
* Teacher: rsl_rl checkpoints every 50 iterations; resume with
  `--resume --load_run <dir>`. Terrain-curriculum levels restart at ≤ 5 on resume (not saved),
  documented.
* DAgger: checkpoints every 50 iterations with the buffer-free state (model + optimiser +
  iteration); the buffer refills.
* Evaluation: append-only CSVs, skipping finished (arm, seed, cell) keys.
* Large files go to `assets/t1_terrain/`.

## 6. Constraints honoured
* Additive files only (`src/nmc/locomotion/terrain_*.py`, `scripts/t1_*`).
* The IsaacLab installation is untouched: the tasks are registered from our module, and
  `train.py` is run unchanged via `scripts/t1_train_teacher.py`.
* No commits.

## 7. Pre-prereg deviations and the binding SNN stop rule (added 2026-12-14, before any prereg)

### 7.1 Deviation D1: SNN distillation recipe (screening, seed 0)
The first DAgger recipe (online, 600 iterations × 6 Adam steps of 1024 windows = 3.6k updates per arm)
left both spiking arms far behind their MLP controls. Seed 0, iteration 200: MSE p_snn 0.89 vs
p_mlp 0.16 and b_snn 0.58 vs b_mlp 0.035; ≥ 94 % of student-controlled episode endings were falls.
Diagnosis (debug-log `2026-12-14_t1-snn-dagger-underfit.md`): update-starved.
* The hidden weights were still at their initial std after 1200 updates.
* Only 12–25 % of hidden membrane voltages sat inside the surrogate-gradient window.
* L9's working `t2c_sp` recipe had ≈ 100k updates (batch 32 windows, BC stage at λ 0.015, then λ 0.3).
* β fell while the SNN was still far from the teacher.

The run was stopped at iteration ≈ 230. The new recipe applies to **all 5 arms and all 3 seeds** (equal budget).

### 7.2 Binding SNN stop rule (user instruction via the coordinator, 2026-12-14 ~10:40)
* **Attempts:** at most 2 recipe attempts for the SNN arms. A = the diagnosed fix; B = one more fix if A misses.
  Each attempt is judged on **seed 0 only**, at ≥ 300 DAgger iterations, i.e. after the β schedule has
  handed most control to the student.
* **Pass:** an SNN arm passes only if BOTH hold:
  (a) student-control falls ≤ 20 % of student episode endings over the last 50 iterations (`falls_student / eps_student` in log.csv);
  (b) a quick Isaac screening eval (16 episodes/cell, terrain seed 1234, spawn seed 100) gives success ≥ 0.75
      on each of flat, rough_04, slope_up_20 and stairs_up_10.
  MSE vs the MLP control is reported for information only; it does not decide anything.
* **If p_snn or b_snn passes:** keep the passing SNN arm(s), run seeds 0–2 for all arms on the final recipe, and
  continue the plan as written.
* **If neither passes after attempt B:** scrap the SNN students. Stop training them, finish T1 with the
  MLP/GRU students only (freed GPU time shortens the run), and write up the SNN failure honestly in the
  README + debug-log: each attempt, its curves and screening numbers, and the most likely cause. The teacher
  and the MLP/GRU results are still archived with GIFs.
* **Logging:** every check is logged in PROGRESS.md (time, attempt, numbers, decision).
* **Video gate (user addition, binding; an SNN arm must pass this too).** At each decision point, for every
  SNN arm AND its MLP control, render MuJoCo replays of the quick-screening episodes on flat, rough_04,
  slope_up_20 and stairs_up_10. The selection rule is fixed before looking: per cell, (i) the first
  recorded episode (lowest env index) and (ii) the recorded episode with the lowest forward progress. Both
  go into `gif_index_<tag>.csv`; no cherry-picking. For each clip also save a contact strip and a
  foot-height / gait diagram. Each clip gets a written verdict (PROGRESS.md + README) answering:
  - trotting (alternating diagonal pairs), or shuffling, hopping, dragging feet, knee-walking?
  - real forward progress at roughly the commanded speed (forward distance vs commanded distance, t_cross)?
  - does it climb the stairs, or rear up and stall?
  - normal body height (~0.30–0.34 m), or crouching / belly-sliding?
  - sliding on its feet?

  **An arm whose numbers pass but whose video shows stand-still, shuffling, crouch-walking or any other
  metric gaming FAILS** (the I3 lesson: optimisers learned to stand still and the metric counted it).
  Progress-based numbers (forward distance vs commanded, t_cross) are reported alongside.

### 7.3 Stop-rule check 1: attempt A judged (2026-12-14 ~12:05) and how attempt B is chosen
Attempt A (recipe v2) was judged on seed 0 at checkpoint iteration 325 (`snn_gate/gate_gateA.md`). It
**FAILS for both SNN arms**:

| arm | (a) student-control falls, iterations 276–325 | (b) success: flat / rough_04 / slope_up_20 / stairs_up_10 |
|---|---|---|
| p_snn | 0.65 (fails) | 1.00 / 0.88 / 1.00 / 0.75 (passes) |
| b_snn | 0.68 (fails) | 1.00 / 1.00 / 1.00 / 0.31 (fails) |

Video:
* p_snn walks with irregular steps at about 65 % of the commanded speed. On the stairs it stalls, then falls.
* b_snn falls at the first stair.

Revised diagnosis: the SNN is **representation-limited**, not update-limited. Even on pure teacher data its
BC MSE plateaus at about 10× the MLP's from iteration ≈ 60 on (p 0.33 vs 0.03, b 0.21 vs 0.012). Hidden
firing is dense (≈ 0.45), the deterministic T = 2 encoder quantises each input almost one-hot, and the first
layer has a fan-in of 2350.

**Attempt B selection (stated before the pilot results were read):**
* A BC-only pilot on screening seed 99, 80 iterations at β = 1, 384 envs per arm.
* It compares these p_snn variants:
  - base;
  - `+T4` (4 time steps);
  - `+fan` (fc0 init scaled to L9's fan-in);
  - `+pop20` (20 Gaussian fields per input, σ scaled);
  - `+h256-256-256` (wider hidden layers).
* p_mlp runs as reference.
* **Attempt B = the variant with the lowest mean BC MSE over iterations 70–79.** It is applied to both p_snn
  and b_snn. Everything else stays recipe v2.
* Attempt B is judged on seed 0 at ≥ 300 iterations with the same criteria (a), (b) and the video gate.

The MLP/GRU arms keep recipe v2 unchanged, so their seed-0 run is re-run in the same job for an equal
budget.

**Pilot outcome (12:13).** BC MSE, mean of iterations 70–79:

| variant | BC MSE |
|---|---|
| base | 0.325 |
| +fan | 0.314 |
| +T4 | 0.278 |
| +pop20 | 0.203 |
| **+h256-256-256** | **0.150** |
| p_mlp (reference) | 0.011 |

Attempt B = **p_snn+h256-256-256 and b_snn+h256-256-256**. This is the last allowed attempt. The best SNN
variant is still about 13× the MLP's BC error, so a pass is not expected; it is judged as written.

### 7.4 Stop-rule check 2: attempt B judged (2026-12-14 ~13:30). SNN students scrapped
Attempt B (hidden 256-256-256) was judged on seed 0 at it 325 (`snn_gate/gate_gateB.md`). It fails both
criteria and the video gate.

| arm | (a) student-control falls | (b) stairs_up_10 success | video, stairs |
|---|---|---|---|
| p_snn+h256 | 0.62 | 0.69 | crouched, stumbling climb or pitch-over fall |
| b_snn+h256 | 0.64 | 0.38 | falls at the first steps |

Under the binding rule (§7.2) **the spiking students are scrapped.** T1 finishes with the non-spiking
students:
* p_mlp, b_mlp, b_gru;
* seeds 0–2, recipe v2, 600 iterations, 512 envs per arm.

Deviation D2: seed 0 of these three arms resumes from the attempt-B run's it-325 checkpoint, with weights and
optimiser kept (`t1_dagger.py --allow-subset`). Its replay buffers restart empty there, as at any resume.
Seeds 1–2 run from scratch. The per-arm budget is unchanged.

**Revised confirmatory set** (replaces §2.5's SNN hypotheses; written before any final-evaluation episode;
`t1_prereg.py` encodes it):
* **H1**: P-MLP pooled success on stairs_up cells with height ≤ X ≥ 0.8 × the teacher's. Same X rule and
  CONFIRMED / SUPPORTED rule as before.
* **H2 (perception helps)**: P-MLP − B-MLP pooled success on stairs_up ≤ X and boxes 5 / 10 cm > 0.
  CONFIRMED if the one-sided 95 % bound (5th percentile) is > 0.
* **H3 (energy, descriptive)**: int8 energy per control step for the teacher, P-MLP, B-MLP and B-GRU (E1-v2,
  45 nm). The question "SNN cheaper than MLP" can no longer be tested; it is not claimed.
* **H4 (exploratory)**: B-MLP success ≥ 0.8 × teacher on rough_02..06 and stairs_up/down ≤ 10 cm (pooled),
  AND < 0.5 × teacher on stairs_up/down ≥ 15 cm (pooled).
* **Secondary (Holm)**:
  - P-MLP vs teacher non-inferiority, in-distribution cells, margin −0.10;
  - B-GRU − B-MLP, in-distribution cells, two-sided;
  - P-MLP − B-MLP on stairs_up/down ≥ 15 cm, two-sided.
* **Descriptive / exploratory, failed-the-stop-rule:**
  - the two attempt-B SNN checkpoints (seed 0, it 325, no further training) are run through the same final
    evaluation, plus the energy estimate from their measured spike rates;
  - this documents *where* they fail and what they would cost;
  - no claim is made from it.

## 8. Phase T1-S: "spiking must work". User override of the stop rule (2026-12-14 14:20)
**The user explicitly overrode the binding stop rule of §7.2** (relayed by the coordinator at about 14:15) and
redirected T1. Its goal is now to make the **spiking** walker work on terrain. The MLP/GRU students do not
matter to the thesis.

Consequences:
* The MLP/GRU DAgger runs were stopped at 14:20. Seed 0 had finished (600 iterations); seed 1 was killed early.
* `assets/t1_terrain/students/s0/{p_mlp,b_mlp,b_gru}_s0.pt` are kept as **reference only**. No more GPU training
  goes into them. One P-MLP number is reported as a reference row (evaluation only).
* Gates A and B (§7.3, §7.4; `snn_gate/`) are archived as the **failed DAgger-only attempts**.
* §7.4's revised confirmatory set is withdrawn. No final-evaluation episode had been run, and nothing was
  pre-registered.
* The only reference arm is the **teacher**.

**Success criterion for T1-S (from the user):**
* the spiking walker climbs stairs ≥ 10 cm;
* it crosses rough ground and slopes with falls ≤ 20 %;
* both are confirmed by the video gate (written verdicts on trot vs shuffle, progress vs commanded, stair
  climbing, height, slip), plus fall rate and success per terrain level.

Energy (SynOps → nJ) is reported. FPGA-friendliness is kept in mind: int8 later, low fan-in.

**Plan of T1-S (details in §8.x as they are fixed):**
1. Literature (Jiang et al. 2023 fully spiking legged locomotion; PopSAN; direct encoding; membrane readout;
   RMA variants), plus the lessons from our own archive (L7, L9, LA, ReS-RMA / L-ReS-RMA).
2. Architecture BC capacity pilot on teacher data. Target: SNN BC MSE within ≈ 3× the MLP's. The rule is
   fixed before looking (§8.2).
3. Closed-loop fix: PPO fine-tune of the best distilled SNN actor in Isaac Lab on the terrain curriculum.
   * The critic is a privileged MLP. It is used only in training and never deployed, which is standard
     asymmetric actor-critic.
   * The firing penalty is ramped as in LA.
   * Optionally, SNN PPO from scratch (Jiang et al. recipe) if the GPU budget allows.
4. Spiking RMA: base SNN policy + extrinsics latent z from a privileged encoder. A spiking adaptation module
   (ReS-RMA style, bipolar ALIF over proprio history) regresses z. Equal-budget non-spiking adaptation
   control. L-ReS-RMA physics-anchored residual where it fits.
5. Gates as above, then GIFs per milestone.

### 8.1 Paused students (user, 2026-12-14 ~14:30)
p_mlp / b_mlp / b_gru are paused at seed 0, it 600. No more training of any non-spiking student.
* Snapshot: a quick screen (flat / rough_04 / slope_up_20 / stairs_up_10, 16 episodes each) plus clips in
  `paused_students/`.
* The P-MLP number from that snapshot is the one MLP reference row. The teacher is the only reference arm.

### 8.2 Architecture BC capacity pilot: rule fixed before any pilot result is seen
New spiking actor `src/nmc/locomotion/terrain_snn2.py` (`DirectSNN`, base arms `p_dsnn` / `b_dsnn`):
* direct-current input;
* membrane-potential readout;
* current-based LIF with learnable leak and threshold;
* fast-sigmoid surrogate;
* carried state;
* hidden 256-256-256.

Pilot setup:
* `t1_dagger.py`, BC phase only: β = 1, λ 0.015;
* screening seed 99, 80 iterations, 256 envs per arm, recipe v2 optimiser (64 graphed Adam steps × 128 windows per iteration).

Arms, one change each from `p_dsnn+scan64` (except the first two):

| arm | what it tests |
|---|---|
| `p_snn+h256-256-256` | PopSAN anchor (attempt-B architecture) |
| `p_dsnn` | direct input, fan-in 235 |
| `p_dsnn+scan64` | spiking scan encoder 187 → 64 LIF; first hidden fan-in 48 + 64 |
| `p_dsnn+scan64+T4` | 4 ticks per control step |
| `p_dsnn+scan64+alif` | adaptive threshold |
| `p_dsnn+scan64+bn` | batch-norm on synaptic currents (folds at inference) |
| `p_dsnn+scan64+cnt` | spike-count population readout instead of membrane readout |
| `p_dsnn+scan64+nc` | no carried state |

**Metric:** BC MSE (teacher action units), mean of iterations 70–79. The non-spiking reference is pilot B's p_mlp: 0.0111 under the identical protocol (seed 99), so no MLP is retrained. **Target ≤ 3 × 0.0111 = 0.033.**

**Rule:**
* The winner is the spiking variant with the lowest MSE.
* Variants within 10 % of the best count as tied. Ties are broken in this order:
  1. lower T;
  2. lower first-layer fan-in;
  3. LIF over ALIF;
  4. no BN over BN;
  5. carry over no carry (FPGA cost and closed-loop memory).
* If no variant reaches the target, **one** second round is allowed: the top-2 single changes combined, plus a
  width-512 version of the winner, with the same rule.
* The winner is the initial actor for the teacher-guided RL stage (§8.3, written before that stage starts).

### 8.3 T1-S stages after the pilot (written 14:40, before any S1/S2 result)
**S1: distil the pilot winner.**
* Run DAgger recipe v2 (600 iterations, seed 0, 512 envs per arm) on the winner. Arms:
  - `p_<winner>`, the perceptive arm;
  - `b_dsnn` with the same options minus `scan`, the blind arm, a starting point for spiking RMA.
* Report the gate-A/B quantities (student-control falls over the last 50 iterations, quick screen, video). This is
  informational; the stop rule is overridden.

**S2: teacher-guided RL pilot** (`scripts/t1s_tgrl.py`).
* Setup:
  - start from the S1 perceptive actor;
  - PPO with the teacher's privileged critic as warm start (critic not deployed);
  - 4096 envs, 24 steps per iteration, 5 epochs × 4 minibatches, adaptive LR (KL 0.01);
  - std 0.25 (learned), entropy 0;
  - firing penalty λ ramped 0.015 → 0.3 over 30 % of the run (LA / L9);
  - parity mask at tolerance 1e-3.
* Three arms differ **only** in the imitation term:
  - `none`: α = 0;
  - `anneal`: α 1 → 0 over 80 % of the run;
  - `lagrange` (TGRL-style balance): α starts at 1, dual ascent on the budget E[MSE(μ, a_T)] ≤ ε, step 2 per
    iteration, α ∈ [0, 10]. ε = the S1 perceptive student's MSE under student control (mean of its last 50
    DAgger iterations), floored at 0.03.
* Each arm runs the first 150 iterations of a 600-iteration schedule (`--iters 600 --stop-at 150`).
* **Pilot rule:**
  - Quick Isaac screen of each arm's it-150 actor: 16 episodes per cell on flat, rough_04, slope_up_20,
    stairs_up_10, stairs_up_15; screening seeds 1234 / 100.
  - The winner has the highest mean success over the 5 cells.
  - Ties (within 0.03) are broken by: lower training fall fraction over iterations 130–149, then lower
    hidden firing.
  - The video gate applies to the winner: an arm whose numbers win but whose video shows stand-still,
    shuffling or crouch-walking is excluded, and the next arm is taken.
* This is **gate G1** (interim report to the coordinator).

**S3: main run.**
* The S2 winner resumes to 600 iterations, same schedule.
* **Gate G2** = the T1-S success criterion (§8): stairs ≥ 10 cm, rough and slopes with falls ≤ 20 %, by video.
  - Quick screen plus a per-level sweep (all stairs / rough / slope levels, 16 episodes);
  - videos with written verdicts.

**S4: spiking RMA, ROA-style** (Fu et al. 2022). Specified in §8.4 before it starts.
* A base spiking policy gets a latent z from a privileged encoder (friction, payload, terrain). A spiking
  adaptation module (bipolar ALIF over proprio history) is trained jointly, with the ROA regulariser.
* Equal-budget non-spiking adaptation-module control.

**Pilot outcome (15:01; `t1s/pilot_arch_log.csv`).** BC MSE, mean of iterations 70–79, seed 99.

| arm | BC MSE | hidden rate | encoder rate | note |
|---|---|---|---|---|
| PopSAN-h256 | 0.279 | 0.54 | | |
| p_dsnn | 0.141 | 0.36 | | |
| +scan64 | 0.132 | 0.37 | 0.33 | |
| +T4 | 0.066 | 0.37 | | |
| +alif | 0.092 | 0.17 | | |
| +bn | 0.088 | 0.29 | | |
| +cnt | 0.087 | 0.21 | | |
| **+nc** | **0.0311** | 0.21 | 0.22 | target ≤ 0.033 met: 2.8× the MLP's 0.0111, 9× below PopSAN |

**Winner by the rule: `p_dsnn+scan64+nc`.** No other variant is within 10 %, and the target is met, so there is no
second round. The blind version is `b_dsnn+nc`.

Finding: the carried membrane state, which L9 needed on flat ground, is what limited BC precision here. The
direct input, the scan encoder and the membrane readout each help. With no carry, the network is a per-step
T = 2 spiking feed-forward net. The blind arm keeps memory through its 5-frame input stack.
S1 was launched at 15:03 with `ARMS="p_dsnn+scan64+nc,b_dsnn+nc"`.

### 8.3a Amendment (15:13, before any S2 run): fixed lr, chosen by a short lr pilot
The smoke test (debug-log `2026-12-14_t1s-tgrl-smoke-lr.md`) showed two things:
* The T = 2 direct SNN's output is dominated by single-spike flips.
  * A ±1e-5 random-sign weight perturbation gives KL 0.06 at std 0.25 (max |Δμ| 0.8).
  * A ±1e-4 perturbation gives KL 0.44.
* As a result, the KL-adaptive lr collapses to its floor within one iteration.
  (The imitation-error rise seen at it 1 was later shown to be a state-distribution shift, not update damage; see the
  debug-log correction at 15:19.)

Change: S2/S3 use a **fixed lr** (`--lr-schedule fixed`). The KL is logged only.

**lr pilot**
* Actor: the pilot BC actor `t1s_pilot/p_dsnn+scan64+nc_s99.pt` (same architecture as S1). It runs on its own seed while S1 is
  still distilling.
* `--imit lagrange` (default ε 0.03), 512 envs, 40 iterations (5 critic-only).
* lr ∈ {1e-6, 3e-6, 1e-5, 3e-5}.

**Rule (fixed before looking)**
* Primary metric: mean `rew_step` (reward per env-step, the RL objective) over iterations 30–39.
* Guard: an arm is excluded if its mean `imit_mse` over iterations 30–39 exceeds 2× its iteration-0 value (the
  policy is running away from the teacher).
* Winner: the highest primary among non-excluded arms. A tie (within 2 % relative) goes to the smaller lr.
* If all arms are excluded: use 1e-6 and log it.

The chosen lr is used for all S2 arms.

### 8.4 S4 spec: spiking RMA, ROA-style (written 15:17, before any S4 run)
* **Env:** `T1-Go2-Rough-RMA-v0`, the teacher env plus:
  * friction DR: static 0.3–1.25, dynamic 0.25–1.0;
  * an `extrinsics` obs group, available only to the privileged encoder: friction, mass offset, noise-free height scan
    187, foot contacts 4.
* **Actor:** `RMAStudent` (`src/nmc/locomotion/terrain_rma.py`).
  * Base: the S1 spiking actor with a 16-d latent z as extra direct input current. The z weights start at zero, so
    behaviour at init equals S1.
  * Privileged encoder: MLP 193 → 128 → 64 → 16 (training only).
  * Adapter, **spiking** (`rma-snn-z16`): bipolar ON/OFF currents from the newest proprio frame (96) → ALIF 128 with
    carried state → membrane readout 16. 14,880 parameters; this is the only deployed estimator.
  * Adapter, **non-spiking control** (`rma-gru-z16`): GRUCell 48 → 48 → Linear 16. 14,896 parameters, i.e. equal
    size, and equal training budget.
* **Losses** (Fu et al. 2022, ROA), added to the S2/S3 TGRL loss:
  * adapter regression ‖ẑ − sg(z)‖²;
  * ROA regulariser λ_r ‖z − sg(ẑ)‖² on the encoder, with λ_r ramped 0 → 1 over the first half.
  * The fraction of envs acting on ẑ instead of z ramps 0 → 0.5 over the first half. This is our choice, to expose
    the base to estimation error; it is not a claim about ROA's exact schedule.
* **Arms** (seed 0, the S2-winner imitation mode and lr, same iteration budget each):
  1. `b-rma-snn`: blind base `b_dsnn+nc` (S1) + spiking adapter. **The RMA question.**
  2. `b-rma-gru`: same + GRU adapter (non-spiking estimator control).
  3. `b-plain`: blind S1 actor with plain TGRL, no latent, no adapter. This is the "does the adapter help at all"
     control, required by the X2/X3 lesson.
  * If budget remains: `p-rma-snn` (perceptive base + spiking adapter, friction / mass only).
* **Evaluation:** deploy with ẑ (adapter) only. Quick screen of 5 cells plus a friction sweep (0.3 / 0.6 / 1.0).
  Video gate with verdicts.
  * Report "adapter helps" only if arm 1 beats arm 3 by more than the cell-level 95 % CI.
  * Report "spiking estimator ≈ GRU estimator" only as a descriptive comparison (one seed, no equivalence claim).
* **Physics-anchored residual (L-ReS-RMA):** optional, only if arm 1 helps. ẑ_slope = an analytic pitch from the gravity
  vector, added as a fixed input; the adapter learns the residual.
* **int8:** the final deployed actor gets quantisation-aware fine-tuning (fake-quant, STE) before the FPGA note's
  numbers are claimed (see debug-log follow-up 15:16).

**8.3a guard amendment (15:20; at this point only iterations 0–2 of the lr 1e-6 arm had been seen, no comparison).**
The guard referenced the iteration-0 imitation MSE, which is measured on standing-start states. It would exclude
every arm through a state-distribution artefact (debug-log correction at 15:19).

New guard: exclude an arm if its mean `imit_mse` over iterations 30–39 exceeds 1.5× that of the lr 1e-6 arm (a
near-frozen policy: KL ≈ 3e-5 per iteration) over the same iterations. The primary metric and tie-break are unchanged.

**8.3a lr-pilot outcome (15:51; logs in `t1s/lrpilot/`).** Means over iterations 30–39 (pilot BC actor, seed 7, 512 envs):

| lr | rew_step | imit MSE | KL/upd | falls / episodes |
|---|---|---|---|---|
| 1e-6 | **0.02639** | 0.866 | 0.11 | 227 / 252 |
| 3e-6 | 0.02531 | 0.773 | 0.26 | 255 / 285 |
| 1e-5 | 0.02327 | 0.638 | 0.44 | 211 / 235 |
| 3e-5 | 0.02528 | 0.483 | 0.70 | 142 / 179 |

* Guard: threshold 1.5 × 0.866 = 1.30; no arm excluded.
* Primary: 1e-6 is highest. 3e-6 is 4 % lower, which is not a tie.
* **Rule result: lr = 1e-6 for S2.**

Observation (exploratory, not used for the decision): the higher lrs imitate better and fall less, especially 3e-5.
The primary metric's spread is about 10 % on one seed. The pilot actor falls on 80–90 % of episodes at every lr, so
none of these arms is close to walking the curriculum. If S2 at 1e-6 shows no progress by iteration 150, that is a
finding about the rule as well as about the method.

### 8.3b S1 outcome and deviation (16:50)
S1 finished at 16:46. Means over iterations 550–599 (`t1s/s1_log.csv`):

| arm | MSE | hidden act | encoder act | level | student falls |
|---|---|---|---|---|---|
| `p_dsnn+scan64+nc` | 0.174 | 0.106 | **0.001** | 6.1 | 71 / 833 |
| `b_dsnn+nc` | 0.075 | 0.096 | | 5.6 | 28 / 823 |

The perceptive arm's **scan encoder died**: activity went 0.208 → 0.039 between iterations 90 and 95, i.e. at the
start of the encoder-penalty ramp (enc_lam ≈ 0.008 at it 95), and it never recovered. Adam normalises the
coherent penalty gradient to full-lr steps, which overwhelm the weak BC gradient on the scan pathway; a silent LIF
layer gets no surrogate gradient back. The actor is therefore blind *and* memoryless (it has no history stack). That
explains its MSE being worse than the blind arm's.

**Deviation:** S1b re-distils the perceptive arm with `--enc-lam 0` (`scripts/t1s_s1b.sh` → `assets/t1_terrain/t1s_s1b/`).
This is the only change. The encoder firing is then reported, not penalised.
* S2 initialises from the S1b perceptive actor.
* ε = max(0.03, S1b MSE over iterations 550–599).
* The S1 perceptive actor is kept as a record (dead-encoder failure) and is screened alongside.

### 8.3c S2 / G1 outcome (18:14)
Deviations from §8.3 as written:
* 2048 envs instead of 4096 (VRAM headroom on 8 GB);
* fixed lr 1e-6 (§8.3a);
* ε = 0.0894 (from S1b, §8.3b).

The G1 quick screen of the it-150 actors (16 episodes per cell, seeds 1234 / 100):

| arm | flat | rough_04 | slope_up_20 | stairs_up_10 | stairs_up_15 | mean |
|---|---|---|---|---|---|---|
| none | 1 | 1 | 1 | 1 | 0.56 | **0.912** |
| lagrange | 1 | 1 | 1 | 1 | 0.38 | 0.875 |
| anneal | 1 | 1 | 1 | 1 | 0.38 | 0.875 |
| S1b init (not an arm) | 1 | 1 | 1 | 1 | 0.31 | 0.862 |

**Rule result: `none` wins.** Its margin of 0.0375 exceeds the 0.03 tie band. This is subject to the video gate
(`t1s/gates/index_g1.md`).

Honest reading: the whole difference is one cell, 9 vs 6 of 16 on stairs 15, which is within binomial noise.
At lr 1e-6 for 150 iterations, all three arms stay close to their S1b initialisation. The imitation-mode question
is effectively **not answered** by this pilot; the rule simply selects `none`.

### 8.3d S3 deviation: gait / collision fix (written 18:45, before any S3 run)
**Trigger.** The stair gait test (debug-log `2026-12-14_t1s-stairs-cadence.md`) found:
* body / head contacts with the stairs, confirmed for the blind student;
* the cadence part of the hypothesis rejected;
* short swings (≈ 0.15 s) shared by teacher and students;
* teacher shin contacts on step edges.

**Cause.** The teacher's reward is the stock Isaac Lab Go2 rough reward, which turns off the collision term and gives
feet air time weight 0.01.

**Chosen fix (most literature-supported).** Restore the two canonical terms of Rudin et al. 2022 (Table 2, CoRL 2021,
arXiv 2109.11978: "Collisions: knee, shank, foot-on-vertical-surface", and "Feet air time Σ(t_air − 0.5)"), at
Isaac Lab's base-config weights:
* `undesired_contacts` −1.0 on `Head_.*|.*_hip|.*_thigh|.*_calf` (threshold 1 N). This extends the stock THIGH-only
  term to the head and hips, where the student's contacts are.
* `feet_air_time` 0.125 (threshold 0.5 s).
* Env: `T1-Go2-Rough-Collide-v0`, and `T1-Go2-Rough-RMA-Collide-v0` for S4.

**Rejected alternatives.**
* A gait clock / frequency term (Walk These Ways, Margolis & Agrawal 2022): the cadence part was rejected, so there is
  nothing to correct.
* A feet-edge penalty (Cheng et al. 2024, Extreme Parkour): no toe-stubbing was observed (min riser gap 3–6 cm, no
  up-swing < 1 cm).
* Stair-curriculum emphasis: it does not target the measured contacts, and the curriculum already promotes to stairs.

Caveat: a collision penalty can *increase* freezing (standing still avoids contacts). The air-time term pushes against
that.

**S3 arms.** All start from `t1s_tgrl/none/` at iteration 150 (G1 winner), imitation `none`, run to iteration 600 of the
same schedule, 2048 envs.
* **S3a:** pre-planned S3, lr 1e-6 (the S2 directory resumed).
* **S3b:** lr 1e-5, stock reward. This separates the lr effect: at 1e-6 the policy barely moved in S2.
* **S3c:** lr 1e-5 + the fix env.

**G2-selection rule (fixed now).**
* Quick screen of each it-600 actor: 5 cells, 16 episodes, seeds 1234 / 100.
* Exclude an arm if any cell has fall rate > 0.20, or if the video gate fails (stand-still / shuffle / crouch on the
  cells it passes).
* Winner: the highest mean 5-cell success.
* Ties within 0.03 are broken by fewer head + hip contact events per episode on stairs 10 + 15 (`t1s_gaitstats.py`),
  then by lower hidden firing.
* The winner then gets the per-level sweep (G2 proper), the prereg, and the final evaluation.

**S4 amendment (to §8.4).** S4 uses the imitation mode, lr and reward env (stock or Collide) **of the G2 winner**, not of
S2. Reason: at S2's lr 1e-6, the zero-initialised latent weights and the adapter could barely move in 300 iterations.

### 8.3e S3 / G2 outcome and S_star selection (20:40)
**S3 quick screen** (16 episodes per cell, seeds 1234 / 100, 0 falls in every cell for every arm):

| arm | flat | rough_04 | slope_up_20 | stairs_up_10 | stairs_up_15 | mean |
|---|---|---|---|---|---|---|
| s3a, lr 1e-6 | 1 | 1 | 1 | 0.88 | 0.12 | **0.80** |
| s3b, lr 1e-5 | 1 | 1 | 1 | 0.44 | 0 | 0.688 |
| s3c, fix + lr 1e-5 | 1 | 1 | 1 | 0.56 | 0 | 0.712 |

* **§8.3d rule result: s3a** (pending its video gate).
* All S3 arms are worse than their own start (G1 it 150: 0.912).
* Diagnosis in debug-log `2026-12-14_t1s-rl-degrades-stairs.md`: the encoder-firing penalty decays the scan encoder,
  and the policy drifts from the teacher without an imitation anchor.
* The collision / air-time fix did not help at lr 1e-5.
* Verdict: **the PPO fine-tuning stage, as run, does not improve the spiking walker on stairs.**

**S_star for the final evaluation** (rule written now, after seeing the S3 screen; the selection is post-hoc on screening
seeds only):
* S_star = the T1-S perceptive spiking actor with the highest 5-cell screening mean among all screened candidates:

  | candidate | 5-cell mean |
  |---|---|
  | S1b (as s1_p in G1) | 0.862 |
  | G1 none | **0.912** |
  | G1 lagrange | 0.875 |
  | G1 anneal | 0.875 |
  | s3a | 0.80 |
  | s3b | 0.688 |
  | s3c | 0.712 |

  **→ S_star = G1 `none` at it 150** (`assets/t1_terrain/t1s_tgrl/none/actor_it150.pt`).
* The final evaluation uses fresh seeds, so its numbers carry no selection bias. The selection's winner's-curse
  applies only to the screening numbers above.
* s3a (the §8.3d rule winner) is evaluated alongside as a descriptive arm.
* The blind spiking arm is S1 `b_dsnn+nc` (`t1s_s1/b_dsnn+nc_s0.pt`), plus the S4 arms if they complete.

**S4 amendment 2.**
* The G2 winner's lr (1e-6) cannot train the zero-initialised latent path. S4 uses:
  - base lr 1e-5 (equal across the S4 arms, so the S3 drift affects all of them alike);
  - a separate Adam group at lr 1e-3 for the adapter and the privileged encoder (supervised regression, as in
    RMA / ROA);
  - imitation `none`; stock RMA env (the G2 winner used the stock reward).
* The S4 comparison is internal (snn adapter vs GRU adapter vs no adapter, all identical otherwise).

### 8.4a S4 outcome (02:10, 12-15)
* All S4 arms are indistinguishable on the quick screen (1 / 1 / 1 / 1 / 0.06).
* The ROA latent collapsed: adapter MSE → 0 by it 60, and base z-weights ≈ 30× smaller than the proprio weights
  (debug-log `2026-12-15_t1s-rma-latent-collapse.md`).
* The friction sweep is dropped (it would compare plain against plain).
* The S4 arms enter the final evaluation as pre-registered. H4 is expected to be null and uninformative about
  spiking estimators.
