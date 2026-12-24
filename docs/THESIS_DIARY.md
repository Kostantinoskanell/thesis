# Thesis Research Diary (July 2026 – December 2026)

A chronological, day-by-day record of what we built, what broke, what failed honestly, and how each result led to the next step — from Day 1 (`2026-07-17`) through `2026-12-05`. Dates up to W2 follow the repository's `git log`. The Track 3 work (D41–D43, entries dated 2026-12-04/05) was committed only on 2026-12-08 (`78fdec6`), so those dates come from the archive READMEs and pre-registration timestamps, not from git. Figures follow the archives and `docs/references/sota_decisions.md`.

> **Corrected 2026-12-08 after the Track 3 audit** (lead + 3 independent audits). The Track 3 entries below now carry the audit corrections (see the D41–D43 amendments in `sota_decisions.md`), and several W1 entries were brought in line with later W2 amendments (BL, D-A n = 3, L-C3/L-C4, M12f/g, D-A2 amendments 2–3).

---

## July 2026 — Building the Simulation Platform and First Spiking Controllers

### **2026-07-17 — Day 1: Repo Scaffold, MuJoCo Pivot, Go2 RL Walker, and MLP Baselines**
- **Started the repository (`M0`, `M1`, `M1b`):** Built the STDP/R-STDP reference plasticity unit tests, initial navigation environment, A\* teacher, and episode GIF renderer.
- **Engine pivot (`D1`, `D2`, `D3a`, `D3`):** Built a quick PyBullet A1 quadruped prototype (`P1`), then decided to retire kinematic/PyBullet control and run the entire thesis on the **real rigid-body Unitree Go2 model in MuJoCo**.
- **Solved GPU RL version conflicts:** Fixed a MuJoCo Playground / MJX / Warp dependency conflict on WSL2 (pinned pre-Warp Playground `0.0.5` + JAX `0.4.38`), ported the Go1 joystick task to the actual **Go2 XML model**, trained a 200M-step PPO velocity-tracking walker (`23.98` reward, upright at `0.27–0.30 m`), and exported it to Windows with near-bit-exact parity (`2.7e-7`).
- **Built the dynamic navigation arena (`D3`) and MLP baselines (`M2`):** Wired raycast LiDAR, parked obstacles, and fall detection into `Go2NavEnv` (~20× realtime). Plain Behavioral Cloning failed closed-loop due to covariate shift; switching to on-policy DAgger fixed it (`37%` success over 5 seeds × 30 eps; A\* teacher `62%`), and upgraded metrics to SPL, Wilson CIs, and an eligibility-trace TD(λ) online MLP baseline.

### **2026-07-18 — First Spiking Navigator (`M3`) and Initial R-STDP Pilot (`M4`)**
- **Pretrained ALIF-SNN navigator (`M3`):** Trained a surrogate-gradient ALIF spiking navigator on the DAgger dataset. It reached **`41%` success** (matching/beating the `37%` MLP) while firing sparsely at only **`1.4%`** rate.
- **Pilot go/no-go test (`M4`):** Wired R-STDP into the SNN with a TD-error third factor (`D8`) and input-layer plasticity + weight anchoring (`D9`). On a small pilot (`n = 30` episodes) under LiDAR sensor dropout, R-STDP jumped `7% → 30%`, giving an initial "GO" signal for rigorous testing.

### **2026-07-20 — Visual Rendering Bug Fix**
- Caught and fixed a MuJoCo rendering bug (`geom group 4`) that made walls and obstacles invisible in non-debug camera renders.

### **2026-07-21 — Terrain Shifts (`M4b/M4c`) and Launching the Spiking Locomotion Track (`L0–L3`)**
- **Terrain shifts (`M4b/M4c`):** Added ice/sand floor friction shifts and compared MLP vs. frozen SNN vs. R-STDP SNN on early small-sample runs (`n = 15`), motivating the question: *what if spiking control and plasticity run at the locomotion layer itself?*
- **Opened the L-track (`L0–L3`):** Got Isaac Lab running headless on the 8 GB RTX 4060 WSL2 laptop (`L0`), trained a baseline Go2 MLP walker (`L1`, reward `36.25`), built an initial rate-coded spiking actor (`L2`), then did a literature review (`D11`) and upgraded to a **PopSAN population-coded spiking actor** (`L2b`) integrated cleanly into `rsl_rl` PPO (`L3`).

### **2026-07-22 — Breaking the L3 Plateau, Catching a Belly-Flop by Eye, and First Walking Spiking Go2 (`L4–L5`)**
- **Fixed PPO's adaptive KL learning-rate collapse:** Switching to a fixed LR (`1e-3`) tripled RL reward, plateauing around reward `~8`.
- **Crucial lesson — always watch the video:** Rendered a rollout of the reward `~8` spiking policy and discovered it was **not walking at all** — it was belly-flopping into a stationary crouch.
- **Pivoted to distillation + DAgger (`L4`):** Distilled the walking MLP teacher into the PopSAN spiking actor and ran student-driven DAgger rounds → achieved a **robust walking spiking Go2 (`0` falls under sustained commands, verified on video)**.
- **Tested R-STDP on locomotion (`D13`):** Releasing the walking spiking policy to online R-STDP on ice **destabilized the gait** (collapsed into falls), exposing a sharp contrast between coarse navigation and delicate continuous motor control.
- **First locomotion energy analysis (`L5`, `D15`):** The naive distilled walker fired densely (`62.7%` → costlier than MLP). Adding a firing-rate penalty and shrinking timesteps to **`T = 5`** made it both walk cleanly and edge past the MLP (`178.1 nJ`, `1.04×` cheaper).

### **2026-07-23 — Fixing the Crouched Gait**
- Visual inspection spotted that the Go2 walked too low (`0.19 m`) because the MLP teacher itself had no height reward. Retrained the teacher with a `0.30 m` height target and re-ran distillation + DAgger + energy verification (`0.302 m`, `0` falls, `1.04×` cheaper at `T = 5`).

### **2026-07-24 — Fixing the Dragging Rear Leg**
- Visual inspection caught the rear-right leg partially dragging. Added Isaac Lab's `feet_slide` penalty (`−0.1`), retrained the teacher, and re-verified the full spiking pipeline (`0.338 m` upright, `0` falls, `181.0 nJ`).

---

## September 2026 — Statistical Rigor, Honest Negative Findings, and Competition Deliverables

### **2026-09-05 to 2026-09-22 — Powered Comparison (`M5`), Neuron-Model Ablation (`M4b`), Energy & Noise (`M6`), and Project Website**
- **M5 full comparison (`10 seeds × 30 eps`, Holm-corrected, `D16`):** Re-testing the M4 pilot at proper statistical power showed **R-STDP did NOT beat the frozen SNN** on sensor dropout (`19.3%` vs `21.3%`) — M4's `30%` had been a single-seed outlier.
- **M4b neuron-model ablation (`D17`):** Comparing frozen-LIF (`7.0%`) vs. frozen-ALIF (`17.0%`) vs. R-STDP-ALIF (`12.0%`) revealed that **the ALIF neuron model itself, not online synaptic plasticity**, provided the shift robustness.
- **M6 energy & noise sweeps:** Confirmed navigation energy win (`10.4×` SynOps / `2.4×` full accounting: `549.7 vs 1,321.7 nJ`), uncovered that sparse SNN energy is dominated by neuron-state updates and dense R-STDP costs `15.5 µJ` unless event-driven, and **refuted H4** (Poisson rate-coded SNN degraded faster under LiDAR noise than MLP).
- Built the GitHub Pages site (`docs/`) and fixed two visual bugs caught during audit (trajectory overlay and mislabeled sand GIF).

### **2026-09-23 — Terrain Retest (`D18`), Real `e-prop` Implementation (`D1`), and Proposal PDF**
- **Rigorous terrain re-test (`10 seeds × 30 eps`, `D18`):** Neither M4c ice nor sand replicated — at true `μ = 1.20`, R-STDP (`40.3%`) tied frozen SNN (`42.7%`) and lost significantly to MLP (`55.0%`).
- **Implemented `e-prop` from scratch:** Tested e-prop (a stronger 3-factor rule with neuron-dynamics eligibility traces) under the exact same sensor-dropout protocol → **null again** (best `+9.3 pts`, Holm `p = 0.078`), showing the negative result generalized beyond R-STDP.
- Confirmed the null on a custom deterministic map and compiled the thesis proposal PDF.

### **2026-09-24 — Complete 6-Shift Taxonomy (`D20`)**
- Tested three new shift types (`sensor_bias`, `sensor_range`, `goal_drift`) at full 10-seed Holm-corrected rigor. Across **all 6 shift types**, R-STDP achieved significant recovery over frozen SNN on **0 of 6**.

### **2026-09-30 — Ceiling Test and AI-Hub 2026 Competition Deliverables**
- Ran a training ceiling check and produced the Greek report, dark-theme slides, speech script, and video for the **AI-Hub 2026** competition, carefully removing any overstated claims.

---

## November 2026 — Major Methodological Upgrade (`R1–R6`), `SNN v2`, Memristors, Fixed-Point Hardware, and MuJoCo Spiking Walker

### **2026-11-18 — `R1` Thesis Review, Energy Model v2 (`E1`), and Meta-ES Setup**
- Conducted a critical thesis review (`R1`, `D21`), reformulating Hypothesis H1 around meta-learned rules on held-out shifts.
- Built **Energy Model v2 (`E1`)** including SRAM/DRAM memory and `INT8` accounting (fair `INT8` ratio `1.53×–1.84×` for the pre-SNN-v2 nets of that time; SNN v2's own numbers are under 2026-11-26), trained domain-randomized ALIF navigators (`M11`), and wrote the OpenAI-ES meta-learning pipeline (`M10`).

### **2026-11-25 — Sampling-MPC Teacher v2 (`T1`), Powered `P1` Controls, Temporal Shrinking (`L8`), and `R3` SNN Gap Plan**
- **Built Teacher v2 (`T1`):** Upgraded from static A\* (`72%`) to a velocity-aware sampling-MPC teacher predicting obstacle motion and wall bounces (**`98/100` success**, $p = 2.2\times 10^{-7}$).
- **Powered `P1` mechanism controls (`120` units):** Found a real `+10.1 pt` e-prop gain on dropout on the older weaker nets, verified via TD-shuffle (real credit assignment, not noise) and per-episode reset (within-episode adaptation).
- **Locomotion temporal shrinking (`L8`):** Showed `T = 1–2` with membrane carry walks cleanly and beats an `INT8` MLP once memory is counted (`79 vs 127 nJ`).
- **Closed initial SNN student gap (`R3 S1`):** Direct input + membrane readout lifted the SNN student from `54%` to `≈73%` (3-seed replication; the first single run read 74–79 %; still −8 vs the MLP).

### **2026-11-26 — Freezing `SNN v2` (`80.9%`), Designing `R4`, Memristor Simulator (`D-A`), and CPG Walker (`L-A`)**
- **Finalized `SNN v2` (`R3 S3 + S5`):** Adding sigma-delta LiDAR events + 2 rounds of SNN-driven DAgger lifted `SNN v2` to **`80.9%`** (matching the MLP's success at `881 nJ`/decision: 2.70× below the dense int8 MLP, 1.37× below the sparse int8 MLP, and ≈17 % above its own equally sparse 3-bit QNN twin), and froze it as the thesis's flagship navigator.
- **Boundary checks:** Showed `P1`'s e-prop gain did not transfer to sensor bias (`−2.8`, TOST-equiv) and vanished entirely on strong `SNN v2` (`−0.4`).
- **Designed `R4` shift benchmark (`E1–E7`, `L-A/L-B/L-C`):** Built E1 trap maps, E2 body shifts, E3 miscalibration shifts (`steer_bias`, `cmd_latency`, `lidar_yaw`), and the **NeuroSim-style memristive synapse wrapper (`D-A`)**.
- **Tested CPG + spiking residual walker (`L-A`):** CPG lowered mechanical Cost of Transport (`CoT`) and jitter, but cost more compute energy (`152.9 vs 80.0 nJ`) — suggesting **sparsity, not CPG**, gave the energy win.

### **2026-11-27 — Weekend 1 (Day 1): `P3` Sweep, `R6` Literature, `F1` Fixed-Point HLS Core, `S4′` Gate, and Thesis Skeleton**
- **Cross-platform audit:** Caught tiny floating-point divergence between Windows PC 1 and Linux PC 2, pinned MuJoCo `3.17.0`, and kept all comparisons strictly paired per machine.
- **`P3` adaptation sweep (`75,600` eps):** On `SNN v2`, e-prop and R-STDP failed on traps and all E3 miscalibrations. `ThreshAdapt` helped traps (`+19.9`) and `cmd_latency` (`+3.5`), but crashed badly on `steer_bias` (`−25.8`). *(W2 caveat, BL: about 60 % of the trap gain is reproduced by a simple deadlock-escape reflex, though ThreshAdapt still adds +14.3 on top of it. The latency gain is TOST-equivalent to 10 % random actions, so it may be oscillation-breaking rather than adaptation.)*
- **`S4′` Efference-Copy Homeostatic Gate (`D30`):** Kept trap gains (`+19.8`) while cancelling `steer_bias` harm (`+0.9`, TOST-equiv).
- **`F1` Fixed-Point & HLS C++ Forward Core (`D29`):** Showed closed-loop `INT8` SNN v2 is TOST-equivalent to float (`−0.4 pts`), discovered `INT8` round-to-nearest silently freezes plasticity (requiring 24-bit/stochastic rounding), and wrote the first bit-exact HLS C++ core (`fpga/hls/`).
- Completed `R6` literature review (46 verified papers) and drafted the initial 13-chapter thesis skeleton (`docs/thesis/`).

### **2026-11-28 — Weekend 1 (Day 2): `D-A` Memristors, `L9` MuJoCo Spiking Walker, `P4` Ceilings, `E5/E6`, and `L9b`**
- **`D-A` 120-unit memristor grid:** Realistic 32-level devices kept `91%` of e-prop's gain and 16-level dropped to `24%`. 8-level looked harmful in the pilot, but the W2 n = 3 re-analysis (BL) shows that 'L8 breaks learning' is not supported at n = 3 nets.
- **`L9` MuJoCo Spiking Walker (`D31`):** Ported the spiking walker from Isaac Lab into MuJoCo (`Go2Batch`, exact parity with `Go2RLWalker`). Pre-registered **`t2c_sp`** (`PopSAN T = 2` carry, sparse `λ = 0.3`) achieved **`0/420` held-out falls at `26.3 nJ/step` (`4.8×` cheaper than `INT8` MLP student, `43×` cheaper than teacher)** and closed-loop `INT8` parity.
- **`P4` DR & offline ceilings (`D32`) + `E5/E6` dose-response:** Mapped exact headroom across shifts and showed D30 gate is protective across severities.
- **`L9b` walker follow-ups:** Device-aware fine-tuning cut 16-level memristor walker falls from `69% → 7%` (`16%` noisy); reafference gating removed ~80% of `ThreshAdapt` harm on weak legs.

---

## December 2026 — Full Audit (`W2`), Closing Classical Walls, and Track 3 (`RTMA`, `L-RTMA`, `VSR`)

### **2026-12-03 — Weekend 2 (Day 1): Full-Stack `L-C/L-C2`, `F2` FPGA Plasticity Engine, Full Audit (`AU`), `S5`, `D-A2`, and `E7`**
- **Full-stack all-spiking navigation (`L-C` & `L-C2`, `24,000` eps, `D33`):** Plugged `t2c_sp` beneath `SNN v2` — cut energy per meter by **`65%`** (`59 vs 170 µJ/m`), but success stays −5.9 pts [−7.4, −4.3] below the teacher stack. Later tests showed that slower walking (`0.41 vs 0.46 m/s`) explains only about a third of the gap (L-C3, speed-matched teacher), and a yaw-tracking walker did not help (L-C4, −0.9 n.s.). The remaining gap is plausibly architectural (turn-onset lag).
- **`F2` FPGA Plasticity Engine (`D38`):** Built HLS C++ `ThreshAdapt` (`int24`) + rank-1 `e-prop` with `xorshift32` stochastic rounding, bit-exact across `12,781` decisions in C-simulation, at an estimated (analytic, C-sim only) **`117 BRAM36 (84%) / 126 DSP48 (57%)`** on Zynq-7020 for the whole engine including the forward core (ThreshAdapt alone ≈5 BRAM / 2 DSP).
- **Full Experiment Audit (`AU`) + Headroom (`HR`) + Deadlock Controls (`BL`, `55,980` eps):** Found **0 implementation bugs** across all 12 shifts (`27/27` replays), showed the plasticity nulls were *not* headroom limits (`HR`), and separated genuine adaptation from deadlock escape (`BL`).
- **Additional milestones closed:** `R7` literature review (55 papers), `L9c` device-in-the-loop PPO (`16`-level noisy falls `15.9% → 3.0%`), `S5` integral threshold (`D34`, `+12.9` on `steer_bias` but lost `cmd_latency`), `D-A2` accumulate-then-write (rescued 16-level devices to `95%`; amendment 2: a 1-step hysteresis keeps only 38 % of the gain; amendment 3: the dither reading was withdrawn, since random dither hurts (−6.2), while a 50-decision cancel window saves 37 % of writes at no detectable cost), and `E7` held-out meta-ES (`H1` not supported — effect was reward-free).

### **2026-12-04 — Weekend 2 Finalization & Track 3 Launch (`RTMA` v1 & `RTMA-v2` Heavy)**
- **Closed remaining classical tests (W2 wrap-up):**
  - **`E2b` body shifts (`115,200` eps):** **`0/28` navigator gains** (the gate was protective, not adaptive), suggesting body faults must be handled at the locomotion layer.
  - **`L-B` weak-leg locomotion (`72,000` eps):** Two online locomotion rules harmed the gait (`rm +29.4`, CPG modulation `+11.2`), and `L-RSTDP` was equivalent to Frozen. Only offline DR reduced falls (`−15.8`), without fixing forward heading drift.
  - **`E4` world shifts (`100,800` eps), `E7b` reward-constrained meta-ES (null), `AV` avoidability (`30,000` eps), `L-C3`, and `M12p/f/g`:** Moving-obstacle collisions trace to a student–teacher imitation-fidelity gap (student capacity itself untested), not to plasticity or a missing input trace.
- **Started Track 3 — `J-RTMA` (`D41`, `19,440` eps, `25/25` GIF match):**
  - Instead of modifying 317,952 navigation weights from scalar reward, **froze 100% of `SNN v2` weights** and added a 24-dim **predictive-coding reafference** frontend feeding either **`ReS-RMA`** (0 online weight writes) or **`Re-SMA`** (compact 3-factor plasticity).
  - Visual GIF inspection caught the cause of v1 `Re-SMA`'s `steer_neg` failure (`z_to_e` coupling).
  - *Audit 2026-12-08:*
    - The "D34" comparator was a non-locked variant, so the vs-D34 claims are suspended pending X1.
    - `lidar_yaw_neg` was pre-registered but dropped, and the pre-registered H_in_family and H_ood_composition fail as written. ReS-RMA is significant vs Frozen on lidar_yaw_pos (+10.0) and compound_sb_lat.
    - "Unseen" shifts are held-out combinations of the trained families.
    - The run used PC 1 / MuJoCo 3.10.0, so comparisons with W1/W2 archives are cross-platform.
- **Upgraded to `RTMA-v2` Heavy (`D42`, `32,640` eps, 5 figures, `40/40` cinema GIF match):**
  - Built **Dual-Bank Bipolar `ReS-RMA-v2`** (32 Fast LIF + 64 Slow ALIF, ternary `{-1, 0, +1}` spikes, 0 weight writes), **simulated INT8 `ReS-RMA-v2-INT8`** (`int8 + Q8.16` fake-quantisation in PyTorch), and **Decoupled `Re-SMA-v2`** (704 plastic synapses).
  - **`ReS-RMA-v2` achieved `+15.51 pts` mean across 13 shifts** (exploratory summary; Holm-significant vs Frozen on 11/13).
  - Versus the non-spiking `CNN-RMA` it is numerically ≥ on 13/14 conditions (11 higher, 2 ties, 1 lower), but **0/14 differences are Holm-significant** (pooled +3.3 [+1.0, +5.7], exploratory). The CNN reused the older v1 recipe, so the comparison is confounded.
  - Estimated adapter energy is ≈2.9× lower than a streaming CNN (the 13× figure assumed full-window recompute), and the adapter wakes 2.81× more under shift.
  - Simulated `INT8` (PyTorch fake-quant of the adapter) is equivalent to float within ±5 pts (60 units: −0.77, 90 % CI [−2.22, +0.67]). It fails the stricter ±2, and nothing ran on an FPGA.
  - Estimated hardware cost is `+7 BRAM36 / +6 DSP48` (analytic, no synthesis).

### **2026-12-05 — Locomotion `L-RTMA`, Push-Recovery `VSR`, and Prof. Hatzilygeroudis Meeting Kit**
- **Extended Track 3 to 50 Hz Locomotion & Full-Stack Navigation (`L-RTMA`, `D43`, `12,420` eps, 5 figures, `30/30` 3D GIF match):**
  - Trained 3 local sparse `PopSAN t2c_sp` walkers (`4.0–4.2%` firing) + 15 shift adapters using 32-dim joint-tracking reafference and physics-anchored torque restoration / slip damping (`+3 BRAM36 / +6 DSP48`, 0 online weight writes).
  - **Mean task-failure change across 9 shifts: `−19.33` (float) / `−20.25` (simulated INT8)**, a tie with `L-CNN-RMA` (`−19.21`). Per condition it ranges from `−59.4` (weak front-left leg) to `+6.2` (payload, worse).
  - Heading drift on surviving `weak_RL_0.6` forward walks falls ≈60 % (0.088 → 0.035 rad/s). The earlier "7.3×" was measured on episodes that fell.
  - Full stack: on `nav_weak_RL_0.5` only, goal-reaching rose from 4.4 % (8/180) to 21.1 % (`L-ReS-RMA`, 4.8×) and 33.3 % (`L-Re-SMA`, 7.6×). On dual-leg weakness, falls drop but the reach gain is n.s. On nominal navigation L-ReS-RMA is −7.8 [−17.8, +3.9], and dynamic collisions rise 17.2 → 35.0 %. Paired units: 45.
  - *Audit 2026-12-08:* these walkers are much weaker than the archived `t2c_sp`, which inflates every Δ. All gains act through the hand-designed Pathway A, so credit for the spiking estimator is suspended until the X2 control (hand-crafted estimator) reports. The INT8 equivalence fails ±2 and holds within ±5. The CNN energy ratio is ≈2.8× with a streaming CNN, not 13.7×.
- **External Push-Recovery Stress Benchmark & Wake-on-Impact Reflex (`VSR`, `15,840` eps, 1 figure, 3 Cinema 3D Kick GIFs):**
  - Evaluated `75–375 N` impulses across standing, walking, weak legs, and 4-kick gauntlets; confirmed `100%` standing survival up to `150 N`, but exposed a gap vs. the `MLP-Teacher` on `150 N` walking kicks (`55.6% vs 87.5%`) and 4-kick standing (`18.1% vs 58.3%`).
  - Built **`VestibularSpikingReflex` (`VSR`, `T = 2` bipolar ternary LIF, ≈6 BRAM36 by the ÷4608 rule, 0 weight writes, `0.39%` calm-stand duty, `20.8%` walking duty)**. It narrowed but did not close the gap: overall survival 44.1 % (float) / 44.3 % (INT8) vs 48.7 % for the teacher, and on 4-kick standing 44.4 % (float) / 52.8 % (INT8) vs 58.3 %.
  - **Exploratory (post hoc):** VSR was designed after the first sweep and evaluated on the same seeds. Teacher rows are triplicated across walker seeds. VSR raises pre-push falls in weak-front-leg walking (22.2 % vs 0 %), and its gate fires before the kick there. The "double dissociation" claim is not supported.
- **Prepared Prof. Hatzilygeroudis Meeting Kit:**
  - Wrote the plain-English study guide & FPGA board selection guide (`docs/meeting_hatzilygeroudis/CHEATSHEET_AND_FPGA_GUIDE.md`), rendered the **1080p Full-Thesis Journey Video** (`docs/meeting_hatzilygeroudis/thesis_full_journey.mp4`, `3 min 49 s`, 18 scenes across all 7 chapters), and compiled this complete research diary.

### **2026-12-16 to 2026-12-17 — Seven Follow-Ups (`P5`, `I7`, `I7v2`, `I11v2`, `I11v3`, `V3.2`, `I3v2`)**
_(11–16 December, `X3` to `I11`, is covered in `ROADMAP.md` and the archives, not yet in this diary.)_
- **`P5`:** unmodified `S*` collapses on simulated memristors even at 128 levels; retrained at 16 levels it has 0/64 falls in 6 s runs. A 4-bit core uses 40 instead of 68.5 BRAM36 on the Zynq-7020, bit-exact.
- **`I7` / `I7v2`:** error-gated plasticity is 7.9 points below the state-only adapter on large yaw shifts, and ties a 4-entry table on an action-dependent steering fault.
- **`I11v2` / `I11v3`:** the spiking forecaster beats the blob tracker and ties a dense CNN on hazard F1 at about 11× less estimated energy. As a navigator input it gave −9.4 points vs the original navigator.
- **`V3.2`:** idle updates fall from 21.5 % to 2.0 %, but large-yaw success drops 24.4 points.
- **`I3v2`:** gait switching on a dead leg covers 4.08 m vs 1.57 m, with 94 % vs 56 % falls.

### **2026-12-24 — Audit of the 16–17 December Work**
- Recomputed the headline numbers from the raw files; they reproduce. All nine plan hashes match, but plans and results share one commit, so git cannot show the plans came first.
- Corrected claims: `I7v2` (H2 missed, one shared fault), `I11v2` (ties the CNN, does not beat it), `I3v2` (selector not spiking, test seeds reused), `P5` (6 s test only).
- New 10 s check on `P5`: the retrained walker falls in 12/16 runs on 15 cm stairs up (original 0/16) and 16/16 on 25 cm stairs down (original 6/16).
- Added 11 side-by-side clips for `I7`, `I11v3`, `V3.2` and `I3v2`.
