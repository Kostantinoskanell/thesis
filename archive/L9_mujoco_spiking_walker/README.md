# L9 — Spiking Go2 walker in MuJoCo (the L-track ported to the navigator's simulator)

> *Note 2026-12-03 (W2): L9's exploratory PPO used code with a rare GPU-vs-NumPy replay divergence (PPO ratios explode for ~1/256 envs); training noisier than intended, evaluated policies stand. See `docs/debug-log/2026-12-03_l9-ppo-replay-divergence.md`.*

_2026-11-27 21:09 → 2026-11-28 · Weekend Track E′ · PC 2 (Linux, MuJoCo 3.17.0, RTX 5060 Ti) · nothing committed (the lead commits)_

![energy vs tracking](figures/fig_energy_vs_tracking.png)

## TL;DR

* **There is now a spiking Go2 walker in the navigator's own simulator.** It was distilled
  by DAgger from the MuJoCo Playground MLP teacher (`Go2RLWalker`). Isaac Lab is not needed.
* **Pre-registered test** (sha256 `c2e88200…`, frozen before any held-out episode):
  * 6 arms × 3 training seeds, scored on a held-out set of 140 episodes: new reset seeds,
    6 commands never used for any choice, and 10 command-switching episodes.
  * The phase-2 walker was chosen by a pre-registered rule on the selection set:
    **`t2c_sp`** (PopSAN T = 2, carried state, λ = 0.3 on hidden and encoder firing).
* **`t2c_sp` on the held-out set:**
  * **0/420 falls**, height 0.30 m, every foot steps at about 2 Hz (checked in GIFs).
  * **26.3 nJ per control step** at int8 (E1-v2, the L8/L-A accounting unchanged).
    That is **4.8× cheaper than an int8 MLP of L8's size** (127.4 nJ) and 43× cheaper than the
    int8 MuJoCo teacher (1143 nJ).
  * Planar velocity error is +0.046 m/s [+0.041, +0.051] worse than the teacher (0.129 vs
    0.083). This is just under the ±0.05 margin, but the 90 % CI crosses it, so it is **not
    TOST-equivalent**.
  * Mechanical CoT is +0.089 [+0.040, +0.140], i.e. +4 % of the teacher's 2.15 (equivalent
    within ±10 %).
  * A non-spiking MLP student of the same data size matches the teacher exactly (≡ on every
    metric). The tracking gap is the price of the rate code, not of the data.
* **CPG + spiking residual** (L-A design, refitted to the MuJoCo teacher):
  * It gives the lowest-power gait of any arm: CoT −0.34 [−0.39, −0.29] vs the teacher, and
    −0.44 vs the matched no-CPG arm (Holm p < 2e-4).
  * But it **falls more**: 24/420 (T2) and 20/420 (T3), mostly at fwd 1.0. T2 fails the
    pre-registered "walks" criterion (5.7 % > 5 %).
  * It also costs 2.3× the energy of the matched no-CPG arm (60.5 vs 26.3 nJ). This
    replicates L-A HL(ii) (smoother, cheaper gait) and L-A HL(i) (no energy win) in a second
    simulator.
* **Fixed point (phase 2a, pre-registered):** int8 weights are TOST-equivalent to float
  (+0.2 pts falls [0, +1.4]; planar error +0.000 [−0.002, +0.003]), and so are int6 and
  int8 + int16 state. **int4 per tensor breaks it** (+21.9 pts falls). Per-channel int4
  rescues most of it (+1.7 pts, but tracking +0.054). Same picture as F1 for the navigator.
  The int8 MLPs are also equivalent; the int4 MLP student breaks (+24.8 pts).
* **Memristive programming (phase 2b, frozen device):**
  * 64 levels is fine (+0.2 pts falls).
  * **8–17 levels destroy the walker** (+63 to +81 pts falls). D-A's tier-1 nav configs at
    L16 are therefore not usable for locomotion.
  * Write noise and d2d add little on top of the quantisation. Nonlinearity is inert for
    frozen weights, as predicted (identical numbers).
  * An exploratory follow-up refuted my "no zero level" explanation (L17 is as bad as L16).
  * L9 "never falls" only because the robot stands still. **Falls alone hide failures.**
* **L-B (phase 2c, pre-registered):** threshold homeostasis does not help a walker.
  * Weak rear-left leg (kp, kd and torque × 0.6): ThreshAdapt **raises** falls by
    +24.5 pts [+17.1, +32.9] (Holm p < 1e-3).
  * Payload 7 kg: −6.0 [−13.3, +1.0], not significant. Friction 0.35: −1.2 [−11.4, +9.0].
  * With no shift it costs tracking (+0.074 m/s).
  * The D30-style efference-copy gate (left/right mirror asymmetry of the walker's own targets)
    almost never closes (≤ 1.6 % of steps), so it changes nothing. D30's gate signal does not
    transfer to this shift.
* **Bug found and fixed** (debug-log `2026-11-28_l9-friction-shift-inert`): the friction shift
  was inert in my harness (foot/floor priority). Friction was re-run with the pre-registered
  rule unchanged. It also corrects the pre-registration text: the nominal contact friction is
  0.8, not 0.6.
* **L-C (exploratory, 20 episodes):** the frozen SNN v2 navigator driving the spiking walker
  in the D3 arena reaches 16/20 goals (1 fall) vs 17/20 with the stock MLP walker
  (`figures/lc_demo_t2c_sp_s0.gif`).
* **L7-style PPO fine-tune (exploratory, 3 seeds):**
  * CoT −0.106 [−0.137, −0.078]; the spiking gait's CoT is now ≈ the teacher's.
  * Planar error −0.008 [−0.015, 0.000].
  * Cost: 3/420 falls (was 0) and +2 nJ (§7).

## 0. Progress log (EET, timestamped; for resuming)

| time | event |
|---|---|
| 2026-11-27 21:09 | started; read L4/L5/L8/L-A READMEs, weekend prompt Track E, S4/D30, PopSAN, CPG and L8 scripts. MuJoCo Go2 RL walker benchmarks at 0.14 ms per 50 Hz control step (5 physics substeps) on one core, so CPU rollouts are cheap. No JAX/MJX installed: all rollouts are CPU MuJoCo, training on GPU (torch). |
| 21:15 | `src/nmc/locomotion/mujoco_walker.py` (batched Go2 harness, shifts, walk-test metrics). **Parity: `Go2Batch(1)` + batched teacher reproduces `Go2RLWalker` exactly (max qpos difference 0.0 over 300 steps).** Observation joints are FL/FR/RL/RR but actions/actuators are FR/FL/RR/RL (the teacher was trained with exactly this mismatch; matters for the CPG and the weak-leg shift). |
| 21:16 | teacher data: 3 × (256 envs × 1000 steps), broad command mixture re-drawn every 1–10 s, random trunk pushes up to 1.2 m/s (`scripts/l9_collect.py`, seeds 10000000–2). 33–42 teacher falls per file, all from pushes. |
| 21:18 | **teacher baseline, selection set (10 commands × 5 seeds): 0/50 falls**, height 0.29–0.31 m, planar error 0.06–0.15 m/s; under-tracks slow forward (cmd 0.3 → 0.17 m/s, 0.8 Hz steps) and fast forward (1.0 → 0.87). **Mechanical CoT 1.8–2.4, ~10× the Isaac numbers (0.15):** 105 W of the 110 W positive actuator power at 0.5 m/s goes into the XML's joint damping (2 N m s/rad; calf rms speed 3.4 rad/s). CoT is therefore comparable only within MuJoCo. |
| 21:20 | first spiking walker (PopSAN T = 2 + carry, λ 0.015, BC only, pilot seed 99): val-MSE 0.013; **21/50 falls** (back, yaw, lateral). An ELU MLP student 48-128³-12 on the same data: val-MSE 0.001, **0/50 falls** with BC only. NumPy deploy vs torch: mean |Δa| 2.6e-4 (`scripts/l9_parity.py`, PASS). |
| 21:24–21:32 | pilot DAgger lineage (seed 99, `scripts/l9_dagger_pilot.sh`): round 1 (β 0.3) → **0/50 falls**, planar error 0.134. CPG fitted to the MuJoCo teacher (`scripts/l9_cpg_labels.py fit`, `results/cpg_fit.json`): **rhythm explains 71 % of the teacher's action variance** (L-A Isaac: 65 %), gait 1.97 ± 0.66 Hz, feedback phase offset 0.048 rad. CPG + SNN pilot (T 3, BC): 18/50 falls; CPG DAgger lineage started. |
| 21:33 | phase-2 transforms written (`scripts/l9_variants.py`: int-b weights via F1 `quantise_weights`, int16 state, frozen memristive programming via D-A `DeviceArray`, ThreshAdapt and an efference-copy-gated variant; `scripts/l9_calib.py`). Smoke test on a pilot (screening seeds): int8 0/30 falls, int4 7/30, L16 nl2 s2 d5 6/30. |
| 21:36–21:45 | pilot lineage rounds 2–4 (selection set): 2/50, 4/50, **0/50 falls** (planar error 0.127–0.142; teacher 0.083). Offline val-MSE plateaus at 0.013 (teacher action units) from round 1 on — the precision floor of the dense T = 2 rate code; the MLP student reaches 0.001. Failures are at fwd 0.3 (where the teacher itself barely steps) and fwd 1.0. |
| 21:39–21:58 | CPG lineage: round 1 22/50 falls (DAgger labels relative to the student's own phase have df std 1.3 vs 0.77 on teacher data), **round 2: 3/50 falls**, planar error 0.150. Control pilot (seed 98) trained on the broader union with Hilbert labels but no CPG-student round: 14/50 → own-state DAgger is what makes the CPG walker work, as in L-A. |
| 21:50 | training-speed check: window batch 128 at lr 1e-3 is ~1.5–3× faster per epoch but reaches val-MSE 0.0143 vs 0.0129 at 20 epochs; kept the L8 batch (32 windows). Estimated GPU time for the 18 final runs ≈ 5 h (the small CUDA graphs time-slice the GPU, so parallel jobs do not add throughput). |
| 21:59 | pilot CPG lineage round 3: 2/50 falls, planar error 0.135 (selection set). **Pre-registration frozen: `preregistration.json` sha256 `c2e88200bed0d96a51d04b777be54db31fc0262afbae1490a4ac764d74b9fca5`** (arms, recipe, union data, protocol, metrics, selection rule, H1–H6, phase-2 grids and L-B rules, code hashes) — before any held-out episode (teacher included) and before any final training. Smoke test of the final pipeline (1 epoch, 8 envs) passed beforehand in a scratch directory. |
| 21:59 | final training launched: 6 arms × seeds 0–2 (`scripts/l9_final_train.sh`, 3 at a time, `logs/final/progress.log`). |
| 22:01 | **teacher, held-out set: 0/140 falls**, planar error 0.083 m/s, yaw error 0.059 rad/s (`results/heldout/walk_ho_teacher.json`). Teacher GIF rendered and frames checked (`figures/teacher_fwd0.6_sel100.gif`, strip PNG): upright at 0.31 m, legs under the body, leg configuration changes between frames. |
| 22:01–03:37 | final training, 18 runs (~65–80 min each, 3 in parallel on one GPU). Own-round collection falls (256 envs × 20 s, with pushes): t2c 89, CPG T2 227, CPG T3 207 (seed 0). |
| 03:39 | **selection set, final arms** (`results/selection_table.md`): MLP student 0/150, t2c 0/150, t1c_sp 3/150, t2c_sp 0/150, CPG T2 13/150, CPG T3 5/150. **Pre-registered rule → phase-2 walker = `t2c_sp`** (qualifying: t2c, t2c_sp; lowest energy 25.8 nJ). `phase2_choice.json` sha256 `6502d6409ccb9baff4a340577fa709c41c9867d0230f594f321785da77d48ede`, written before any held-out run of a final arm. |
| 03:45 | **held-out phase 1** (`results/phase1.md/json`): t2c_sp 0/420 falls, 26.3 nJ (4.8× below the int8 MLP student, 43× below the int8 teacher); CPG arms 24/420 and 20/420 falls (mostly fwd 1.0) but CoT −0.34 / −0.25 vs teacher. Details in §4. |
| 03:47 | phase-2 chain started (fixed point → device → calibration → L-B screening; `logs/phase2_chain.log`). |
| 03:50–04:00 | phase 2a/2b done; L-B severities locked (`lb_severity.json` d5f1cde8…). L-B evaluation found the friction family identical to no shift → **bug: floor-friction change inert** (foot/floor priority), fixed additively, re-screened with the unchanged rule (μ 0.35, `lb_severity_friction_fix.json` e2e6c202…) and re-evaluated; debug-log written. Exploratory device follow-up (L9/L15/L17) refuted the zero-level hypothesis. Lead allowed 7 CPU workers (≈03:48). |
| 03:50 | L-C demo (exploratory): navigator + spiking walker 16/20 goals vs 17/20 with the MLP walker; GIF frames checked. Held-out GIFs rendered and checked. |
| 03:52–04:12 | exploratory PPO fine-tune, 3 seeds × 300 iterations; held-out paired vs distilled: CoT −0.106, planar −0.008, falls +3/420. |
| 04:15 | README completed. |

## 1. Question and why MuJoCo

All spiking-walker results so far (L4, L5, L8, L-A) were trained and walk-tested in Isaac Lab on
another PC, with an Isaac (rsl_rl) teacher; the navigator lives in MuJoCo with a different Go2
walker (the Playground-trained MLP, `Go2RLWalker`). Isaac Lab is not installed on PC 2 and
installing it needs the NVIDIA EULA. So L9 re-does the L-track in MuJoCo with the navigator's own
walker as the teacher: (1) is there a spiking walker that walks the full command set in the
simulator the navigator uses, (2) what does it cost (compute energy, CoT), (3) does it survive
the hardware transforms that the weekend's other tracks studied for the navigator (int8/int6/int4
fixed point, F1; memristive programming, D-A), and (4) does threshold homeostasis (M14/P3, gated
per D30) help it under body shifts (L-B)?

## 2. Set-up

**Teacher.** `assets/go2_policy_export.npz`: MLP 48-512-256-128-24 (swish), deterministic action
= tanh of the first 12 outputs, targets = default pose + 0.5 · action into the XML PD servos
(kp 50, kd 0.5, joint damping 2, ±24 N m), 50 Hz control, 250 Hz physics. The batched harness
`src/nmc/locomotion/mujoco_walker.py` reproduces `Go2RLWalker` exactly (max |Δqpos| = 0.0 over
300 steps). Index conventions: observation joints FL/FR/RL/RR, actions FR/FL/RR/RL.

**Walk-test protocol** (`src/nmc/locomotion/l9_protocol.py`, frozen in the pre-registration).
20 s episodes (1000 control steps), Playground reset distribution (xy ±0.5 m, random yaw, base
velocity U(±0.5)) drawn from the episode seed, held command, flat floor (contact friction 0.8 = max(floor 0.6, foot 0.8); the pre-registration text says 0.6, see erratum §8), no pushes,
noise-free observations. Fall = trunk tilt > 60° or trunk height < 0.15 m.
* 10 canonical commands: fwd 0.3 / 0.6 / 1.0, back 0.5, yaw ±0.8, lateral ±0.4, arc (0.6, 0, 0.5), stop.
* **Selection set** (all choices): canonical × seeds 100–104 (50 episodes). Screening set (L-B
  severities): canonical × seeds 150–152.
* **Held-out set** (reported results only): canonical × seeds 9000–9009 (100) + 6 novel commands
  (fwd 0.8, back 0.3, diagonal (0.4, 0.3), arc right (0.3, 0, −0.6), backward arc (−0.3, 0, 0.4),
  lateral + yaw (0, −0.3, 0.5)) × seeds 9100–9104 (30) + 10 command-switching episodes (fwd 0.6 →
  stop → back 0.4 → yaw 0.8 → diagonal, every 4 s) = **140 episodes**.
* Metrics: falls; planar velocity error |v_xy − c_xy| and yaw-rate error after a 2 s settle (IMU
  velocimeter / gyro); trunk height; mechanical CoT = mean Σ max(τ q̇, 0) / (m g v) on translational
  commands; action jitter mean |a_t − a_{t−1}|; per-foot touchdown rate ("all legs step").
* Statistics (`scripts/l9_stats.py`): unit = training seed × held-out episode; paired by episode
  (and seed where both sides have seeds); hierarchical bootstrap CI (seeds, then episodes; 10,000
  reps); TOST via the 90 % CI; Holm over pre-declared families.

**Energy** (`scripts/l9_energy.py`): the L8/L-A E1-v2 accounting imported unchanged from
`scripts/la_energy.py` (int8 weights in SRAM sized to the model, int32 accumulate, int16 state,
state in registers as headline), from closed-loop held-out spike rates; CPG cost 2.16 nJ added
for CPG arms. References: int8 MLP 48-128-128-128-12 = **127.4 nJ** (identical to L8's int8
MLP, and the size of our MLP student), int8 MuJoCo teacher 48-512-256-128-12 = **1143.2 nJ**.

## 3. Training (DAgger distillation in MuJoCo)

* Teacher data: 3 × 256 envs × 1000 steps, commands from a broad mixture (|vx| ≤ 1.2, |vy| ≤ 0.6,
  |wz| ≤ 1.0, per-component on/off, 10 % stops) re-drawn every 1–10 s, random trunk pushes (≤ 1.2
  m/s every 2–6 s); collection seeds ≥ 10,000,000.
* Pilot lineages (seed 99, never reported as results): SNN T2 + carry, rounds 1–4 (β 0.3 then 0);
  CPG + SNN T3, rounds 1–3. Their DAgger files + the teacher files form the **union U** (10 files,
  2.56 M labelled states) used by every final arm (L-A design: same states for all arms).
* Recipe per arm × seed (pre-registered): stage A from scratch λ 0.015, 15 epochs on U; stage B
  arm's λ (+ encoder λ), 15 epochs; stage C one own-state DAgger round (256 × 1000, β 0) and 10
  epochs on U + own round with cosine LR 5e-4 → 5e-5. L8 network (PopSAN 10 fields/input, 3 × 128
  LIF, 10 outputs/action, carried state, truncated BPTT 32 / burn-in 8, CUDA graph).
* CPG arms: L-A's trot CPG (K = 3 Fourier pattern linear in command features, per-leg α, df,
  Kuramoto sensory phase feedback 4 rad/s) re-indexed for the MuJoCo joint order and refitted
  to the MuJoCo teacher (`src/nmc/locomotion/mujoco_cpg.py`, `scripts/l9_cpg_labels.py`).

**Pre-registration.** `preregistration.json`, sha256
`c2e88200bed0d96a51d04b777be54db31fc0262afbae1490a4ac764d74b9fca5`, frozen 2026-11-27 21:59. It was
frozen before any held-out episode and before any final training run. Two more locks:
* the phase-2 walker choice: `phase2_choice.json`, sha `6502d640…`;
* the L-B severities: `lb_severity.json`, sha `d5f1cde8…`, and after the bug fix
  `lb_severity_friction_fix.json`, sha `e2e6c202…`.

Each lock was written by script from selection- or screening-set data before the dependent
held-out runs. **Deviations:**
1. The friction shift re-run (bug fix, §8).
2. The device "zero-level" runs (L9/L15/L17) and everything in §6–7 are **exploratory**.

## 4. Phase 1 — results (held-out, 140 episodes × 3 training seeds per arm)

| policy | seeds | falls | falls/seed | planar err m/s | yaw err rad/s | height m | CoT (transl.) | P W | jitter | min-foot steps Hz | enc rate | hidden rate | SynOps | E int8 nJ (regs) | E int8 nJ (SRAM) | E v1 nJ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP teacher 48-512-256-128 | 1 | 0/140 | 0 | 0.083 | 0.059 | 0.306 | 2.15 | 131 | 0.081 | 1.9 | – | – | – | 1143.2 (1143–1143) | 1143.2 | 873.8 |
| MLP student 48-128³-12 (non-spiking) | 3 | 0/420 | 0/0/0 | 0.082 | 0.058 | 0.306 | 2.15 | 131 | 0.080 | 2.0 | – | – | – | 127.4 (127–127) | 127.4 | 186.1 |
| SNN T2 + carry, λ 0.015 | 3 | 0/420 | 0/0/0 | 0.108 | 0.106 | 0.305 | 2.19 | 124 | 0.110 | 1.9 | 13.6% | 22.9% | 38,747 | 176.7 (171–181) | 186.5 | 37.2 |
| SNN T1 + carry, λ 0.1 (+enc) | 3 | 2/420 | 0/1/1 | 0.152 | 0.156 | 0.302 | 2.34 | 112 | 0.128 | 2.1 | 2.9% | 6.3% | 4,807 | 23.7 (23–24) | 28.6 | 6.7 |
| SNN T2 + carry, λ 0.3 (+enc) | 3 | 0/420 | 0/0/0 | 0.129 | 0.132 | 0.304 | 2.24 | 119 | 0.106 | 2.0 | 1.7% | 3.2% | 5,169 | 26.3 (26–27) | 36.1 | 7.0 |
| CPG + SNN T2, λ 0.3 | 3 | 24/420 | 8/8/8 | 0.130 | 0.155 | 0.302 | 1.82 | 99 | 0.086 | 1.9 | 3.4% | 6.9% | 11,840 | 60.5 (59–62) | 71.0 | 13.3 |
| CPG + SNN T3, λ 0.3 | 3 | 20/420 | 2/6/12 | 0.125 | 0.145 | 0.303 | 1.90 | 110 | 0.090 | 2.0 | 3.6% | 7.7% | 19,380 | 96.5 (95–99) | 112.3 | 20.1 |

## Paired comparisons vs the teacher (held-out; arm − teacher; 95 % CI; ≡ = TOST-equivalent)

| arm | Δ falls (pts) | Δ planar err (m/s) [TOST ±0.05] | Δ yaw err | Δ CoT (transl.) [TOST ±10 %] | Δ jitter |
|---|---|---|---|---|---|
| MLP student 48-128³-12 (non-spiking) | +0.0 [+0.0, +0.0] ≡ | -0.001 [-0.003, +0.000] ≡ | -0.001 [-0.002, -0.000] | -0.004 [-0.015, +0.005] ≡ | -0.001 [-0.001, -0.001] |
| SNN T2 + carry, λ 0.015 | +0.0 [+0.0, +0.0] ≡ | +0.025 [+0.021, +0.028] ≡ | +0.047 [+0.044, +0.051] | +0.042 [+0.019, +0.068] ≡ | +0.029 [+0.025, +0.033] |
| SNN T1 + carry, λ 0.1 (+enc) | +0.5 [+0.0, +1.7] ≡ | +0.069 [+0.062, +0.077] | +0.097 [+0.092, +0.101] | +0.190 [+0.146, +0.236] | +0.047 [+0.043, +0.051] |
| SNN T2 + carry, λ 0.3 (+enc) | +0.0 [+0.0, +0.0] ≡ | +0.046 [+0.041, +0.051] | +0.073 [+0.069, +0.077] | +0.089 [+0.040, +0.140] ≡ | +0.025 [+0.022, +0.027] |
| CPG + SNN T2, λ 0.3 | +5.7 [+2.6, +9.0] | +0.050 [+0.045, +0.056] | +0.097 [+0.089, +0.105] | -0.342 [-0.392, -0.294] | +0.008 [+0.006, +0.011] |
| CPG + SNN T3, λ 0.3 | +4.8 [+1.2, +9.5] | +0.043 [+0.037, +0.049] ≡ | +0.086 [+0.080, +0.093] | -0.251 [-0.293, -0.210] | +0.011 [+0.008, +0.013] |

## H1 — does the arm walk? (pooled falls ≤ 5 %, every seed ≤ 10 %, height ≥ 0.25 m, every foot ≥ 0.5 Hz)

| arm | pooled fall rate | worst seed | height | min-foot steps Hz | walks |
|---|---|---|---|---|---|
| MLP student 48-128³-12 (non-spiking) | 0.0% | 0.0% | 0.306 | 1.96 | yes |
| SNN T2 + carry, λ 0.015 | 0.0% | 0.0% | 0.305 | 1.94 | yes |
| SNN T1 + carry, λ 0.1 (+enc) | 0.5% | 0.7% | 0.302 | 2.08 | yes |
| SNN T2 + carry, λ 0.3 (+enc) | 0.0% | 0.0% | 0.304 | 1.98 | yes |
| CPG + SNN T2, λ 0.3 | 5.7% | 5.7% | 0.302 | 1.93 | **no** |
| CPG + SNN T3, λ 0.3 | 4.8% | 8.6% | 0.303 | 2.00 | yes |

## H5 — CPG + SNN T2 λ0.3 minus no-CPG SNN T2 λ0.3 (paired by seed index and episode; Holm over 4)

| metric | Δ (95 % CI) | Holm p |
|---|---|---|
| cot | -0.441 [-0.528, -0.368] | 0 |
| jitter | -0.018 [-0.019, -0.016] | 0 |
| falls | +5.7 [+2.6, +9.0] | 0 |
| xy_err | +0.005 [-0.001, +0.013] | 0.004 |
| int8 energy (nJ) | 60.5 vs 26.3 (+34.2) | – |

int8 MLP student 127.4 nJ; int8 teacher 1143.2 nJ. Energy = mean over seeds (range) of the closed-loop held-out spike rates.

Notes on these tables:
* The H5 xy-error row: the bootstrap CI includes 0, but the permutation p is 0.004. The
  permutation test treats episodes as exchangeable and ignores seed variability, while the
  hierarchical bootstrap includes it. Read it as **no reliable tracking difference**.
* "Holm p 0" means p < 5e-5 (20,000 sign flips) before the ×4 correction.

**Per-command planar error** (m/s, survived episodes, pooled over seeds):

| policy | fwd 0.3 | fwd 1.0 | back 0.5 | yaw L 0.8 | lat L 0.4 | stop (drift) | switch | diag (novel) |
|---|---|---|---|---|---|---|---|---|
| teacher | 0.135 | 0.151 | 0.062 | 0.064 | 0.065 | 0.000 | 0.076 | 0.109 |
| MLP student | 0.129 | 0.147 | 0.063 | 0.062 | 0.064 | 0.000 | 0.075 | 0.103 |
| SNN T2 λ.015 | 0.158 | 0.198 | 0.076 | 0.065 | 0.121 | 0.022 | 0.091 | 0.121 |
| **SNN T2 λ.3 (chosen)** | 0.212 | 0.238 | 0.126 | 0.077 | 0.119 | 0.015 | 0.106 | 0.122 |
| SNN T1 λ.1 | 0.213 | 0.283 | 0.127 | 0.084 | 0.141 | 0.049 | 0.128 | 0.172 |
| CPG + SNN T3 λ.3 | 0.179 | 0.214 | 0.121 | 0.094 | 0.114 | 0.016 | 0.111 | 0.110 |

* The spiking walkers lose most at the speed extremes (slow fwd 0.3, fast 1.0) and walking
  backward.
* They step in place under "stop" (0.015–0.05 m/s drift, ~0.5 Hz steps), where the teacher
  stands perfectly still.
* Where the CPG walkers fall: fwd 1.0 accounts for 17 of 24 (T2) and 6 of 20 (T3) falls; the
  rest are lateral right and diagonal, plus one seed of T3 at fwd 0.3.

**Walking verified by video** (`figures/ho_fwd0.6.gif`, `ho_back0.5.gif`, `ho_yawL.gif`:
teacher | t2c_sp seed 0 | CPG T3 seed 0 on held-out episodes; strips `*_strip.png` checked
frame by frame). All three stand at 0.30–0.31 m with the legs under the body. The leg
configurations change from frame to frame, every foot touches down at 1.3–3.5 Hz, and there
is no crouch or shuffle.

![fwd 0.6](figures/ho_fwd0.6.gif)
![back 0.5](figures/ho_back0.5.gif)

**Energy reading.**
* In Isaac (L8/L-A) only sparse T = 1 (79 nJ) or no-CPG T2 λ0.3 (80 nJ) beat the int8 MLP. Here
  the same recipe fires much more sparsely: hidden 3.2 %, encoder 1.7 %, 5.2k SynOps, against
  15.6 % / 3.9 % / 17.2k in L-A. So T2 λ0.3 costs 26 nJ, and even the dense T2 λ.015 arm costs
  only 177 nJ.
* Possible reasons (not tested): longer training on a larger union (40 epochs, 2.6 M states),
  from scratch rather than warm-started from a dense parent, and a different teacher.
* L8's warning still applies: compute is 26 nJ × 50 Hz ≈ 1.3 µW, against ~120 W of joint
  power. CoT is the robot-level number.

## 5. Phase 2 — the chosen walker `t2c_sp` under hardware transforms and body shifts

### 5a. Fixed point (pre-registered; held-out, paired with float by seed × episode)
| variant | falls | Δ falls pts (95 % CI) [TOST ±5] | planar err | Δ planar err (95 % CI) [TOST ±0.03] | E int8 nJ | Holm p (falls) |
|---|---|---|---|---|---|---|
| float | 0/420 | – | 0.129 | – | 26.3 | – |
| q8 | 1/420 | +0.2 [+0.0, +1.4] ≡ | 0.129 | +0.000 [-0.002, +0.003] ≡ | 26.4 | 1 |
| q6 | 2/420 | +0.5 [+0.0, +1.7] ≡ | 0.150 | +0.021 [+0.014, +0.027] ≡ | 26.7 | 1 |
| q4 | 92/420 | +21.9 [+5.7, +37.9] | 0.401 | +0.267 [+0.218, +0.327] | 25.1 | 0 |
| q8pc | 1/420 | +0.2 [+0.0, +1.4] ≡ | 0.133 | +0.004 [+0.001, +0.009] ≡ | 26.3 | 1 |
| q4pc | 7/420 | +1.7 [+0.2, +3.6] ≡ | 0.182 | +0.054 [+0.039, +0.069] | 27.3 | 0.066 |
| q8+s16 | 0/420 | +0.0 [+0.0, +0.0] ≡ | 0.130 | +0.001 [-0.002, +0.003] ≡ | 26.4 | 1 |

## MLP baselines at int-b weights (closed loop)

| policy | variant | falls | Δ falls pts | planar err | Δ planar err |
|---|---|---|---|---|---|
| teacher | float | 0/140 | – | 0.083 | – |
| teacher | q8 | 0/140 | +0.0 [+0.0, +0.0] ≡ | 0.083 | -0.001 [-0.001, +0.000] ≡ |
| teacher | q4 | 1/140 | +0.7 [+0.0, +2.1] ≡ | 0.098 | +0.014 [+0.010, +0.019] ≡ |
| mlp | float | 0/420 | – | 0.082 | – |
| mlp | q8 | 0/420 | +0.0 [+0.0, +0.0] ≡ | 0.083 | +0.001 [-0.003, +0.004] ≡ |
| mlp | q4 | 104/420 | +24.8 [+4.0, +58.6] | 0.270 | +0.194 [+0.100, +0.287] |

* int8 behaves as in F1: TOST-equivalent on falls and tracking.
* The walker's energy barely changes under quantisation (the spike rates stay put).
* int4 per tensor fails for **both** the spiking walker (+21.9 pts) and the MLP student
  (+24.8 pts). The big teacher survives int4 (+0.7 pts).

### 5b. Memristive programming (pre-registered grid; frozen devices, every synaptic layer)
| device | falls | Δ falls pts (95 % CI) | planar err | Δ planar err (95 % CI) | Holm p (falls) |
|---|---|---|---|---|---|
| float | 0/420 | – | 0.129 | – | – |
| L64 | 2/840 | +0.2 [+0.0, +1.1] | 0.138 | +0.009 [-0.002, +0.021] | 1 |
| L16 | 580/840 | +69.0 [+55.2, +81.0] | 0.285 | +0.162 [+0.127, +0.218] | 0 |
| L8 | 676/840 | +80.5 [+71.4, +88.3] | 0.425 | +0.295 [+0.249, +0.361] | 0 |
| L16 s2 | 548/840 | +65.2 [+43.2, +86.5] | 0.382 | +0.255 [+0.189, +0.313] | 0 |
| L16 s2 d5 | 543/840 | +64.6 [+42.1, +86.3] | 0.382 | +0.256 [+0.188, +0.314] | 0 |
| L16 nl2 s2 d5 | 543/840 | +64.6 [+42.1, +86.3] | 0.382 | +0.256 [+0.188, +0.314] | 0 |
| L8 nl3 s5 d5 | 635/840 | +75.6 [+50.5, +96.0] | 0.469 | +0.338 [+0.228, +0.387] | 0 |
| L16 s2 d5 r1 | 529/840 | +63.0 [+40.8, +84.8] | 0.389 | +0.261 [+0.201, +0.322] | 0 |

**Exploratory follow-up** (`results/phase2/device_explore_zero_level.json`, chosen after
seeing 5b). Hypothesis: the even level count has no level at 0, so every small weight becomes
±Wr/(L−1). Falls / 840:
* L15: 94 (≈ int4 per tensor, which has the same levels: 92/420 × 2);
* L17 (has a zero level): 129;
* L17 s2 d5: 342;
* L9: 0 falls, but the walker **stands still** (planar error 0.39 m/s, displacement < 0.1 m on
  fwd 0.6).

So the zero-level hypothesis is **refuted**. Below ~64 levels the sparse walker's closed loop
reacts chaotically to which weights round where (per-seed falls range 7–83 / 140 at the same L).
Instances 0 and 1 are identical when there is no write noise or d2d (deterministic programming),
as expected.

![levels vs falls](figures/fig_levels_vs_falls.png)

### 5c. L-B: body shifts × threshold homeostasis (pre-registered; held-out, shift from step 0)

Severities by the pre-registered screening rule (mildest step with ≥ 20 % frozen falls):
* weak rear-left leg: kp, kd and torque × 0.6;
* payload: 7 kg at +0.10 m;
* friction: μ 0.35, after the bug fix (the original friction family was void, §8).

Teacher falls under the same shifts (held-out): 0/140, 14/140 and 16/140.

| shift | Frozen falls | ThreshAdapt falls | gated falls | Δ falls ta − Frozen (95 % CI) | Holm p | Δ falls tag − Frozen | Holm p | Δ planar ta | Δ planar tag |
|---|---|---|---|---|---|---|---|---|---|
| none | 0/420 | 0/420 | 0/420 | +0.0 [+0.0, +0.0] ≡ | – | +0.0 ≡ | – | +0.074 [+0.061, +0.087] | +0.074 [+0.061, +0.087] |
| weak leg RL × 0.6 | 139/420 | 242/420 | 242/420 | **+24.5 [+17.1, +32.9]** | < 1e-3 | +24.5 [+17.1, +32.6] | < 1e-3 | +0.136 | +0.139 |
| payload 7 kg | 108/420 | 83/420 | 82/420 | −6.0 [−13.3, +1.0] | 0.23 | −6.2 [−13.6, +0.7] | 0.23 | +0.052 | +0.052 |
| friction 0.35 (fixed) | 104/420 | 99/420 | 101/420 | −1.2 [−11.4, +9.0] | 1 | −0.7 [−11.4, +9.8] | 1 | +0.048 | +0.048 |

* **ThreshAdapt hurts under the weak leg.** It is the walker analogue of S4's steer_bias
  finding: homeostasis normalises the sustained compensating drive.
* It is not significant under payload or friction.
* It costs tracking everywhere (+0.05 to +0.07 m/s), including with no shift, where it is
  not TOST-equivalent at ±0.03.
* The gate was closed on 0–1.6 % of steps, so gated ≡ ungated. The L/R mirror asymmetry of
  the joint targets stays inside its clean range under a weak rear leg; the compensation must
  be elsewhere (e.g. fore-aft or within-leg). **D30's caveat 2 is confirmed:** the gate signal
  was tailored to steer_bias and does not transfer to this held-out harmful shift.
* Raw data: `results/phase2/lb_eval*.json`, `results/phase2_lb_final.json`.

## 6. L-C demo (exploratory)

`scripts/l9_lc_demo.py`:
* Unchanged: the frozen SNN v2 navigator (net 0) and the D3 arena (`p2_shifts.make_env('none')`).
* Swapped: only the walker policy object on the env instance.
* Episodes: 20, env seeds 77000–77019.

Result: **stock MLP walker 17/20 reached, 3 collisions, 0 falls; spiking walker `t2c_sp_s0`
16/20 reached, 3 collisions, 1 fall.** The sample is too small for any claim. GIF:
`figures/lc_demo_t2c_sp_s0.gif` (frames checked: it avoids obstacles and reaches the green goal).

![L-C](figures/lc_demo_t2c_sp_s0.gif)

## 7. L7-style PPO fine-tune (exploratory, small scale)

`scripts/l9_ppo.py`, a CPU-feasible version of L8 §6(a):
* **Actor:** the distilled `t2c_sp` (carried state) with a learned Gaussian log-std (init 0.1).
* **Critic:** an asymmetric MLP on privileged state (obs, trunk height, up-vector, foot
  contacts, world velocity).
* **Loss:** PPO clip 0.2, plus BC to the teacher at the visited states with a coefficient
  decaying 1 → 0, plus the arm's firing penalties.
* **Reward:** the Playground joystick terms.
* **Scale:** 300 iterations × 128 envs × 48 steps (1.8 M samples), lr 3e-5, ~40 min per seed.
  Rollouts in NumPy; the update replays each chunk in torch from the exported carried state.
* Seeds 0–2, then the held-out set.
* **Exploratory:** the settings were chosen after one smoke test (lr lowered from 1e-4 after
  the within-iteration ratio drift).

| PPO − distilled `t2c_sp` (paired, 3 seeds × 140 held-out episodes) | Δ (95 % CI) |
|---|---|
| falls | +0.7 pts [+0.0, +2.1] (3/420 vs 0/420) |
| planar error | −0.008 m/s [−0.015, −0.000] |
| yaw error | −0.006 rad/s [−0.010, −0.002] |
| CoT (translational) | **−0.106 [−0.137, −0.078]** (now ≈ teacher: −0.016 [−0.060, +0.017]) |
| action jitter | −0.003 [−0.005, −0.001] |
| int8 energy | 28.6 nJ (28.3–29.0) vs 26.3 |

**Reading.**
* At this small scale PPO + decaying BC does what L7 promised for CoT: it brings the spiking
  gait's CoT down to the teacher's.
* It trims tracking error by about 6 % of the gap, costs ~2 nJ and adds 3 falls in 420 (in
  2 seeds).
* It did not degrade the gait (L4's failure mode). Video check: `figures/ppo_fwd1.0.gif`,
  upright, all four feet at 3.5–4 Hz.
* Not a confirmatory result. The next step would be a pre-registered run with more iterations
  and a fall penalty, judged on the held-out set.

![ppo](figures/ppo_fwd1.0.gif)

## 8. Errata, deviations and caveats

* **Erratum (friction shift; debug-log `docs/debug-log/2026-11-28_l9-friction-shift-inert.md`).**
  * The original friction family was a no-op: feet and floor both have contact priority 1, so
    MuJoCo used max(floor, 0.8).
  * Fixed additively: floor priority 2 only when a friction shift is requested.
  * Re-screened and re-evaluated with the pre-registered rule unchanged.
  * The pre-registration's "floor μ 0.6" should read "contact friction 0.8". Nominal physics
    were never affected.
* **Code change after the pre-registration.** `mujoco_walker.apply_shift` changed (the fix
  above), so its sha256 no longer matches `code_sha256` in `preregistration.json`. No other
  pre-registered file changed.
  * `scripts/l9_ppo.py`, `l9_lc_demo.py`, `l9_render.py`, `l9_figures.py`, `l9_analysis.py`,
    `l9_phase2*.{sh,py}` and `l9_prereg.py` are analysis/exploratory scripts, written or
    edited after the freeze.
  * `l9_analysis.py` and `l9_phase2_analysis.py` implement the pre-registered tests as written.
* **Seeds.** 3 training seeds per arm. The hierarchical bootstrap resamples seeds, so the
  CIs carry seed variability, but with 3 seeds that part is coarse. Per-seed values are always
  listed.
* **Determinism.** MuJoCo + NumPy are deterministic per batch, so re-runs reproduce exactly.
  Episodes differ only through their reset seeds.
* **Scope of the protocol.** Flat ground, no pushes in the evaluation (training had pushes),
  noise-free observations, 20 s episodes.
* **CoT is MuJoCo-specific.** The XML joint damping (2 N m s/rad) absorbs most actuator power,
  so mechanical CoT is ~2, against ~0.15 in Isaac. Compare CoT only within this README.
* **Energy is analytical** (45 nm + SRAM model, E1-v2), not measured. int8 closed loop is
  verified here (§5a).
* **Pilot data are part of the training union.** The DAgger states came from a T2 pilot and a
  CPG pilot. That favours neither final arm family over the other more than L-A's design did.
  Every final arm also had one round on its own states.
* **The CPG arms got the same recipe**, not a CPG-tuned one. L-A needed 5 DAgger rounds; here
  the CPG arms had 3 pilot rounds plus 1 own round.
* **L-B gate** (D30 analogue): the calibration (lo = clean 95th percentile, hi = 2 lo) was
  pre-registered without screening. A different efference signal might behave differently.
* **Only the frozen device was tested.** No on-chip learning on the devices.

## 9. Proposed decision entry (for `docs/references/sota_decisions.md`; not edited here)

**D31 (PROPOSED). Locomotion layer for the neuromorphic stack: the MuJoCo-distilled spiking
walker `t2c_sp` (PopSAN T = 2, carried state, λ = 0.3 hidden + encoder), int8 weights.**
* **Context.**
  * All earlier spiking walkers lived in Isaac Lab (not installable on PC 2).
  * The navigator runs in MuJoCo on the Playground MLP walker.
* **Options.**
  * (a) Keep the MLP walker.
  * (b) L8 T2 dense.
  * (c) Sparse T2 λ0.3.
  * (d) Sparse T1.
  * (e) CPG + SNN residual.
* **Choice: (c).**
  * Picked by the pre-registered selection rule.
  * Held-out: 0/420 falls; 26 nJ/step at int8 (4.8× below the int8 MLP, 43× below the teacher).
  * int8 TOST-equivalent to float.
* **Trade-offs.**
  * Tracking +0.046 m/s vs the teacher (not equivalent at ±0.05).
  * The CPG variant gives a ~15 % cheaper gait (CoT) but more falls at speed.
* **Hardware constraint.** Weights need ≥ 64 levels (int6/int8 or ≥ 6-bit devices); 16-level
  memristors are not usable.
* **Do not use threshold homeostasis on the walker.**
  * ThreshAdapt raises falls under a weak leg by +24.5 pts.
  * The efference gate does not trigger under that shift.
* **Fallback.** The MLP walker (or the MLP student, which is ≡ the teacher at 127 nJ).

## 10. Proposed ROADMAP row (not edited here)

| L9 | Spiking walker in MuJoCo (navigator's simulator), DAgger from the Playground teacher; fixed point, memristive programming, L-B homeostasis | walks the held-out command set, pre-registered | **done** (`archive/L9_mujoco_spiking_walker`): T2 + carry λ0.3 0/420 held-out falls, 26 nJ (4.8× < int8 MLP); int8 ≡ float, int4 and ≤ 17-level devices break it; ThreshAdapt +24.5 pts falls under a weak leg (gate inert); CPG lowers CoT, more falls; L-C demo 16/20 |

## 11. Reproduce

```bash
cd thesis; export OMP_NUM_THREADS=1; PY=.venv/bin/python
# data + pilots
for k in 0 1 2; do $PY scripts/l9_collect.py --out data/l9_data/teacher_$k.npz --seed $((10000000+k)); done
$PY scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.015 --seed 99 --data data/l9_data/teacher_{0,1,2}.npz(comma-sep) --epochs 20 --out data/l9_ckpt/pilot_t2c_r0.pt
bash scripts/l9_dagger_pilot.sh pilot_t2c 1 4 --kind snn --T 2 --carry --lam 0.015
$PY scripts/l9_cpg_labels.py fit data/l9_data/teacher_0.npz,data/l9_data/teacher_1.npz,data/l9_data/teacher_2.npz
$PY scripts/l9_cpg_labels.py label data/l9_data/teacher_*.npz data/l9_data/dagger_pilot_t2c_r*.npz
$PY scripts/l9_distill.py --kind cpg_snn --label-key label17 --T 3 --carry --lam 0.015 --seed 99 --data <cpglab teacher files> --epochs 20 --out data/l9_ckpt/pilot_cpg_r0.pt
bash scripts/l9_dagger_cpg.sh pilot_cpg 1 3 --kind cpg_snn --T 3 --carry --lam 0.015
$PY scripts/l9_prereg.py                                     # refuses to overwrite
# final arms (pre-registered recipe), 3 in parallel
cat archive/L9_mujoco_spiking_walker/logs/final/queue.txt | xargs -P 3 -L 1 bash scripts/l9_final_train.sh
# selection -> choice, held-out -> phase 1
$PY scripts/l9_walktest.py --set selection --spec teacher=teacher --spec <arm>_s<k>=data/l9_final/<arm>_s<k>.pt ... --workers 3 --out .../results/selection/walk_sel_final.json
$PY scripts/l9_analysis.py select archive/L9_mujoco_spiking_walker/results/selection/walk_sel_final.json
$PY scripts/l9_walktest.py --set heldout --spec teacher=teacher --out .../results/heldout/walk_ho_teacher.json
$PY scripts/l9_walktest.py --set heldout --spec <arm>_s<k>=... --workers 3 --out .../results/heldout/walk_ho_final.json
$PY scripts/l9_analysis.py phase1 .../walk_ho_final.json .../walk_ho_teacher.json
# phase 2
for st in fixed device calib lb_screen; do bash scripts/l9_phase2.sh $st; done
$PY scripts/l9_phase2_analysis.py fixed; $PY scripts/l9_phase2_analysis.py device; $PY scripts/l9_phase2_analysis.py lbsev
bash scripts/l9_phase2.sh lb_eval; $PY scripts/l9_phase2_analysis.py lb   # + friction re-run, see logs / §5c
# exploratory
$PY scripts/l9_ppo.py --init data/l9_final/t2c_sp_s0.pt --iters 300 --lr 3e-5 --out data/l9_ppo/t2c_sp_s0_ppo.pt
$PY scripts/l9_lc_demo.py --walker data/l9_final/t2c_sp_s0.pt --eps 20 --gif ... --out .../results/lc/lc_t2c_sp_s0.json
$PY scripts/l9_render.py --spec teacher=teacher --spec x=data/l9_final/t2c_sp_s0.pt --cmd=0.6,0,0 --seed 9000 --out ...
$PY scripts/l9_figures.py
```

## 12. Files

* **New code (additive; no shared module modified):**
  * `src/nmc/locomotion/`: `mujoco_walker.py` (harness, shifts, metrics), `np_popsan.py`
    (NumPy deploy SNN / MLP), `mujoco_cpg.py` (CPG re-indexed + NumPy CPG-residual),
    `l9_io.py`, `l9_protocol.py`.
  * `scripts/`:
    * data and training: `l9_collect.py`, `l9_distill.py`, `l9_parity.py`, `l9_cpg_labels.py`,
      `l9_dagger_pilot.sh`, `l9_dagger_cpg.sh`, `l9_final_train.sh`, `l9_prereg.py`;
    * evaluation and analysis: `l9_walktest.py`, `l9_summ.py`, `l9_energy.py`, `l9_stats.py`,
      `l9_analysis.py`;
    * phase 2: `l9_variants.py`, `l9_calib.py`, `l9_phase2.sh`, `l9_phase2_analysis.py`;
    * exploratory and output: `l9_ppo.py`, `l9_lc_demo.py`, `l9_render.py`, `l9_figures.py`.
  * `docs/debug-log/2026-11-28_l9-friction-shift-inert.md`.
* **This folder:**
  * locks: `preregistration.json/.sha256`, `phase2_choice.json/.sha256`,
    `lb_severity*.json/.sha256`;
  * `results/` (all walk-test JSONs per episode, `phase1.md/json`, `phase2_*.md/json`,
    `selection_table.md`, `cpg_fit.json`, `pilot/`, `lc/`);
  * `figures/` (GIFs < 400 KB + frame strips, PNG charts);
  * `logs/` (collection, training, walk tests, phase 2, PPO).
* **Data (gitignored):** `data/l9_data/` (teacher, DAgger and CPG-label files, `cpg.pt`),
  `data/l9_ckpt/` (pilots, tests), `data/l9_final/` (18 final checkpoints + stages A/B, own
  rounds, ThreshAdapt calibration), `data/l9_ppo/`.
