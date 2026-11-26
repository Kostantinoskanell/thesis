# L-A — CPG + spiking residual walker (R4, hypothesis HL)

_2026-11-26 · R4 experiment L-A · Isaac Lab closed loop (WSL GPU), E1-v2 energy accounting_

![compute energy vs CoT and falls](fig_energy_cot.png)

## TL;DR — HL is not supported as stated (one training seed per arm)

**What the CPG + spiking residual walker achieves.**
* It walks. CPG + spiking residual, T = 3 with carried state, λ = 0.3, passes all 17 episodes
  of the 5-command set, verified by video and by per-leg stepping and translation (§4.4).
* At that operating point it costs **152.9 nJ per control step: 1.20× MORE than the int8 MLP**
  (127.4 nJ, ratio 0.83×).
* The only CPG arm under the MLP at T ≥ 2 is T = 2, λ = 0.3: 115.1 nJ (1.11× cheaper). It
  falls in 3 of 17 episodes (fwd 0.5 once, arc twice), so it fails "walks 5/5".

**The no-CPG control on the same data beats the MLP on energy.**
* This control is the unchanged L8 recipe, retrained on the same teacher-labelled states.
  It reaches break-even without any CPG:
  * T = 2, λ = 0.3: **80.0 nJ (1.59× cheaper), 0/17 falls**;
  * T = 3, λ = 0.3: **112.0 nJ (1.14×), 0/17 falls**.
* So HL(i)'s outcome (a spiking walker at T ≥ 2 that beats the int8 MLP and walks the whole
  command set) is reached here for the first time. **The CPG is not what gets it there.**
* What gets it there: broader DAgger data (5 rounds, broad command mixture, pushes) plus the
  stronger λ = 0.3 sparsity penalty.

**At matched λ the CPG version costs more.**
* The CPG version is never sparser enough to compensate for its larger encoder and output
  layers (500 × 128 encoder, 170 outputs vs 480 and 120). The phase inputs fire constantly.
  * λ = 0.3, T = 3: encoder 6.3% vs 3.8%, 31.5k vs 24.1k SynOps.
  * λ = 0.3, T = 2: 23.6k vs 17.2k SynOps.
* Offline, the CPG and no-CPG students reproduce the teacher's joint targets equally well
  (MSE 0.061 vs 0.060 at T = 3, λ = 0.3; §4.3).
* The fitted rhythm explains 65% of the teacher's action variance. The remaining 35% (feedback
  corrections) is exactly the part that demands precision. The CPG therefore does **not**
  lower the precision demand that forces dense firing.

**HL(ii), CoT: partly supported.** At matched sparsity the CPG gives a smoother, cheaper gait
than the no-CPG student, but it is still not as cheap as the MLP.

| | MLP | CPG + SNN T3 λ0.3 | CPG + SNN T2 λ0.3 | no-CPG T2 λ0.3 | no-CPG T2 λ0.1 |
|---|---|---|---|---|---|
| L8 single-env forward test: CoT | **0.154** | **0.179** | 0.186 | 0.236 | 0.219 |
| batched fwd 0.5, 5 replicates: CoT | 0.169 / 0.186 (anchor) | 0.211 | 0.220 | 0.274 | 0.222 |
| action jitter (batched) | 0.162 | 0.206 | 0.229 | 0.266 | 0.252 |

Only the T = 3, λ = 0.3 CPG walker meets **CoT ≤ 0.18**, and only on the L8 single-env
protocol (0.179). In the batched test it is 0.211, against the MLP's 0.169–0.186.

**Verdict against the pre-registered L-A criteria.**

| criterion | CPG + SNN T3 λ0.3 | CPG + SNN T2 λ0.3 | (control) no-CPG T2 λ0.3 |
|---|---|---|---|
| walks 5/5 commands (all 17 episodes) | yes | **no** (3 falls) | yes |
| compute energy < int8 MLP at T ≥ 2 | **no** (152.9 nJ) | yes (115.1) | yes (80.0) |
| CoT ≤ 0.18 | borderline (0.179 single-env; 0.211 batched) | **no** (0.186 / 0.220) | **no** (0.236 / 0.274) |

No arm meets all three.

**What the CPG did buy.**
* With the MLP residual it costs nothing in robustness: MLP + CPG walks 17/17 with tracking
  equal to or better than the teacher's.
* It gives a low-dimensional per-leg handle (α_l, df) for L-B.
* With the spiking residual it lowers gait cost (above).

**Design fixes needed along the way.**
* A pure open-loop oscillator desynchronises from the body under a spiking residual (the
  residual then fights the rhythm). **Sensory phase feedback** fixed it: falls dropped from
  5/17 to 1/17 for the same network.
* The CPG alone (no feedback, no residual) falls within 1.2–1.7 s on every command.

---

## 1. Question and pre-registered criteria

HL (R4 §2): a rhythm prior (CPG) plus a spiking residual policy makes the spiking walker
(i) sparse enough to beat the int8 MLP on compute energy at T ≥ 2, and (ii) not worse in
mechanical cost of transport. R4 §5 fixed the L-A criteria before running:
**walks 5/5 commands, compute energy < int8 MLP at T ≥ 2, CoT ≤ 0.18.**

## 2. Design (what was built, and the choices made)

### 2.1 The CPG prior (`src/nmc/locomotion/cpg.py`)
* **Rhythm.** One master phase φ and four leg oscillators locked in a trot (offsets FL 0, FR π,
  RL π, RR 0). φ advances at f0(c) + df, where f0(c) is a linear function of command features
  u(c) = [1, vx, vy, wz, |vx|, |vy|, |wz|], fitted to the teacher.
* **Nominal joint pattern (fitted to the MLP teacher's gait, not a parametric foot trajectory).**
  Each joint's target is a K = 3 Fourier series in its leg's phase. The coefficients are linear
  in u(c), a "descending drive" that reshapes the rhythm for forward, backward, lateral and
  turning gaits: 12 × 7 × 7 = 588 coefficients. Each leg has its own amplitude α_l:
  nominal_j = m_j(c) + α_leg(j) · o_j(φ_leg, c).
  Why a fitted pattern rather than foot trajectory + IK (CPG-RL style)? The target is to
  distil the existing teacher. A fitted pattern makes "teacher action − nominal" as small as
  the rhythm allows, and it needs no IK or kinematic calibration.
* **Fit** (`scripts/la_fit_cpg.py`). The teacher's gait phase is the Hilbert phase of the
  diagonal calf-angle difference calf(FL) + calf(RR) − calf(FR) − calf(RL) (band 1–4.5 Hz),
  and its frequency is the smoothed derivative of that phase. Waveform and f0 are then fitted
  by least squares on 230k teacher samples (`la_collect.py --mode teacher`: 256 envs ×
  900 steps, held commands from a broad mixture re-drawn every 300 steps, training task with
  observation noise and pushes).
* **Sensory phase feedback (added after the first closed-loop tests, §4.2).** Optionally the
  oscillator is entrained to the body's measured gait phase (Kuramoto-type coupling):
  φ̇ = 2π(f0 + df) + k_fb sin(φ_meas + 0.08 − φ), with k_fb = 4 rad/s.
  φ_meas = atan2(−ṡ/(2πf), s − s̄) is the causal, online version of the fitting phase. It is
  computed from the same calf signal s (joint positions and velocities are already in the
  observation), with s̄ a running mean. It costs about 60 int16 operations per step.

### 2.2 The residual policy (`src/nmc/locomotion/cpg_residual.py`)
* **Input (50):** the standard 48-d proprioceptive observation (standardised) + sin φ, cos φ.
* **Output (17):** 12 residual joint targets r, the frequency modulation df (Hz, ×0.5 scale),
  and 4 per-leg amplitudes α (1 + 0.5·out). The applied action is nominal(φ, c, α) + r.
* **Spiking net = the L8 recipe:** PopSAN (Tang et al. 2020), 10 Gaussian receptive fields per
  input → 500 IF encoder neurons, 3 × 128 current-based LIF, 170 output LIF (10 per output),
  learnable population decoder, membrane state carried between 50 Hz control steps (CRPI-style),
  rectangular surrogate, firing penalty λ on hidden activity (+ λ on encoder firing for the
  sparse arms, as in L8), truncated BPTT over 32-step windows (8 burn-in), CUDA-graph capture.
* **MLP + CPG control:** an ELU MLP 50-128-128-128-17 with the same inputs, outputs, CPG and
  data. It separates "CPG prior" from "spiking".

### 2.3 Training: distillation + DAgger (`scripts/la_distill.py`, `scripts/la_collect.py`)
* **Labels relative to the CPG** (`CPGLabeller`). On teacher data the CPG phase is the
  teacher's own Hilbert phase. On DAgger data it is the **student's actual CPG phase**:
  * df* = teacher phase velocity + (phase error to the teacher's projected phase) / (2π · 0.3 s)
    − f0(c). This is the frequency that re-locks the CPG to the gait the teacher would produce
    from this state. The teacher's phase comes from projecting its action onto the fitted
    pattern (64-point grid).
  * α* = running least-squares per-leg amplitude.
  * r* = a_teacher − nominal(φ, c, α*).
* **Rounds** (pure-student DAgger, 256 envs × 800 steps, held commands from the same mixture):
  * MLP lineage: r0 BC → r1 → r2.
  * SNN lineage (T = 3 + carry, from scratch): r0 BC → r1 (β = 0.3 teacher blend) → r2.
  * One more round collected with the feedback-CPG spiking student (`snnfb_r1`).
  * Final arms: warm-started and trained on the **same union** of all data
    (teacher BC + 5 DAgger rounds, 1.25M samples), 25 epochs.
* **No-CPG control on the same data** (`scripts/wsl_la_direct.sh`): the unchanged L8 script
  (`l8_distill_tshrink.py`, 48 → 12 joint targets) trained on the same teacher-labelled states,
  warm-started from the matching L8 walker. It separates "CPG" from "more / broader data".
* PPO fine-tuning was not attempted (see §6).

### 2.4 Evaluation (`scripts/la_walktest_multi.py`, `scripts/la_energy.py`)
* **Walk test.** The L8 protocol: Play task (no observation noise, no pushes), held command,
  20 s episodes, fall = termination before the time-out, path excludes the post-reset sample,
  mechanical CoT = mean positive joint power / (m g v).
  * **Batched:** every policy × command runs as its own env in **one** Isaac launch. Isaac
    filters collisions between envs, so the robots do not interact.
  * 17 envs per policy: fwd 0.5 × 5 (the forward test), and fwd 1.0, diag (0.3, 0.3),
    arc (0.5, yaw 0.6), back −0.4 × 3 each. Each env has its own random reset draw.
  * "Walks 5/5" here means **all replicates of all five commands survive**. This is stricter
    than L8's one episode per command.
* **Energy.** Exactly L8's E1-v2 accounting (int8 weights, int32 accumulate, int16 state,
  weights in one SRAM sized to the model, closed-loop hard spike rates; state in registers, or
  in SRAM). The code is generalised to the 500-wide encoder and 170-wide output. **Plus the
  CPG's own cost** (2.16 nJ per step, all coefficients recomputed every step, feedback
  included) for every CPG policy. It reproduces L8's numbers exactly on L8's spike rates
  (t2_carry 445.1, t3_carry 667.6, t1_carry_sp0.1 79.2 nJ). int8 MLP teacher = 127.4 nJ.

## 3. The CPG fit (`cpg_fit.json`)

* **Variance explained.** The rhythm (α = 1, no residual) explains **65%** of the teacher's
  action variance (per joint 0.39–0.86; calves best at 0.76–0.86, thighs worst at 0.39–0.59).
  With the fitted α* it is 67%; K = 5 harmonics gives only 66%.
* **Residual size.** Residual rms 0.37 vs 0.74 for the action around its mean (action units).
  Relative to the action's spread, the residual std is 42% for forward, 52% for lateral or
  turning, and 68% for backward.
* **Gait frequency.** Mean 2.0 ± 0.4 Hz. f0 at the five test commands: 1.90, 2.39, 1.92,
  1.88, 1.79 Hz.
* **Open-loop CPG alone** (`cpg_only`): falls in 58–87 steps (1.2–1.7 s) on every command.
  Without feedback the rhythm cannot balance, as expected.

## 4. Results

### 4.1 Final batched walk test (`walk_final.json`, `walk_direct03.json`; table `results_table.md`)

* 17 episodes per policy. "cmds" = commands where every replicate survived.
* Energy: E1-v2, int8, weights in SRAM, neuron state in registers (state in SRAM in brackets),
  CPG included.
* CoT and power: forward 0.5 m/s, mean over its surviving replicates.
* `mlp_anchor` is the teacher re-run in the second launch (λ = 0.3 controls). Its reset draws
  differ, hence 0.186 vs 0.169.

| policy | T | cmds | falls | fwd CoT | fwd power W | jitter | enc rate | hidden rate | SynOps | E nJ | int8-MLP / policy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP teacher | – | 5/5 | 0/17 | 0.169 | 13.1 | 0.162 | – | – | 40,448 MAC | 127.4 | 1.00× |
| CPG only (no net) | – | 0/5 | 17/17 | – | – | – | – | – | – | 2.2 | – |
| MLP + CPG, oscillator | – | 5/5 | 0/17 | 0.204 | 15.6 | 0.164 | – | – | – | 133.5 | 0.95× |
| MLP + CPG, feedback | – | 5/5 | 0/17 | 0.200 | 15.0 | 0.162 | – | – | – | 133.5 | 0.95× |
| CPG + SNN, oscillator, λ .015 | 3 | 4/5 | 1/17 | 0.249 | 19.1 | 0.238 | 12.7% | 49.3% | 102,143 | 480.7 (496.5) | 0.26× |
| CPG + SNN, fb, λ .015 | 3 | 2/5 | 5/17 | 0.273 | 20.9 | 0.243 | 12.8% | 49.2% | 102,904 | 484.2 (500.1) | 0.26× |
| CPG + SNN, fb, λ 0.1 | 3 | 3/5 | 4/17 | 0.286 | 20.6 | 0.241 | 8.9% | 31.0% | 68,626 | 325.1 (340.9) | 0.39× |
| **CPG + SNN, fb, λ 0.3** | **3** | **5/5** | **0/17** | **0.211** | 15.4 | 0.206 | 6.3% | 11.0% | 31,513 | **152.9** (168.7) | **0.83×** |
| CPG + SNN, fb, λ .015 | 2 | 4/5 | 2/17 | 0.238 | 18.4 | 0.220 | 12.9% | 52.3% | 69,677 | 329.0 (339.5) | 0.39× |
| CPG + SNN, fb, λ 0.1 | 2 | 5/5* | 0/17 | 0.232 | 17.4 | 0.233 | 9.0% | 27.8% | 42,211 | 201.5 (212.0) | 0.63× |
| **CPG + SNN, fb, λ 0.3** | **2** | **3/5** | **3/17** | 0.220 | 15.8 | 0.229 | 6.2% | 13.8% | 23,604 | **115.1** (125.6) | **1.11×** |
| CPG + SNN, fb, λ 0.1 | 1 | 2/5 | 4/17 | 0.224 | 17.1 | 0.276 | 9.4% | 25.2% | 21,664 | 105.0 (110.3) | 1.21× |
| CPG + SNN, fb, λ 0.3 | 1 | 3/5 | 4/17 | 0.247 | 17.7 | 0.260 | 6.4% | 15.0% | 12,743 | 63.6 (68.9) | 2.00× |
| no CPG, same data, λ .015 | 3 | 5/5 | 0/17 | 0.228 | 17.5 | 0.264 | 27.9% | 62.5% | 144,324 | 650.5 | 0.20× |
| no CPG, same data, λ .015 | 2 | 3/5 | 4/17 | 0.264 | 20.9 | 0.216 | 27.3% | 66.6% | 97,500 | 439.8 | 0.29× |
| no CPG, same data, λ 0.1 | 3 | 5/5 | 0/17 | 0.238 | 17.9 | 0.268 | 6.5% | 27.2% | 45,171 | 206.4 | 0.62× |
| no CPG, same data, λ 0.1 | 2 | 5/5 | 0/17 | 0.222 | 16.9 | 0.252 | 7.2% | 30.6% | 34,479 | 157.6 | 0.81× |
| **no CPG, same data, λ 0.3** | **3** | **5/5** | **0/17** | 0.240 | 17.9 | 0.241 | 3.8% | 14.1% | 24,102 | **112.0** (126.8) | **1.14×** |
| **no CPG, same data, λ 0.3** | **2** | **5/5** | **0/17** | 0.274 | 20.9 | 0.266 | 3.9% | 15.6% | 17,172 | **80.0** (89.9) | **1.59×** |
| no CPG, same data, λ 0.1 | 1 | 3/5 | 5/17 | 0.262 | 19.1 | 0.297 | 6.2% | 30.2% | 17,877 | 82.2 | 1.55× |
| L8 t3_carry | 3 | 4/5 | 3/17 | 0.238 | 18.1 | 0.219 | 30.5% | 62.6% | 149,203 | 672.4 | 0.19× |
| L8 t2_carry | 2 | 4/5 | 2/17 | 0.206 | 16.2 | 0.203 | 30.6% | 64.4% | 99,792 | 450.1 | 0.28× |
| L8 t1_carry | 1 | 4/5 | 3/17 | 0.292 | 22.1 | 0.261 | 30.4% | 56.9% | 49,658 | 224.6 | 0.57× |
| L8 t1_carry_sp0.1 | 1 | 1/5 | 8/17 | 0.239 | 18.8 | 0.288 | 7.5% | 31.8% | 19,796 | 90.8 | 1.40× |
| (MLP anchor, 2nd launch) | – | 5/5 | 0/17 | 0.186 | 14.5 | 0.162 | – | – | – | 127.4 | 1.00× |

\* CPG + SNN T = 2, λ = 0.1 survives every episode but does **not** walk backward. Its
backward replicates track at 0.17 m/s error (CoT 0.61), and the dumped episode covers 1.5 m in
16 s against the commanded 6.4 m. Counted as surviving, not as walking.

**Per-command detail** (planar velocity error in m/s, yaw-rate error in brackets, or the
falls), selected rows; all rows are in `results_table.md`:

| policy | fwd 0.5 (×5) | fwd 1.0 (×3) | diag (×3) | arc (×3) | back −0.4 (×3) |
|---|---|---|---|---|---|
| MLP | 0.06 (0.03) | 0.05 (0.05) | 0.07 (0.04) | 0.07 (0.05) | 0.05 (0.05) |
| MLP + CPG fb | 0.05 (0.05) | 0.05 (0.06) | 0.06 (0.04) | 0.06 (0.03) | 0.05 (0.05) |
| CPG + SNN T3 λ0.3 | 0.06 (0.09) | 0.07 (0.09) | 0.08 (0.12) | 0.07 (0.10) | 0.08 (0.11) |
| CPG + SNN T2 λ0.3 | 1/5 fell | 0.08 (0.12) | 0.07 (0.12) | 2/3 fell | 0.07 (0.13) |
| no CPG T2 λ0.3 | 0.07 (0.12) | 0.09 (0.13) | 0.07 (0.15) | 0.06 (0.13) | 0.06 (0.14) |
| L8 t2_carry | 0.07 (0.07) | 0.12 (0.10) | 0.08 (0.08) | 0.08 (0.20) | 2/3 fell |

**The batched test is harsher than L8's single-env test.** Every env draws its own reset
pose and velocity. The L8 walkers that passed L8's 5-command test fall here on backward
walking (t3_carry 3/3, t2_carry 2/3). Even the MLP's forward CoT varies between 0.15 and 0.23
across reset draws, so CoT comparisons must be made within one launch and averaged over
replicates. The single-env L8 protocol (`walk_l8protocol.json`) reproduces L8's MLP numbers
exactly (CoT 0.154, vx 0.523, path 10.46 m).

### 4.2 Why the sensory phase feedback was added (`walk_check2.json`)

* With a pure oscillator, the from-scratch spiking residual (T = 3, carry) fell in 4–5 of 7
  episodes. It fell with a large residual (|r| 0.7–0.9 vs 0.15–0.3 when walking): the CPG
  phase had drifted from the body, and the residual was fighting the rhythm.
* The MLP residual learns the df that keeps the lock. The spiking one, with noisier outputs,
  does not.
* Adding the Kuramoto feedback term to the same networks, with no retraining:
  * the from-scratch-lineage parent: 5/17 → **1/17** falls;
  * the network warm-started from the L8 T = 3 walker: 10/17 → 5/17;
  * MLP + CPG: unchanged (0/17).
* All final CPG + SNN arms use the feedback (k_fb = 4 rad/s), with one more DAgger round
  collected with the feedback student in the loop.

### 4.3 Why the CPG does not make the net sparser (`offline_action_error.json`)

**Offline reproduction of the teacher's joint targets.** MSE per joint in action units;
held-out env columns, carried state.

| | CPG nominal alone | CPG + SNN T3 λ.015 | CPG + SNN T3 λ0.3 | CPG + SNN T2 λ0.1 | CPG + SNN T2 λ0.3 | no CPG T3 λ.015 | no CPG T3 λ0.3 | no CPG T2 λ0.1 | no CPG T2 λ0.3 |
|---|---|---|---|---|---|---|---|---|---|
| teacher rollouts | 0.181 | 0.063 | 0.061 | 0.073 | 0.074 | 0.062 | 0.060 | 0.073 | 0.084 |
| DAgger (feedback student) states | 0.570 | 0.113 | 0.109 | 0.130 | 0.130 | 0.106 | 0.102 | 0.126 | 0.136 |

**Interpretation.**
* With or without the rhythm prior, the spiking net ends up at the same absolute accuracy on
  joint targets, and that accuracy is what walking needs.
* The prior removes the predictable, smooth part of the action. The SNN must still produce the
  unpredictable, fast part (the residual). That part has 35% of the variance but most of the
  precision demand.
* Firing is set by that precision demand and by λ, not by the size of the target.
* At low λ the CPG students *do* fire less: encoder 12.8% vs 27.9%, hidden 49% vs 63% at
  λ = 0.015. This is the "fewer spikes for the same task" effect HL predicted. It disappears
  once a strong penalty is applied, and then the CPG student's extra 20 encoder and 50 output
  neurons make it the more expensive one.

### 4.4 Walking verified by video (MuJoCo kinematic replay of the Isaac trajectories)

* `walk_fwd_0.gif` (fwd 0.5) and `walk_back_14.gif` (back −0.4): MLP teacher | CPG + SNN
  T3 λ0.3 | CPG + SNN T2 λ0.3, steps 300–412. Sizes 276 KB and 266 KB; stills `walk_*.png`.
* Checked across a 7-frame strip of each GIF: all three stand at 0.33–0.36 m with legs under
  the body, and the leg configurations cycle from frame to frame.
* Quantitatively, from the dumped trajectories (steps 200–1000):

![forward 0.5](walk_fwd_0.gif)
![backward -0.4](walk_back_14.gif)

| episode | calf step frequency, FL FR RL RR (Hz) | calf p-p amplitude (rad) | net displacement in 16 s (target) |
|---|---|---|---|
| MLP, fwd 0.5 | 2.0 4.0 2.0 2.0 | 0.35 0.30 0.46 0.34 | 8.4 m (8.0) |
| CPG + SNN T3 λ0.3, fwd 0.5 | 1.94 ×4 | 0.32 0.27 0.35 0.36 | 7.8 m |
| CPG + SNN T2 λ0.3, fwd 0.5 | 2.07 ×4 | 0.33 0.26 0.39 0.36 | 7.8 m |
| MLP, back −0.4 | 2.8 2.8 2.8 1.4 | 0.24 0.08 0.27 0.32 | 6.2 m (6.4) |
| CPG + SNN T3 λ0.3, back | 0.4 0.8 1.5 1.5 | 0.21 0.17 0.27 0.33 | 5.0 m |
| CPG + SNN T2 λ0.3, back | 1.6 0.8 1.6 1.6 | 0.22 0.14 0.28 0.29 | 5.6 m |
| CPG + SNN T2 λ0.1, back | 0.6 1.3 0.6 0.8 | 0.47 0.35 0.52 0.28 | **1.5 m** (survives, does not walk back) |

* Forward: all four legs step at the CPG frequency with full amplitude, and the robot covers
  the commanded distance.
* Backward: the CPG walkers translate at 78–88% of the commanded distance. The teacher's own
  FR calf barely moves backward (0.08 rad), a gait asymmetry the student inherits.
* The FR calf shows its dominant spectral peak at 2f in the MLP-teacher gait (two calf bends
  per stride). The CPG locks all legs to one frequency.

### 4.5 Training curves (val-MSE in the 17-d scaled label space; `data/la_*_train.json`)

* MLP + CPG: r0 0.031 (teacher data only) → r1 0.071 → r2 0.060 → final 0.064 (union).
* SNN T = 3 + carry:
  * from scratch r0 0.075 → r1 0.092 → r2 0.148 → r2b (union) 0.140;
  * L8 transplant 0.139;
  * final arms 0.134–0.146 (T = 1: 0.19–0.20).
* The SNN's error in the residual dimensions is 6–11× the MLP's on DAgger states (r2
  diagnostic). The df label is intrinsically noisy (the teacher-data df label variance is
  mostly unexplained by both nets).
* No-CPG control: val-MSE 0.097–0.120 on 12-d absolute targets (T = 1: 0.189).

## 5. Honest reading against HL

1. **HL(i), energy: not supported.**
   * The CPG prior did not make the spiking walker sparse enough to beat the int8 MLP at
     T ≥ 2 *while walking the full command set*.
   * Best robust CPG arm: 152.9 nJ (0.83×). The energy-positive CPG arm (115.1 nJ, T = 2)
     falls 3/17.
   * The matched no-CPG control is better on both axes (80.0 nJ and 0/17 at T = 2). The
     break-even result belongs to the data + penalty recipe, not to the rhythm prior.
   * This is a positive result for the thesis in its own right: **the project's first spiking Go2 walker at
     T ≥ 2 that beats the int8 MLP under memory-aware accounting and passes all 17 episodes of
     the command set**, `data/la_direct_t2_l0.3.pt`. It should be reported as such, with its
     CoT caveat (0.236 single-env, 0.274 batched vs the MLP's 0.154 / 0.169–0.186).
2. **HL(ii), CoT: partly supported.**
   * At matched sparsity the rhythm prior lowers jitter (0.21–0.23 vs 0.24–0.27) and CoT
     (0.179–0.186 vs 0.219–0.236 single-env).
   * It does not reach the MLP (0.154): every spiking walker still draws more joint power than
     the teacher (single-env: +17% for CPG + SNN T3 λ0.3, +46% for no-CPG T2 λ0.3).
   * There is an energy ↔ CoT trade-off between the two best spiking walkers:
     * CPG + SNN T3 λ0.3: 153 nJ, CoT 0.179 / 0.211;
     * no-CPG T2 λ0.3: 80 nJ, CoT 0.236 / 0.274.
   * L8's point stands: the robot-level cost of the jitter (~2–5 W) is ~10⁵× the compute
     saving (~50 nJ × 50 Hz ≈ 2.5 µW).
3. **What the CPG is good for.** It costs ~2 nJ and gives a low-dimensional, interpretable
   handle (per-leg α, df, feedback gain) at no robustness cost with an MLP residual. That
   handle is what L-B needs (weak-leg adaptation by modulating 4–5 numbers instead of
   weights). The L-A checkpoints already expose α_l as network outputs; for L-B these can be
   overridden or adapted online.
4. **Caveats.**
   * One training seed per arm. Differences of 0–3 falls out of 17 are probably within
     seed-to-seed noise (L8 saw seed-dependent robustness at T = 1).
   * CoT single-env numbers are one episode each (single-env Play episodes are near-exact
     replicates; L8's MLP gave identical numbers in all 3).
   * Flat ground, Play task (no noise or pushes) at test time; the training data had both.
   * Energy is analytical (45 nm + SRAM model); int8 deployment was not closed-loop verified.
   * The CPG and no-CPG students were not given equal DAgger: the five DAgger rounds were
     collected with CPG students in the loop. That favours the CPG arms, which makes the
     control's win more, not less, convincing.
   * The pure-oscillator vs feedback comparison is on networks trained before the feedback
     existed.

## 6. What was not done, and next steps

* **PPO fine-tune with BC regularisation.** Not attempted. The CPG + MLP residual already
  matches the teacher, and the spiking arms' limiting factor is precision, not exploration.
  An L7-style decaying-BC PPO stage on the no-CPG T2 λ0.3 walker (CoT is its weak point:
  reward joint power) is the most promising follow-up.
* **A cheaper CPG input path.** The two phase inputs feed 20 population neurons that fire
  constantly. Feeding sin/cos as a bias current (or dropping them, since the feedback CPG's
  phase is a function of the joint state already in the input) would remove the CPG arms'
  encoder overhead.
* Seeds 1–2 for the four headline arms (CPG T3/T2 λ0.3, no-CPG T3/T2 λ0.3) before any
  thesis claim.

## 7. Process notes (for the record)

* The first round-2 MLP DAgger collection crashed at Isaac start-up with a PhysX
  "CUDA illegal memory access" while two other Isaac jobs were starting. The chained training
  step then failed on the missing file and saved nothing. The retry collected
  `la_dagger_mlp_r2.npz` and trained `la_mlp_r2.pt` from r1 on bc + r1 + r2. Both attempts
  are visible in `dagger_mlp.log`.
* While preparing the no-CPG control data, a path bug overwrote the five DAgger files with
  their obs/act only. They were **re-collected with the same student checkpoints, settings
  and seeds** (`scripts/wsl_la_recollect.sh`). The termination counts reproduce exactly
  (71, 25, 169, 383, 131; `recollect.log`). The final arms were trained on the re-collected
  files. The r1/r2/r2b checkpoints were trained on the originals.
* Two training runs hit a transient "CUDA error: unknown error" under heavy GPU sharing and
  were re-run (direct T3 λ0.1, CPG T2 λ0.1).

## 8. Files

* Code (new; no existing defaults changed):
  * `src/nmc/locomotion/cpg.py` — CPG, fit, projection, sensory feedback.
  * `src/nmc/locomotion/cpg_residual.py` — policy wrapper, DAgger labeller.
  * `scripts/la_collect.py` — teacher and DAgger collection.
  * `scripts/la_fit_cpg.py` — CPG fit and BC labels.
  * `scripts/la_distill.py` — CPG-residual distillation; SNN or MLP, L8 transplant,
    feedback flags.
  * `scripts/la_walktest_multi.py` — batched walk test.
  * `scripts/la_walktest.py` — single-env L8 protocol.
  * `scripts/la_energy.py` — tables and E1-v2 energy incl. CPG cost.
  * `scripts/la_offline_error.py`, `scripts/la_figures.py`.
  * Launchers: `scripts/wsl_la*.sh`.
* Data (`data/`, not for git):
  * collections: `la_teacher.npz`, `la_bc.npz`, `la_cpg.pt`, `la_dagger_*.npz`,
    `la_direct_*.npz`;
  * lineage checkpoints: `la_mlp_r*.pt`, `la_snn_t3c_r*.pt`, `la_snnfb_r0.pt`;
  * final checkpoints: `la_fb_*.pt` (CPG arms), `la_final_mlp*.pt`, `la_direct_t*_l*.pt`
    (no-CPG controls);
  * trajectories: `la_traj/`.
* This folder:
  * results: `results_table.md`, `energy_walk_final.json`, `walk_final.json` (+ `.log`),
    `walk_direct03.json`, `walk_l8protocol.json` (+ `.log`), `walk_check1/2.json` and
    `walk_interim.json` (development checks), `cpg_fit.json`, `offline_action_error.json`;
  * logs: `train_*.log`, `dagger_*.log`, `sweep_*.log`, `recollect.log`;
  * figures: `fig_energy_cot.png`, `walk_fwd_0.gif`, `walk_back_14.gif` (+ stills).

## 9. Reproduce

```bash
# WSL isaac env (GPU); D=/mnt/c/Users/hapos/Desktop/thesis. CPG fit / energy / figures: Windows nmc env.
bash scripts/wsl_la.sh la_collect.py --mode teacher --num-envs 256 --steps 900 --hold 300 --out $D/data/la_teacher.npz
python scripts/la_fit_cpg.py
bash scripts/wsl_la_train_r0.sh
NAME=mlp KIND=mlp T=0 CARRY=0 ROUND=1 bash scripts/wsl_la_dagger.sh             # then ROUND=2
NAME=snn_t3c KIND=snn T=3 CARRY=1 ROUND=1 BETA=0.3 bash scripts/wsl_la_dagger.sh  # then ROUND=2 BETA=0
WHICH=B bash scripts/wsl_la_snn_v2.sh                                             # -> la_snn_t3c_r2b.pt
# feedback copies (cpg.fb_k = 4, fb_offset = 0.08): la_snn_t3c_r2b -> la_snnfb_r0.pt, la_final_mlp -> la_final_mlp_fb4.pt
bash scripts/wsl_la.sh la_collect.py --mode dagger --student $D/data/la_snnfb_r0.pt --T 3 --carry 1 --seed 201 --out $D/data/la_dagger_snnfb_r1.npz
TAG=fb PARENT=data/la_snnfb_r0.pt MLP_PARENT=data/la_final_mlp_fb4.pt EPOCHS=25 WINB=64 \
    ARMS="3:0.015 3:0.1 3:0.3 2:0.015 2:0.1 2:0.3 mlp 1:0.1 1:0.3" bash scripts/wsl_la_sweep.sh
bash scripts/wsl_la_direct.sh; ARMS="3:0.3:l8_t3_carry 2:0.3:l8_t2_carry" bash scripts/wsl_la_direct.sh
bash scripts/wsl_la_walk_all.sh; bash scripts/wsl_la_walk_l8protocol.sh
python scripts/la_energy.py archive/LA_cpg_residual/walk_final.json archive/LA_cpg_residual/walk_direct03.json
python scripts/la_offline_error.py; python scripts/la_figures.py chart
python scripts/la_figures.py walk mlp "MLP teacher" snncpg_fb_t3_l0.3 "CPG+SNN T3 l0.3" snncpg_fb_t2_l0.3 "CPG+SNN T2 l0.3"
```
