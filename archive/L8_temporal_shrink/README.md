# L8 — temporal shrinking of the spiking Go2 walker (T = 8 → 1, with and without carried membrane state)

_2026-11-25 · ROADMAP Phase C, item L8 · analytical energy + closed-loop Isaac Lab walk tests_

![energy and walking quality vs T](energy_quality_vs_T.gif)

## TL;DR

* **On the L4/L5 forward test (held vx = 0.5) the distilled walker keeps walking down to T = 2 with
  the membrane reset every control step, and down to T = 1 if the membrane state is carried between
  control steps** (CRPI-style, Xu et al. ICML 2026). At T = 1 with reset it falls (2/3) or
  belly-flops (the L4 crouch mode). At T = 1 with carry it walks 3/3 at 0.356 m, vx 0.532, in two
  training seeds.
* **The forward test alone is too easy.** On a 5-command test (forward 0.5 and 1.0, diagonal, arc,
  backward −0.4), only the T = 8 reset walker matches the MLP (0/5 falls). With reset, T = 5 and
  T = 4 each fall once, T = 3 survives but tracks 1.0 m/s and backward badly, and T = 2 falls 4/5.
  **With carry, T = 3 and T = 2 pass all five** with near-MLP tracking. T = 1 + carry falls in 1–2 of
  5 commands (mostly backward). So carry is the more robust way to shrink T, and the
  robust floor is **T = 2–3 with carry** (T = 1 + carry is borderline).
* **Under the L5 accounting (45 nm fp32 arithmetic only) shrinking T is a big win:** 314 nJ at T = 8 →
  91 nJ at T = 2 + carry (2.0× cheaper than the MLP's 186 nJ) → 46.5 nJ at T = 1 + carry (4.0×). A
  sparser T = 1 + carry walker (firing and encoder penalties λ = 0.1) walks 3/3 forward in both seeds
  at **17.8 nJ, 10.5× cheaper than the MLP**.
* **Under memory-aware int8 accounting (energy v2, E1) the picture flips for every T ≥ 2: the SNN is
  3–12× MORE expensive than an int8 MLP** (every SynOp fetches an int8 weight from a ~110 KB SRAM,
  4.4 pJ, and the 480-neuron population encoder makes the first layer 480 × 128). Only the sparse
  T = 1 + carry walker crosses break-even: **79 nJ vs 127 nJ for the int8 MLP (1.61×) and 119 nJ for
  the 1-bit QNN twin (1.50×)**, with neuron state in registers (1.51× with state in SRAM). On the
  command set it falls once in 5 (backward; seed 0) and 0 in 5 (seed 1).
* **Robot level:** every spiking gait draws more joint power than the MLP (13–18 W vs 11.8 W;
  mechanical CoT 0.18–0.22 vs 0.15). That gap is ~10⁵× larger than any compute saving.
* Side finding: **the L4/L5 "path ~20 m" figures are double-counted.** The trajectory dump includes
  the first post-reset sample, a ~10 m jump back to the spawn point. The real distance is ~10.5 m per
  20 s episode (vx 0.52 × 20 s). The walking verdicts in L4/L5 still stand; only the path numbers are
  wrong by 2×.

---

## 1. Audit: where locomotion stood before L8

**Best spiking walker (before L8).** `data/l4_sparse_t5_v3.pt` (energy-positive) and its dense parent
`data/l4_dagger_v3_spiking.pt` (T = 8).

| item | value |
|---|---|
| architecture | PopSAN (Tang et al. 2020), `src/nmc/locomotion/popsan_actor.py::PopSpikingActorNet` |
| input | 48-d proprioceptive obs (base lin/ang vel, gravity, command, 12 joint pos, 12 joint vel, last action), standardised (obs − μ)/(σ + 0.01) |
| encoding | population: 10 Gaussian receptive fields per obs dim (learnable μ, σ) → 480 deterministic soft-reset IF neurons driven by a constant current for T ticks |
| hidden | 3 × 128 current-based LIF (d_c 0.5, d_v 0.75, v_th 0.5, hard reset), rectangular surrogate (window 0.5) |
| output | 120 LIF (10 per action) → spike-rate × learnable decoder weights → 12 joint-position targets (no tanh) |
| synapses | 109,568 (480·128 + 2·128·128 + 128·120) + 120-weight decoder |
| T | 8 (dense walker), 5 (energy-positive walker) |
| teacher | rsl_rl MLP 48-128-128-128-12 ELU, trained with base-height reward (0.30 m target) + `feet_slide` −0.1: `/home/hapos/IsaacLab/logs/rsl_rl/unitree_go2_flat/2026-07-24_00-41-58/model_1199.pt` |
| training | BC on 128k teacher pairs (`l4_distill_data_v3.npz`) → DAgger 153.6k student-state/teacher-label pairs under held forward commands (`l4_dagger_data_v3.npz`) → warm-start retrain → firing-rate penalty + T = 5 (`l4_distill_spiking.py`) |
| walk test | Isaac Lab `Isaac-Velocity-Flat-Unitree-Go2-Play-v0`, 1 env, command held at vx = 0.5, 3 × 1000 steps (20 s); trajectory replayed kinematically on the MuJoCo Menagerie Go2 for video (Isaac's RTX renderer does not start on this WSL box) |
| metrics (L4/L5) | 3/3 × 1000 steps, 0 falls, height 0.338 m, vx 0.524 (err 0.044), path reported as 20.5 m (really 10.5 m, see TL;DR) |
| energy (L5, v1) | 181.0 nJ vs MLP 186.1 nJ (1.03× cheaper), hidden firing 48.3% |

Note on "closed loop in MuJoCo": the L4/L5 walk test runs closed loop in **Isaac Lab / PhysX**;
MuJoCo is only used for the kinematic replay video. L8 keeps exactly that setup so the numbers are
comparable. A MuJoCo-physics closed loop would need the joint-order/PD/actuator mapping checked first
(D2/D3 history), which is out of scope here.

**What failed.**
* **Direct spiking PPO (L3, D12/D14).** PopSAN actor + MLP critic in rsl_rl
  (`rsl_rl_spiking.py`). Plateau at reward ~8 that turned out to be a belly-flop (base 0.11 m, vx ≈ 0,
  L4). Anti-crouch shaping lifted it to 0.24 m but it then stood still, even with 4× velocity reward and
  more entropy. The spiking actor never *discovers* walking under PPO.
* **PPO fine-tune from the BC init** degraded the gait (vx error 0.036 → 0.29) and was abandoned.
* **L5's T = 4** (crouched-teacher lineage, λ = 0.05, 40 epochs) belly-flopped; the first upright T = 5
  retrain fell late in 2/3 episodes. T = 5 was declared the minimum walking T.
* **Energy margin.** 1.03× at fp32 arithmetic-only; never re-priced with memory (E1 did that only
  for the navigator).

**Open problems (before L8).** No RL-trained spiking walker (L7). Thin energy margin that had not
been
stress-tested with memory accounting. Walk test = one forward command, deterministic episodes (they
are near replicates: the MLP gives identical numbers in all three). Flat ground only. Residual RR-thigh
asymmetry inherited from the teacher. No sim-to-real.

## 2. Method

**Same data, same teacher, same recipe; only T (and the carry flag) change.**
`scripts/l8_distill_tshrink.py`: warm start from `data/l4_dagger_v3_spiking.pt`; BC on
`l4_distill_data_v3.npz + l4_dagger_data_v3.npz` (281.6k pairs); firing penalty λ = 0.015 on mean
hidden/output spike activity (the L5 "v2" value); Adam lr 5e-4; 60 epochs; seed 0. Validation holds out
the last 10% of the 256 parallel-env columns in both buffers (stricter than L4's random pair split, and
identical across modes).

* **Reset mode** (L4/L5 behaviour): every control step starts from zero membrane state. Shuffled
  pairs, batch 512, 496 steps/epoch.
* **Carry mode** (new, CRPI-style): encoder IF residual, synaptic current, membrane voltage and last
  spike of every layer are carried from one 50 Hz control step to the next (zeroed only at episode
  start). Implemented as `PopSpikingActorNet.step(obs, state)` + `carry_state` flag
  (`popsan_actor.py`; the old `forward()` path is unchanged when the flag is off). Training needs
  sequences: the collection buffers are step-major (verified: obs[t+1].last_action == act[t] for
  99.998% of rows), so they reshape to (steps, 256 envs, 48). Truncated BPTT over windows of 32
  control steps, the first 8 only warm the state (no loss); 32 windows/step, 231 steps/epoch (fewer
  optimiser steps than reset mode: ~768 vs 512 loss samples per step).
* **Sparse T = 1 carry** (follow-up after seeing the energy-v2 result): warm start from the T = 1
  carry walker, λ ∈ {0.1, 0.3} on hidden activity **plus** the same coefficient on encoder-population
  firing (`--enc-penalty`; the 480 × 128 input layer dominates SynOps), otherwise identical.
* The PopSAN step loop was captured in a CUDA graph for training. The WSL VM shares the CPU with
  the two 19-core jobs, so eager kernel launches cost ~150 ms per T = 8 step. The graph does the same
  maths in ~4–9 ms.

**Walk test** (`scripts/l8_walktest.py`, launched by `scripts/wsl_isaac_l8.sh`): the L4/L5 test, but
it evaluates many checkpoints per Isaac launch, records every episode, counts hard spikes per layer
*during the closed-loop rollout*, supports carry, and logs mechanical power for cost of transport.
Fall = terminated before the 1000-step timeout. Path excludes the post-reset sample. Plus a
**command-set test**: one episode each at (vx, vy, yaw) = (0.5, 0, 0), (1.0, 0, 0), (0.3, 0.3, 0),
(0.5, 0, 0.6), (−0.4, 0, 0).

**Energy** (`scripts/l8_energy.py`), from the closed-loop spike rates:
* *v1* = L5 method (fp32 arithmetic only: SynOps × 0.9 pJ + 480 encoder MUL + 120 decoder MAC; MLP
  40,448 MAC × 4.6 pJ = 186.1 nJ). Cross-check: on `l4_sparse_t5_v3.pt` the closed-loop rates give
  188.9 nJ vs L5's offline 181.0 nJ.
* *v2* = `src/nmc/eval/energy_v2.py` (E1): int8 weights, int32 accumulate, int16 state, weights in
  SRAM sized to the model, LIF state update 2 MUL + 3 ADD per neuron per tick. The walker's own
  encoder is added: Gaussian fields 480 × (3 MUL + 1 ADD) once per inference, plus 480 IF neurons ×
  3 ADD per tick. MLP priced by `mlp_energy()` at the same precision (127.4 nJ; ELU cost ignored, which
  favours the MLP). QNN twin = `qnn_twin_energy()` on the teacher topology with ⌈log2(T+1)⌉-bit
  activations (Yan et al. 2024).

## 3. Results — forward walk test (cmd vx = 0.5, 3 × 20 s)

Ratios are MLP / SNN (> 1 means the SNN is cheaper). E v2 = int8 + SRAM weights, neuron state in
registers. Height and vx are episode means; vx error is |vx − 0.5| over steps 200+. CoT is mechanical
(positive joint power / (m g v)).

| policy | T | carry | falls | height m | vx | vx err | path m | CoT | enc rate | hidden rate | SynOps | E v1 nJ | MLP/SNN v1 | E v2 nJ | MLP/SNN v2 | QNN twin/SNN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP teacher | – | – | 0/3 | 0.363 | 0.523 | 0.044 | 10.5 | 0.15 | – | – | 40,448 MAC | 186.1 | 1.00× | 127.4 | 1.00× | – |
| spiking | 8 | no | 0/3 | 0.361 | 0.542 | 0.056 | 10.8 | 0.18 | 29.7% | 54.1% | 346,534 | 314.2 | 0.59× | 1561 | 0.08× | 0.08× |
| spiking | 5 | no | 0/3 | 0.359 | 0.530 | 0.050 | 10.6 | 0.18 | 29.6% | 56.3% | 221,552 | 201.7 | 0.92× | 998 | 0.13× | 0.12× |
| spiking | 4 | no | 0/3 | 0.360 | 0.489 | 0.037 | 9.8 | 0.18 | 29.6% | 56.7% | 176,164 | 160.9 | 1.16× | 794 | 0.16× | 0.15× |
| spiking | 3 | no | 0/3 | 0.363 | 0.504 | 0.037 | 10.1 | 0.19 | 27.0% | 58.6% | 128,138 | 117.7 | 1.58× | 578 | 0.22× | 0.21× |
| spiking | 2 | no | 0/3 | 0.358 | 0.535 | 0.065 | 10.7 | 0.22 | 20.1% | 58.1% | 76,778 | 71.4 | 2.60× | 347 | 0.37× | 0.35× |
| spiking | 1 | no | **2/3** | 0.279 | 0.262 | 0.309 | 3.0 | 0.45 | 4.4% | 38.3% | 20,598 | 20.9 | (8.9×) | 94 | (1.35×) | (1.26×) |
| spiking | 1 | **yes** | 0/3 | 0.356 | 0.532 | 0.054 | 10.7 | 0.21 | 30.3% | 56.3% | 49,062 | 46.5 | 4.00× | 222 | 0.57× | 0.54× |
| spiking | 2 | yes | 0/3 | 0.361 | 0.530 | 0.051 | 10.6 | 0.19 | 30.4% | 64.3% | 98,680 | 91.1 | 2.04× | 445 | 0.29× | 0.27× |
| spiking | 3 | yes | 0/3 | 0.360 | 0.520 | 0.044 | 10.4 | 0.19 | 30.3% | 62.7% | 148,137 | 135.7 | 1.37× | 668 | 0.19× | 0.18× |
| spiking | 5 | yes | **1/3** | 0.330 | 0.404 | 0.157 | 7.4 | 0.25 | 30.2% | 64.4% | 247,778 | 225.3 | 0.83× | 1116 | 0.11× | 0.11× |
| **sparse λ=0.1** | **1** | **yes** | **0/3** | **0.357** | **0.528** | **0.055** | **10.6** | **0.22** | **6.4%** | **28.8%** | **17,194** | **17.8** | **10.45×** | **79.2** | **1.61×** | **1.50×** |
| sparse λ=0.3 | 1 | yes | **2/3** | 0.307 | 0.419 | 0.255 | 5.6 | 0.27 | 4.0% | 18.6% | 10,056 | 11.4 | (16.4×) | 47 | (2.70×) | (2.52×) |
| *seed 1:* spiking | 1 | yes | 0/3 | 0.362 | 0.539 | 0.054 | 10.8 | 0.20 | 30.2% | 56.5% | 48,870 | 46.3 | 4.02× | 221 | 0.58× | 0.54× |
| *seed 1:* sparse λ=0.1 | 1 | yes | 0/3 | 0.356 | 0.572 | 0.089 | 11.5 | 0.22 | 6.4% | 28.8% | 17,248 | 17.9 | 10.42× | 79.4 | 1.60× | 1.50× |

Parenthesised ratios belong to policies that do not walk and are not claims. Offline val-MSE (same
held-out envs): reset T = 8 0.027, 5 0.037, 4 0.043, 3 0.055, 2 0.086, 1 0.138; carry T = 1 0.102, 2
0.063, 3 0.056, 5 0.040; sparse λ = 0.1 0.107, λ = 0.3 0.120. Raw data: `walktest.json`,
`energy_table.json`, per-episode logs `walktest_*.log`, training curves `data/l8_*_train.json`.

Walking videos (MuJoCo kinematic replay of the first forward-test episode, steps 200–360; stills `walk_reset_sweep.png`, `walk_carry.png`). Every walking policy stands at ~0.36 m with legs under the body and visible stepping/translation across frames. The T = 1 reset tile is the episode that falls at step 387, just after the clip ends:
![reset sweep](walk_reset_sweep.gif)
![carried state](walk_carry.gif)

## 4. Results — command-set test (5 held commands, one 20 s episode each)

Commands (vx, vy, yaw rate): fwd 0.5 = (0.5, 0, 0), fwd 1.0 = (1.0, 0, 0), diag = (0.3, 0.3, 0),
arc = (0.5, 0, 0.6), back = (−0.4, 0, 0). Cell = planar velocity error |v_xy − c_xy| (m/s) over
steps 200+ (yaw-rate error in brackets), or the step at which the robot fell. T = 1 with reset was not
run here (it already fails the forward test). Raw data: `cmdset_*.json`, `cmdset_*.log`.

| policy | fwd 0.5 | fwd 1.0 | diag 0.3/0.3 | arc 0.5 + yaw 0.6 | back -0.4 | falls | mean xy err (survived) |
|---|---|---|---|---|---|---|---|
| mlp (MLP) | 0.06 (yaw 0.03) | 0.05 (yaw 0.05) | 0.07 (yaw 0.04) | 0.07 (yaw 0.04) | 0.05 (yaw 0.05) | 0/5 | 0.059 |
| t8 | 0.07 (yaw 0.05) | 0.07 (yaw 0.07) | 0.09 (yaw 0.06) | 0.08 (yaw 0.07) | 0.07 (yaw 0.07) | 0/5 | 0.078 |
| t5 | 0.07 (yaw 0.06) | 0.20 (yaw 0.08) | 0.07 (yaw 0.07) | FELL @909 | 0.09 (yaw 0.08) | 1/5 | 0.105 |
| t4 | 0.05 (yaw 0.06) | 0.14 (yaw 0.10) | 0.07 (yaw 0.06) | 0.06 (yaw 0.24) | FELL @584 | 1/5 | 0.080 |
| t3 | 0.06 (yaw 0.06) | 0.42 (yaw 0.06) | 0.08 (yaw 0.07) | 0.06 (yaw 0.26) | 0.27 (yaw 0.12) | 0/5 | 0.177 |
| t2 | 0.08 (yaw 0.08) | FELL @911 | FELL @155 | FELL @111 | FELL @333 | 4/5 | 0.082 |
| t5_carry | 0.07 (yaw 0.07) | FELL @593 | 0.08 (yaw 0.07) | FELL @114 | 0.08 (yaw 0.08) | 2/5 | 0.076 |
| t3_carry | 0.06 (yaw 0.06) | 0.09 (yaw 0.08) | 0.07 (yaw 0.08) | 0.07 (yaw 0.21) | 0.08 (yaw 0.09) | 0/5 | 0.076 |
| t2_carry | 0.07 (yaw 0.07) | 0.25 (yaw 0.17) | 0.07 (yaw 0.07) | 0.08 (yaw 0.23) | 0.08 (yaw 0.10) | 0/5 | 0.109 |
| t1_carry | 0.07 (yaw 0.11) | 0.17 (yaw 0.12) | 0.08 (yaw 0.12) | 0.09 (yaw 0.19) | FELL @185 | 1/5 | 0.103 |
| t1_carry_s1 | 0.07 (yaw 0.10) | 0.18 (yaw 0.21) | FELL @320 | 0.08 (yaw 0.26) | FELL @291 | 2/5 | 0.108 |
| t1_carry_sp0.1 | 0.09 (yaw 0.15) | 0.19 (yaw 0.23) | 0.09 (yaw 0.12) | 0.16 (yaw 0.23) | FELL @366 | 1/5 | 0.131 |
| t1_carry_sp0.1_s1 | 0.11 (yaw 0.13) | 0.17 (yaw 0.18) | 0.09 (yaw 0.16) | 0.08 (yaw 0.34) | 0.11 (yaw 0.23) | 0/5 | 0.114 |
| t1_carry_sp0.3 | FELL @295 | 0.16 (yaw 0.23) | 0.17 (yaw 0.20) | FELL @801 | FELL @336 | 3/5 | 0.164 |

What it shows:
* **Only T = 8 (reset) matches the MLP on every command.** Every lower-T reset walker fails or
  degrades somewhere: T = 5 falls on the arc, T = 4 falls walking backward, T = 3 survives but tracks
  1.0 m/s at 0.42 error and backward at 0.27, and T = 2 falls in 4/5.
* **Carry makes low T robust.** T = 3 + carry and T = 2 + carry pass all five with errors close to the
  T = 8 walker. Compare T = 2 reset (4 falls) and T = 3 reset (0.42/0.27 errors). T = 5 + carry is the
  exception (2 falls; see interpretation 2).
* **T = 1 + carry is borderline.** Seed 0 falls backward. Seed 1 falls backward and on the diagonal.
  The sparse λ = 0.1 version falls backward in seed 0 and passes all five in seed 1. λ = 0.3 is too
  sparse (3/5 falls, plus 2/3 in the forward test).
* Yaw-rate tracking on the arc is the weakest axis for every low-T walker (0.19–0.34 vs MLP 0.04).
  The DAgger data held only small yaw commands (|yaw| ≤ 0.3), so this is covariate shift as much as
  coding resolution.

### 4b. Seed replicate (T = 1 + carry, training seed 1)
Same recipe, seed 1 for data order, window offsets and init of the run (`wsl_l8_seed1.sh`). Forward
test: 0/3 falls for both the dense (46.3 nJ v1) and the sparse λ = 0.1 walker (17.9 nJ v1, 79.4 nJ v2 =
1.60× vs int8 MLP). Energy and spike rates reproduce to < 1%. Command-set robustness differs by seed
(see the table above). The energy claim is solid; the robustness claim at T = 1 is not.

## 5. Interpretation (honest)

1. **The forward-test T floor moved from 5 to 2 (reset); the robust floor is T = 8 (reset) or T = 2–3
   (carry).** L5's "T = 4 breaks walking" came from the older, crouched-teacher lineage (λ = 0.05,
   40 epochs). With the v3 teacher, the DAgger data and a gentle λ = 0.015 for 60 epochs, the student
   walks forward at T = 4, 3 and 2, indistinguishable from the MLP. The command set shows that this was
   the easy case: the reset walkers lose robustness steadily as T shrinks (T = 2: 4/5 falls), and
   offline val-MSE (0.027 → 0.086) tracks that loss better than the forward test does. The thesis's
   recurring lesson applies with a twist: neither loss nor a single forward rollout is enough; test a
   command distribution. At T = 1 with reset the encoder can only fire neurons whose receptive-field
   current exceeds 0.99 in one tick (encoder rate collapses to 4.4%), so the input is near one-hot. The
   walker falls or reverts to the belly-flop (one episode: 0.188 m, vx 0.08 for 20 s).
2. **Carrying the membrane state is what makes small T work.** With carry, the IF encoder's residual
   and the LIF currents integrate across control steps, so the 50 Hz control loop itself acts as the
   time axis. This matches the CRPI argument that resetting throws away residual information and
   amplifies conversion error in closed loop. At T = 1 the encoder fires at 30% again and val-MSE drops
   0.138 → 0.102. At T = 2 (0.086 → 0.063) the carried walker passes the whole command set where the
   reset one falls 4/5. At T = 3 val-MSE is equal (0.055 vs 0.056), yet carry still removes the
   high-speed and backward degradation. **At T = 5, carry hurts** (1/3 forward falls, 2/5 command
   falls). Our reading is that carried state plus 5 inner ticks is a stiffer recurrent system, and the
   windowed-BPTT recipe (231 vs 496 optimiser steps per epoch) did not tune it as well. One seed, so
   that is a caution, not a law.
3. **Which energy number to believe.** The v1 numbers (arithmetic only) say T-shrinking alone gives
   4× (T = 1 + carry). The v2 numbers say that is an artefact. Once weight fetches are charged, a
   dense-firing PopSAN at any T ≥ 2 costs 3–12× an int8 MLP, because its 480-wide encoder triples
   the weight count (110k vs 41k) and each SynOp is a weight fetch with no reuse. **Only sparse firing
   at T = 1 crosses break-even** (0.16 SynOps per synapse per inference, near the low end of
   Dampfhoffer's 0.15–1.38 band). Hidden 29% and encoder 6.4% per tick are still far above Yan's ~5–7%
   rule of thumb. That the walker still breaks even says how much T = 1 buys.
4. **Robot-level energy.** Mechanical CoT is 0.15 for the MLP and 0.18–0.22 for the walking SNNs.
   Mean positive joint power is 11.8 W (MLP) vs 13.2–18.2 W (walking SNNs), i.e. 12–55% more for the
   same speed, plausibly the jitter of a coarse rate code (cf. the L4 per-leg jitter). **The
   controller's compute energy (≤ 1.6 µJ per step × 50 Hz ≈ 0.08 mW) is about 5 orders of magnitude
   below the motor power.** On a Go2, compute energy is a hardware/chip argument, not a battery-life
   argument, and a gait that costs 20% more joint power cancels any compute saving many times over.
   This belongs in the thesis next to every nJ number.
5. **Caveats.** One training seed per configuration except the T = 1 carry replicate (section 4b). One episode per command in the command set.
   Episodes are near-deterministic replicates (PhysX + 1 env; the MLP gives identical numbers in all 3).
   Flat ground, no pushes, no sensor noise (Play task). Energy is analytical (45 nm Horowitz + SRAM
   model), not measured. The int8 SNN and int8 MLP are not closed-loop verified at int8 (E1b did that
   only for the navigator). The QNN twin uses the teacher topology, not a 480-wide one.

## 6. Locomotion next steps

**(a) L7 — PPO fine-tune with decaying BC, asymmetric critic, scheduled surrogate slope (Van den
Berghe et al., NeurIPS 2025, arXiv:2510.24461).** Still the right next milestone, and L8 makes it
cheaper and better posed. (i) Start from a carried-state walker: T = 2 + carry (`data/l8_t2_carry.pt`)
for robustness, or the sparse T = 1 + carry (`data/l8_t1_carry_sp0.1.pt`) as the energy-positive
target. In both, RL's job is the command-set failures (backward, yaw), which DAgger on held forward
commands never covered. The rollouts are cheap, and the carried state is exactly the "membrane warm-up" that Van den Berghe found early crashes destroy. Their
fix (privileged guide + decaying BC) keeps the policy alive while the state warms. (ii) Asymmetric
critic: a plain MLP on privileged state (base height, contacts, friction), actor stays spiking. That
is what `rsl_rl_spiking.py` already does structurally. (iii) Anneal the surrogate window from wide
to narrow (our rect window is 0.5, fixed). (iv) Keep a BC/DAgger term with coefficient decaying from
1 to 0 so PPO cannot repeat the 0.036 → 0.29 degradation. The PPO graph must carry state across steps,
so use the recurrent rollout storage rsl_rl already has for LSTMs, with truncated BPTT as in
`l8_distill_tshrink.py`. Exit criterion unchanged: reward ≥ teacher, verified by video, no crouch.
Add one: backward walking passes (the current T = 1 failure).

**(b) CPG + residual spiking policy (Bellegarda & Ijspeert CPG-RL / AllGaits arXiv:2411.04787; Han &
Sengupta arXiv:2605.09595, 2026; Wang et al., Nat Commun 2026, plateau-neuron CPG).** Instead of 12
joint targets, the SNN outputs oscillator amplitude/frequency/phase offsets plus a small residual. This
directly attacks the two L8 weaknesses: the jittery, higher-CoT gait (a CPG produces smooth periodic
targets by construction) and the action-precision demand that forces dense firing (a handful of slowly
varying CPG parameters needs much less rate-code resolution than 12 joint angles at 50 Hz). Han &
Sengupta show the CPG + residual structure trains with a neuromorphic learner on A1. Caveat from
our R2 audit: **Wang et al.'s released code is open-loop trajectory playback**, and their 13.6%
motor-power saving compares two trajectories, not two controllers. Use it as related work on
neuromorphic CPG hardware, not as a baseline. Cost: a new action space means a new teacher (or
distilling the existing teacher's joint targets through a CPG fit), roughly 1–2 weeks. Recommended as
the L7 variant *after* plain L7, not instead of it.

**(c) Cost of transport as the robot-level metric.** Report CoT next to every nJ number (now logged by
`l8_walktest.py`). Mechanical CoT today: MLP 0.15, spiking 0.18–0.22. Electrical CoT would need a
motor model (I²R + gearbox losses; Go2 published figures or the Unitree SDK's current readings on
hardware). The thesis argument should be framed as: compute energy matters for the *chip* (FPGA power
rig, M7'), CoT matters for the *robot*, and a spiking controller must not raise CoT. Today it raises
it by ~20–45%, and that is the number L7/CPG work should push back to the MLP's.

## 7. Reproduce

```bash
# training (WSL isaac env, GPU, CUDA-graph captured; ~2 min per reset run, 3-12 min per carry run)
bash scripts/wsl_l8_train.sh                    # reset T in {8,5,4,3,2,1}, carry T in {1,2,3,5}
bash scripts/wsl_l8_train_sparse.sh             # sparse T=1 carry, lambda in {0.1, 0.3}
#  = python scripts/l8_distill_tshrink.py --T <T> [--carry] --out data/l8_t<T>[_carry].pt
#    (defaults: --init-weights data/l4_dagger_v3_spiking.pt --firing-penalty 0.015 --epochs 60 --lr 5e-4)

# closed-loop walk tests (WSL isaac env; one Isaac launch per list)
D=/mnt/c/Users/hapos/Desktop/thesis
bash scripts/wsl_isaac_l8.sh --episodes 3 --out-json $D/archive/L8_temporal_shrink/walktest_reset.json \
   --spec mlp:mlp:0:0 --spec t8:$D/data/l8_t8.pt:8:0 ... --spec t1:$D/data/l8_t1.pt:1:0
bash scripts/wsl_isaac_l8.sh --episodes 3 --out-json $D/archive/L8_temporal_shrink/walktest_carry.json \
   --spec t1_carry:$D/data/l8_t1_carry.pt:1:1 ... --spec t5_carry:$D/data/l8_t5_carry.pt:5:1
# command-set variant: add  --episodes 5 --command-list '0.5,0,0;1.0,0,0;0.3,0.3,0;0.5,0,0.6;-0.4,0,0' \
#                           --traj-dir $D/data/l8_cmdset
bash scripts/wsl_l8_seed1.sh                    # seed-1 replicate of the T=1 carry walkers

# analysis (Windows nmc env)
python scripts/l8_energy.py archive/L8_temporal_shrink/walktest.json   # -> energy_table.json, results_table.md
python scripts/l8_cmdset_summary.py archive/L8_temporal_shrink/cmdset_*.json
python scripts/l8_figures.py                                            # charts + walking GIFs
```
