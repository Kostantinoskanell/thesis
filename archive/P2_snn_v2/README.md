# P2 — SNN v2: the frozen spiking navigator, its plasticity ports and the P2 runner (R4 phase 0)

**Date:** 2026-11-26 · **Part of:** R4 phase 0 (`../R4_experiment_design/README.md` §6) ·
**Builds on:** `../T2_student_v2/` (S1, S3, S5), `../P1_powered_retest/`, `../M14_new_arms/` ·
**Status:** SNN v2 frozen (3 nets, sha256 manifest); energy re-costed from measured closed-loop
activity; e-prop / R-STDP / threshold adaptation / e-prop controls ported and verified
bit-identical to the evaluator at learning rate 0; generic runner + shift registry done;
**pilot** (sensor dropout 0.20, Frozen vs e-prop) — see §6.

![pilot](p2_pilot_sensor_0.2_pilot.gif)

*PILOT, sensor dropout 0.20 (P1 fault), 3 nets × 10 seeds × 30 episodes. Left: success over the adaptation block (5-episode rolling mean over 30 units). Right: relative weight change ‖W − W0‖/‖W0‖ of the plastic layers after each episode (log scale). Generator: `scripts/p2_figures.py`.*

## TL;DR

1. **SNN v2 is frozen**: 3 nets, byte copies with sha256 manifest, 80.9 ± 1.4% on the 150 paired
   faulted seeds (MLP r9 81.3%). Re-driving those 450 episodes with the new controller code reproduces
   every evaluation row (450/450).
2. **Energy, measured closed loop and including the event input: 881 ± 30 nJ / decision**
   (layer-1 current held, state in SRAM). That is 2.70× below the dense int8 MLP r9 (2376 nJ) and
   1.37× below the sparse MLP r9 (1204 nJ). Its own equally sparse 3-bit QNN twin is still ~17%
   cheaper (0.83×), so the saving comes from sparsity, not from spiking.
3. **Plasticity ports** (e-prop, its TD-shuffle and per-episode-reset controls, R-STDP, threshold
   adaptation) run in the Go2NavEnv closed loop with the evaluator's encoder handling.
   * At learning rate 0 every controller is **bit-identical** to `t2_eval_students.Student`:
     2,614 real observations and 9 closed-loop episodes over 3 nets.
   * e-prop for the membrane readout was derived (§3.1) and checked against autograd. It is exact
     for the readout and the last ALIF layer; for the input layer the cosine is 0.96.
4. **Generic runner + shift registry** are ready (`p2_runner.py`, `p2_shifts.py`, fixed-layout mode). The
   env agent has already registered its E1–E3 shifts there.
5. **PILOT (30 units × 30 episodes, sensor dropout 0.20): e-prop does not help SNN v2.**
   * At P1's η it is **equivalent to frozen**: −0.4 pts [−1.8, +0.9], TOST ±5 p < 1e-4, no learning
     over the block. It still changes 69% of episode trajectories.
   * With per-layer η matched to P1's update size, it **hurts**: −14.4 pts [−19.0, −10.1]. It gets
     worse over the block (DiD −11.3 [−18.3, −4.3]), with static collisions 8 → 19%.
   * Frozen SNN v2 already reaches 73.7% under this fault (the old P1 nets: 17.5%). The fault-aware
     training leaves e-prop little to fix. This is consistent with the R4 rationale: P2 must use
     shifts that training did not anticipate.

## 1. Spec card of the frozen navigator (SNN v2)

| item | value |
|---|---|
| files | `assets/snn_v2/snn_v2_seed{0,1,2}.pt` (git-ignored; byte copies of `assets/t2/s3/s5/seq_T5_reset_dm_sd{,_seed1,_seed2}_s5r2.pt`, sha256 in `snn_v2_manifest.json`) |
| input | 37-d observation `[lidar(32) range/8 m, goal_dx, goal_dy, heading_err, vx, yaw_rate]` (25 Hz) → **41 direct analog features** (nearness ×32 + 9 ON/OFF-split scalars, `encode_nav_obs_direct`) + **64 sigma-delta event channels** (ON/OFF × 32 rays, θ = 0.01 nearness = 8 cm, ≤ 3 events per ray and polarity, value n/3; `LidarEventEncoder("sd:theta=0.01,nmax=3,leak=1.0")`, state carried across decisions, reset per episode) = 105 inputs, constant over the ticks |
| network | 105 → ALIF 512 → ALIF 512 → 4 non-spiking leaky integrators; no biases; β = 0.95 (membrane and readout), ALIF ρ = 0.98, β_a = 1.5, v_th = 1, subtractive reset; 317,952 weights |
| time | T = 5 ticks per decision, all state reset at every decision (no carry) |
| output | logits = time-averaged readout membrane (out_sum / T); action = argmax over {forward, left, right, brake} |
| training | MPC-teacher soft labels (KL to softmax(−Q/0.5) + 0.1 CE), fault-aware DAgger rounds 0–9 + 2 SNN-driven DAgger rounds (S5), fused Triton BPTT with detach-reset, 4 sensor-fault families randomised (dropout, bias, range, compass drift) |
| activity (closed loop, measured) | L1 155–170 spikes / decision (6.1–6.6% per neuron-tick), L2 67–85 (2.6–3.3%); 69–72% of L1 and 84–87% of L2 neurons silent in a decision; 12.2 input events / decision on 8.1 of 64 event channels |
| **energy** (E1 model v2, int8, state in SRAM, layer-1 current held) | **881 ± 30 nJ / decision** (821 ± 30 with state in registers) — 2.70× below the dense int8 MLP r9 (2376 nJ), 1.37× below the sparse int8 MLP r9 (1204 nJ); 0.83× of its own zero-skipping 3-bit QNN twin (§2) |
| **success** (150 paired faulted seeds, `../T2_student_v2/eval_r3.csv`) | **80.9 ± 1.4%** (82.0 / 79.3 / 81.3); MLP r9 81.3% (paired Δ −0.4 [−5.8, +5.1]) |

**Success by fault family** (%, n per family in brackets; seeds 30000–30149):

| net | none (34) | dropout (34) | sensor bias (35) | range loss (19) | compass drift (28) | all | dyn. coll. / 150 | static coll. / 150 |
|---|---|---|---|---|---|---|---|---|
| SNN v2 seed 0 | 85.3 | 82.4 | 80.0 | 73.7 | 85.7 | 82.0 | 25 | 2 |
| SNN v2 seed 1 | 85.3 | 82.4 | 77.1 | 68.4 | 78.6 | 79.3 | 28 | 2 |
| SNN v2 seed 2 | 91.2 | 79.4 | 74.3 | 89.5 | 75.0 | 81.3 | 24 | 3 |
| **SNN v2 mean** | **87.3** | **81.4** | **77.1** | **77.2** | **79.8** | **80.9** | **25.7** | 2.3 |
| MLP r9 + motion | 85.3 | 76.5 | 80.0 | 68.4 | 92.9 | 81.3 | 21 | 6 |

**Known weaknesses.**
1. **Dynamic collisions are almost the only failure mode.** 25.7 of the 28.7 failures per 150
   episodes are collisions with moving obstacles (MLP r9: 21). No timeouts, ≤ 1 fall per net.
   The sigma-delta events cut them by 18% vs no motion input, short of the −25% target.
2. **Sensor bias.** 77.1% vs 80.0% for the MLP; the motion input costs about 8.6 pts on this
   family relative to the no-motion S1 student (biased ranges change the event stream too).
   Bias was a training family, so it is not a P2 "unanticipated" shift.
3. **Compass drift** remains below the MLP (79.8 vs 92.9%); **range loss** has n = 19 per net
   and spans 68–90% across seeds.
4. 3 training seeds only; the seed spread (79.3–82.0%) is small, but every per-seed cell has a
   ±6–7 pt binomial CI.

Reproduction check: driving the same 450 episodes with the new `SNNv2Controller`
(`measure.csv`) reproduces every `eval_r3.csv` row (reached, collision kind, steps, rate):
**450 / 450**.

## 2. Energy per decision (`energy.md`, `energy.json`)

Measured on the closed loop (the 150 faulted evaluation episodes per net, 47k decisions per
net), priced with the new `snn_events_energy` (`src/nmc/eval/energy_v2.py`; it reduces to the
S1 `snn_direct_energy` exactly when the event input is switched off — asserted in the script).
The event channels are integrated event-driven (one accumulate + weight fetch per event and
layer-1 neuron), once per decision into the held layer-1 current; the sigma-delta front end
(per ray: 4 + 3 compares/adds, 2 state values) is counted too.

| variant (nJ / decision, mean ± SD over 3 nets) | state SRAM | state in registers |
|---|---|---|
| **SNN v2, layer-1 current held, events + encoder counted** | **881 ± 30** | **821 ± 30** |
| SNN v2, layer-1 recomputed every tick | 1683 ± 31 | 1632 ± 31 |
| same net without the event input (S1 accounting) | 835 ± 30 | 776 ± 30 |
| sigma-delta encoder front end alone | 0.33 | 0.01 |

| reference | nJ / decision | SNN v2 advantage |
|---|---|---|
| dense int8 MLP r9 (101-512-512-4) + motion front end | 2376 | **2.70×** |
| sparse int8 MLP r9 (measured ReLU-zero fraction 0.594) + front end | 1204 | **1.37×** |
| own structural QNN twin, 3-bit activations, zero-skipping at the SNN's silent fraction | 709–762 | **0.83×** (the twin is cheaper) |

* The event input adds 46 nJ (+5.5%): 12.3 events × 512 accumulates and weight fetches.
* The hold is essential: recomputing layer 1 every tick doubles the cost.
* The honest limit from S1 still holds: an equally sparse 3-bit quantised twin of the same
  network is ~17% cheaper. The SNN's saving vs the MLP comes from activation sparsity
  (70% of layer-1 neurons silent), not from spiking per se.

## 3. Plasticity ports (`src/nmc/controllers/snn_v2.py`)

All controllers share `act(obs) -> int` / `observe(reward, next_obs, done)` (the
`SNNNavController` / `EPropNavController` interface) plus `reset_episode()`. Each owns its own
copy of the network and a `LidarEventEncoder`, held across decisions and reset at every episode
start — on `observe(..., done=True)` and on an explicit `reset_episode()` (idempotent) — which
is exactly the evaluator's fresh-Student-per-episode behaviour. The forward pass runs the same
torch ops in the same order as `LIFNet._run_membrane`; the plastic controllers additionally
record each layer's input and each hidden neuron's pre-threshold distance per tick.

| runner name | class | what adapts | P1 analogue |
|---|---|---|---|
| `Frozen SNNv2` | `SNNv2Controller` | nothing | Frozen SNN |
| `e-prop SNNv2` | `EPropSNNv2` | input layer (105×512) + readout (512×4) by default; `plastic_layers` configurable | e-prop SNN |
| `e-prop SNNv2@matched` | same, per-layer η matched to P1's update size (§4) | same | — |
| `e-prop shufTD SNNv2` | `EPropSNNv2ShufTD` | as e-prop, TD error drawn from the last 512 | e-prop shufTD SNN |
| `e-prop epreset SNNv2` | `EPropSNNv2EpReset` | as e-prop, weights + critic reset every episode end | e-prop epreset SNN |
| `R-STDP SNNv2` | `RSTDPSNNv2` | input layer + readout, `STDPLearner`, TD third factor | R-STDP SNN |
| `ThreshAdapt SNNv2` | `ThreshAdaptSNNv2` | per-neuron ALIF thresholds of both hidden layers (M14 rule) | ThreshAdapt SNN |

Shared settings (P1 values): linear TD(0) critic on the raw 37-d observation (lr 0.05,
γ 0.97), elastic anchor 0.005 per decision, clipping at ±2 max|W0| per layer; e-prop η 0.005,
R-STDP η 0.05 (τ_e 200 ticks); threshold adaptation α = η = λ = 2⁻³/2⁻⁸/2⁻⁸, d_max 2⁻²,
σ floor 1/T.

### 3.1 e-prop for SNN v2: derivation (direct input, ALIF hidden layers, non-spiking leaky readout)

Hidden ALIF neuron j (exactly `ALIFCell.step`): u_t = β m_{t−1} + Σ_i W_ji x_{t,i};
th_t = v_th + β_a a_{t−1}; z_t = H(u_t − th_t); m_t = u_t − z_t th_t; a_t = ρ a_{t−1} + z_t.
Treating the reset as a constant (as the trainer's `--detach-reset`), the eligibility vectors are

* ε^v_{t,ji} = β ε^v_{t−1,ji} + x_{t,i} =: z̄_{t,i} — it includes the **current** input, because
  I_t enters u_t in the same tick (P1's numpy layer lagged this by one tick);
* e_{t,ji} = ψ_{t,j} (z̄_{t,i} − β_a ε^a_{t−1,ji}) = dz_t/dW_ji;
* ε^a_{t,ji} = ψ_{t,j} z̄_{t,i} + (ρ − ψ_{t,j} β_a) ε^a_{t−1,ji};

with ψ = 1/(25|u − th| + 1)² (the trainer's fast-sigmoid surrogate). All traces start at 0 at
every decision because the state is reset per decision. `adapt_trace=False` drops ε^a.

**Non-spiking leaky readout** k: m^o_t = β m^o_{t−1} + Σ_j W^o_kj z_{t,j}, y_k = (1/T) Σ_t m^o_{t,k}.
It is linear in its weights, so its eligibility is **exact**:
dy_k/dW^o_kj = (1/T) Σ_t z̄^o_{t,j}, z̄^o_t = β z̄^o_{t−1} + z_t (identical for every output k).
Its leak also fixes how the output error reaches each tick of the last hidden layer:
dy_k/dz_{t,j} = W^o_kj c_t with c_t = (1/T) Σ_{t'=t}^{T−1} β^{t'−t}
(c = 0.905, 0.742, 0.570, 0.390, 0.200 for T = 5), so the hidden eligibilities are accumulated
as Σ_t c_t e_t.

**Learning signal: the membrane logits.** The third factor is the TD error δ, and the readout
error is the actor-critic gradient of the network's own softmax policy over its membrane logits
(the distribution the trainer fitted, τ = 1):

* L^o_k = δ (1[k = a] − π_k), π = softmax(y);
* last hidden layer: L_j = Σ_k W^o_kj L^o_k;
* input layer: L_{t,i} = Σ_j W^1_ji ψ^2_{t,j} L_j (one-step chain rule through the next layer's
  pseudo-derivative; `hidden_feedback="symmetric"` = P1's W^T broadcast without ψ);
* ΔW^o = η L^o ⊗ ē^o, ΔW^l_ji = η Σ_t c_t L^l_{t,j} e_{t,ji}, then anchor and clip as P1.

P1's vote-readout credit (+δ for the chosen population, −δ/3 for the others) is the special
case π = uniform.

**Check against autograd** (`scripts/p2_eprop_gradcheck.py` → `eprop_gradcheck.txt`; 60 real
observations, net 0, float64 BPTT through the decision with the same surrogate, reset detached):

| layer | adapt_trace=True vs BPTT with adaptation | adapt_trace=False vs BPTT with adaptation detached |
|---|---|---|
| readout (leaky integrator) | cos 1.000000, rel. err ≤ 6.5e−8 (**exact**) | same |
| last ALIF layer (512×512) | cos 1.000000, rel. err ≤ 4.0e−6 (**exact**) | same |
| input ALIF layer (105×512) | cos median 0.959 (min 0.726), magnitude −35% | cos median 0.956 |

The residual errors of the exact layers are float32 rounding (the controller reads ψ and π from
the float32 forward). The input layer is the genuine e-prop approximation: it drops the influence
of layer-1 spikes on the future membrane of layer 2.

### 3.2 R-STDP and threshold adaptation: port notes

* **R-STDP.** Layer-0 presynaptic activity is the analog input (direct features + event
  channels), so the STDP pre-trace integrates graded values. The readout does not spike, so its
  post-synaptic "spike" is the **chosen action's** output unit at every tick (the analogue of the
  chosen vote population firing).
* **Threshold adaptation.** Same rule and defaults as M14. The clean target rates r*, σ* are
  stored source statistics of each net: 512 decisions (fixed RNG) of fault-free T2 round-9
  episodes, events encoded per episode in order (`p2_freeze_snn_v2.py --calib` →
  `assets/snn_v2/snn_v2_seed{n}_calib.npz`; mean r* L1 0.061–0.067, L2 0.027–0.034 per tick).
  All σ* < 1/T = 0.2, so the floor sets the scale, as in M14.

## 4. Verification (`verify_controllers.txt`, `smoke_controllers.json`, `eta_calibration.md`)

**Equivalence at learning rate 0** (every controller, every net; one controller instance across
all episodes, so the per-episode encoder reset is exercised through `observe(done=True)` only;
the learning code runs with η = 0):

| check | net 0 | net 1 | net 2 |
|---|---|---|---|
| real observations (closed-loop Student episodes, faulted seeds 30000/30002/30003) | 1133 | 797 | 684 |
| actions identical to `t2_eval_students.Student`, all 6 controllers | 1133/1133 | 797/797 | 684/684 |
| membrane logits **bit-identical** (max \|Δ\| = 0), all 6 controllers | 1133/1133 | 797/797 | 684/684 |
| 3 full closed-loop episodes (seeds 30004–30006), controller driving vs Student driving: identical action sequences and outcomes, all 6 controllers | 3/3 | 3/3 | 3/3 |

No float tolerance is needed: the forward is bit-identical.

**Smoke run with learning on** (`smoke_controllers.json`; net 0, sensor dropout 0.20, env seeds
700000–700001, runner default η; relative change ‖W − W0‖/‖W0‖ after episodes 0 / 1):

| controller | episode outcomes | input layer | readout | notes |
|---|---|---|---|---|
| Frozen SNNv2 | reached, reached | — | — | |
| e-prop SNNv2 (η 0.005) | reached, static collision | 5.9e−6 / 2.5e−5 | 1.4e−3 / 7.0e−3 | finite, bounded |
| e-prop shufTD SNNv2 | reached, static collision | 2.1e−6 / 1.4e−6 | 1.1e−3 / 3.6e−4 | |
| e-prop epreset SNNv2 | reached, static collision | 0 after each reset (5.9e−6 / 2.8e−5 just before it) | 0 (1.4e−3 / 9.1e−3 before) | reset works |
| R-STDP SNNv2 (η 0.05) | reached, reached | 5.0e−2 / 7.2e−3 | 1.0e−2 / 1.5e−3 | anchor pulls back |
| ThreshAdapt SNNv2 | reached, reached | ‖Δθ‖ L1 2.95 / 2.78 (mean abs 0.10, 9% / 6% saturated) | L2 1.44 / 1.14 | |
| e-prop SNNv2@matched | reached, reached | 2.8e−2 / 2.7e−2 | 2.1e−4 / 1.8e−4 | |
| *P1 e-prop, old ALIF net 0 (reference)* | timeout, dynamic collision | 6.3e−3 / 1.3e−1 | 5.6e−5 / 8.2e−4 | |

All weights remain finite, and every arm's state moves once learning is on.

**Learning-rate calibration** (`eta_calibration.md`; screening seeds 9900–9901 that no evaluation
uses; 4 episodes × 3 nets; mean per-decision ‖ΔW‖/‖W0‖, anchor excluded):

| | input layer | readout |
|---|---|---|
| P1 e-prop (η 0.005, old nets) | 5.5e−4 | 6.1e−6 |
| SNN v2 e-prop (η 0.005) | 1.5e−7 (**3,700× smaller**) | 3.9e−5 (6× larger) |
| matched η for SNN v2 | **18.4** | **7.8e−4** |

Why the input-layer updates are so small: the correct e-prop signal reaches the input layer through
two pseudo-derivatives (ψ of layer 2 in the feedback, ψ of layer 1 in the eligibility). With
~70–85% of neurons far from threshold, both are tiny. A 4-way softmax error (1[k = a] − π_k) is
also small once the policy is confident. The autograd check confirms that these magnitudes are the
true gradient, not a bug. P1's credit (vote populations, no ψ in the feedback) gave the old nets a
much larger input-layer drive.

## 5. P2 runner and shift registry

* `scripts/p2_runner.py` — P1's paired design (units = net × evaluation seed, 30 episodes per
  unit with weights persisting, env seed `seed·100 + ep` identical for every arm), resumable per
  (controller, net, seed), one row per episode with P1's columns plus `shift, severity, onset_s,
  shift_params, layout, env_seed`. Options: `--shift/--severity/--onset/--shift-params`,
  `--layout fixed` (one env seed for every episode of a unit: `--layout-id` for all units, or
  `--layout-map` JSON per seed, default `seed·100`), `--ctrl-params` JSON overrides, controller
  variants `"<name>@<variant>"`, `--weight-log` (per-episode ‖W − W0‖ / threshold-shift side-car
  CSVs in `weightlog/<stem>/`). Default 8 workers.
* `scripts/p2_shifts.py` — the registry `make_env_cfg(shift, severity, onset_s, **params)` (+
  optional `register_env` factory). Existing shifts reproduce `powered_retest.env_cfg` exactly:
  `none`, `sensor` (beams 8–13 at 0.20, `start` param), `sensor_bias`, `sensor_range`,
  `goal_drift`, plus `terrain` (friction = severity). The env agent has already added E1–E3
  entries there (`trap`, `actuator_asym`, `torque_loss`, `payload`, `cmd_latency`, `lidar_yaw`,
  `range_noise`, `lidar_stale`, `scan_rate`).
* `scripts/p2_analysis.py` — `powered_analysis.py` (unchanged) with the SNN v2 arm names.
* Smoke test (`smoke/`): Frozen + e-prop, nets 0–2 × 2 seeds × 3 episodes, shift `none` and
  `sensor` — 72 episodes, all columns filled, resume logic exercised. Fixed-layout mode: `smoke/episodes_none_0_fixed_smoke.csv` (`--layout-id 123456`) and `smoke/episodes_sensor_0.2_fixed_smoke.csv` (default seed·100) — every episode of a unit gets the same env seed. In both, the frozen net replays an identical episode (same steps), as expected for a deterministic env + net. For E1 this means cross-episode variation must come from the plastic arm itself or from per-episode jitter; the env agent's `trap` shift takes the layout from the severity and the jitter from the reset seed, so it should be run with `--shift trap --severity <id>` in the default `--layout random` mode (different reset seed per episode, same trap).

## 6. Pilot: does e-prop still help a strong, fault-aware navigator? (sensor dropout 0.20)

**This is a pilot** (30 units, MDE 4.8 pts), meant to see whether the P1 effect carries over. It is not
a pre-registered P2 experiment. Design: P1's fault and protocol (dropout of beams 8–13 from 0.5 s,
`seed·100 + ep` layouts, seeds 7000–7009 = the first 10 P1 seeds, 30 episodes with weights
persisting), nets = SNN v2 seeds 0–2, 2,700 episodes. Arms:
* Frozen;
* e-prop at P1's η 0.005 (pre-specified);
* e-prop with per-layer η matched to P1's update size (secondary, chosen on screening seeds before
  the pilot).

Analysis: `analysis_sensor_0.2_pilot.md` (P1 statistics, `scripts/p2_analysis.py`).

| arm | success (unit mean) | Δ vs Frozen [95% CI] | Holm p | TOST ±5 | DiD late − early vs Frozen | static / dynamic coll. |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | **73.7%** [70.7, 76.7] | — | — | — | (Frozen gain −6.0) | 8.1% / 17.1% |
| e-prop SNNv2 (η 0.005) | 73.2% [70.1, 76.3] | **−0.4 [−1.8, +0.9]** | 0.51 | **equivalent** (p < 1e-4) | +0.7 [−4.3, +5.7] | 7.1% / 18.6% |
| e-prop SNNv2@matched | 59.2% [55.9, 62.3] | **−14.4 [−19.0, −10.1]** | < 1e-4 | — | **−11.3 [−18.3, −4.3]** | 19.1% / 20.6% |

Per net, Frozen / e-prop / matched: 74.7 / 74.0 / 56.0, 73.0 / 73.0 / 64.0, 73.3 / 72.7 / 57.7.
The GEE interaction (slope over the block) is +0.03 for e-prop (p = 0.88) and −0.68 for matched
(p = 0.007).

**Reading.**
1. **The P1 e-prop gain (+10 pts on the old navigators) does not carry over to SNN v2.**
   * At P1's η, e-prop is equivalent to frozen within ±2 pts, although it changes the trajectory
     in 69% of episodes (only 31% have the same length as the frozen episode).
   * Its updates are readout-dominated: 0.3–0.4% relative readout change and 0.0015% at the input
     layer. They are TD-timed, but they do not convert into success.
2. **Forcing P1-sized input-layer updates is harmful, and increasingly so.** Success drops from
   64% to 47% between the first and last 10 episodes, and static collisions more than double. The
   input weights drift by 4–8% even with the anchor. On a network that already handles the fault,
   large TD-driven input changes act as damage, not repair.
3. **Why the headroom vanished.** The frozen SNN v2 reaches 73.7% under this fault (old P1 nets
   17.5%), and its residual failures are mostly moving-obstacle collisions (17%), which P1's
   dropout-specific gain (fewer timeouts) cannot address: SNN v2 has no timeouts. This supports
   the R4 premise that plasticity must be tested on shifts training did not anticipate (E1–E3),
   not on the trained fault families.
4. Caveats: one fault and one onset; 30 units; R-STDP, threshold adaptation and the e-prop
   controls were not part of this pilot. The Frozen gain of −6 pts over the block is map
   difficulty (it is paired across arms).

## 7. Files

| what | where |
|---|---|
| frozen nets, manifest, ThreshAdapt calibration | `assets/snn_v2/` (git-ignored), `snn_v2_manifest.json` (tracked copy) |
| freeze / calib / measure / price | `scripts/p2_freeze_snn_v2.py` → `measure.csv`, `measure.log`, `energy.md`, `energy.json` |
| controllers | `src/nmc/controllers/snn_v2.py` |
| energy function | `src/nmc/eval/energy_v2.py::snn_events_energy` (appended; existing functions bit-identical, `bitcheck_p2.txt`) |
| verification | `scripts/p2_verify_controllers.py` → `verify_controllers.txt`, `smoke_controllers.json`; `scripts/p2_eprop_gradcheck.py` → `eprop_gradcheck.txt`; `scripts/p2_eta_calibration.py` → `eta_calibration.md/json` |
| runner, registry, analysis, figure | `scripts/p2_runner.py`, `scripts/p2_shifts.py`, `scripts/p2_analysis.py`, `scripts/p2_figures.py` |
| pilot data | `episodes_sensor_0.2_pilot.csv`, `weightlog/sensor_0.2_pilot/`, `run_sensor_0.2_pilot.json`, `run_sensor_pilot.log`, `analysis_sensor_0.2_pilot.md`, figures |
