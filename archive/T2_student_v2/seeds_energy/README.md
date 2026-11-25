# T2 seeds_energy — seed replication, MLP-feature KD, and the E1 energy re-cost of the direct-input SNN student

**Date:** 2026-11-26 · **Part of:** T2 (student v2), R3 plan S1 (last arm) + S5 prep, E1 re-cost
· **Builds on:** `../carry/README.md` · **Status:** done. Every closed-loop cell has n = 150 paired
faulted seeds. Rows are in `../eval_r3.csv`.

![success vs T per seed, and energy per decision](seeds_energy.gif)

## TL;DR

1. **Seed replication: the SNN student sits ~8 pts below the MLP at every T, and T does not
   matter from 20 down to 1.**
   * 3-seed means: **73.6% (T = 20), 72.7% (T = 10), 73.6% (T = 5), 72.9% (T = 1)**. The single
     T = 2 seed is 72.7%. The MLP r9 + motion is 81.3%.
   * Paired Δ vs the MLP for the seed-averaged student is −7.8 to −8.7 pts. Every CI excludes 0,
     e.g. T = 20: −7.8 [−13.8, −1.6].
   * Every pairwise T contrast is within ±1 pt, with CIs of ±4 pts.
   * **Training-seed spread is large** (SD 2.7 / 7.3 / 9.5 / 5.4 pts at T = 20 / 10 / 5 / 1).
     Single seeds range from 65% to **84%** (T = 5 seed 2, +2.7 vs the MLP).
   * The earlier "T = 1 closes the gap" (78.7%, one seed) does not replicate: the T = 1 mean is
     72.9%.
2. **MLP-feature KD (BKDSNN-style) does not help, and it makes the net fire more.**
   * Results: 72.7% at T = 20 (−1.3 [−8.7, +6.0] vs the same-seed no-KD student) and 68.7% at
     T = 5 (+3.3 [−3.3, +10.7] vs seed 0, −4.9 [−11.1, +1.3] vs the 3-seed mean). Offline val is
     unchanged (0.709 / 0.707).
   * Layer-1 spikes per decision rise 2.8× at T = 20 (342 vs 123), so energy rises 1.8×.
   * S1 closes with direct input + membrane readout only. TET and feature KD are both dropped.
3. **Energy: the first-layer analog MAC must be computed once per decision and held.**
   * Recomputing the 41×512 int8 MAC every tick makes the SNN **more expensive than the dense
     int8 MLP at T ≥ 10** (3752 / 2133 vs 2037 nJ).
   * Holding it is **exact**. `encode_nav_obs_direct` repeats one feature vector; layer 1 has no
     bias; the per-tick layer-1 current is bitwise identical across ticks.
   * With the hold and neuron state in SRAM: **935 (T = 20), 800 (T = 10), 801 (T = 5),
     543 (T = 2), 365 (T = 1) nJ**. The E1 references are:
     * dense int8 MLP: 2037 nJ;
     * sparse MLP at γ = 0.561: 980 nJ;
     * sparse QNN twin: 951–968 nJ.
   * Against the sparse references the SNN is **a tie at T = 20 (1.03–1.05×), 1.2× at T = 10 / 5,
     1.8× at T = 2 and 2.6–2.7× at T = 1**.
4. **But against its own QNN twin, the SNN loses at every T** (0.54× at T = 20 up to 0.98× at
   T = 1).
   * The twin has the same shape, B = ⌈log2(T+1)⌉-bit activations, and zero-skipping at the
     SNN's own silent-neuron fraction.
   * So the advantage over the MLP rows comes from the student's **higher activation sparsity**
     (70–89% of L1 neurons silent per decision, against 56–59% ReLU zeros in the MLPs), not from
     spiking.
   * Temporal spiking adds state traffic and repeated spikes per neuron. At T = 1 the SNN *is*
     its binary twin, apart from a little state memory.
5. **S5 prep done.** `scripts/t2_collect.py --student snn:<ckpt>` drives with the SNN student
   (evaluator `Student` class), the MPC labels the clean state, and β = 0 is supported.
   * Smoke test (2 episodes): both reached.
   * An offline replay of the stored corrupted observations through a fresh `Student`
     reproduces every executed action.
   * Student–teacher agreement was 74% / 64%.
   * Cost: ~30 s per episode per worker, so a 100-episode round takes ≈ 15–20 min on 3 workers.

## 1. Seed replication (task 1)

Recipe exactly `scripts/wsl_t2_dm.sh`: 12 epochs, Adam 5e-4 cosine, clip 1, `--detach-reset`,
`--select best`, `--encoding direct --readout membrane --no-carry`, no motion input. New runs
(`scripts/wsl_t2_seeds.sh`, ≤ 3 jobs at a time): seed 2 at T = 20 and T = 1; seeds 1 and 2 at
T = 10 and T = 5. Each seed builds its own fault re-corruption and validation split
(t2_data.build seed = training seed), so the val accuracies of different seeds are not on the
same episodes.

Closed loop (`results.md`; Δ = paired difference, percentile bootstrap over the 150 evaluation
seeds):

| student | T | seed | success | Δ vs MLP r9 [95% CI] | Δ vs old SNN [95% CI] | val acc | hidden rate |
|---|---|---|---|---|---|---|---|
| seq_T20_reset_dm | 20 | 0 | 74.0% | −7.3 [−14.7, +0.0] | +20.0 [+10.0, +30.0] | 0.709 | 0.009 |
| seq_T20_reset_dm_seed1 | 20 | 1 | 76.0% | −5.3 [−12.7, +2.0] | +22.0 [+12.0, +32.0] | 0.709 | 0.009 |
| **seq_T20_reset_dm_seed2** (new) | 20 | 2 | 70.7% | −10.7 [−18.0, −3.3] | +16.7 [+6.7, +26.7] | 0.715 | 0.010 |
| seq_T10_reset_dm | 10 | 0 | 72.7% | −8.7 [−15.3, −2.0] | +18.7 [+8.7, +28.7] | 0.709 | 0.020 |
| **seq_T10_reset_dm_seed1** (new) | 10 | 1 | 65.3% | −16.0 [−24.0, −8.0] | +11.3 [+0.7, +22.0] | 0.704 | 0.021 |
| **seq_T10_reset_dm_seed2** (new) | 10 | 2 | 80.0% | −1.3 [−7.3, +4.7] | +26.0 [+16.7, +35.3] | 0.714 | 0.018 |
| seq_T5_reset_dm | 5 | 0 | 65.3% | −16.0 [−24.0, −8.7] | +11.3 [+1.3, +22.0] | 0.707 | 0.050 |
| **seq_T5_reset_dm_seed1** (new) | 5 | 1 | 71.3% | −10.0 [−16.7, −3.3] | +17.3 [+8.0, +26.7] | 0.709 | 0.045 |
| **seq_T5_reset_dm_seed2** (new) | 5 | 2 | **84.0%** | **+2.7 [−3.3, +9.3]** | +30.0 [+20.7, +39.3] | 0.718 | 0.045 |
| seq_T2_reset_dm | 2 | 0 | 72.7% | −8.7 [−16.0, −1.3] | +18.7 [+8.7, +28.7] | 0.700 | 0.101 |
| seq_T1_reset_dm | 1 | 0 | 78.7% | −2.7 [−8.7, +3.3] | +24.7 [+14.7, +34.0] | 0.709 | 0.101 |
| seq_T1_reset_dm_seed1 | 1 | 1 | 68.0% | −13.3 [−21.3, −5.3] | +14.0 [+4.0, +24.0] | 0.710 | 0.091 |
| **seq_T1_reset_dm_seed2** (new) | 1 | 2 | 72.0% | −9.3 [−16.0, −2.7] | +18.0 [+8.0, +28.0] | 0.710 | 0.092 |

Per T. Two intervals are given, because they answer different questions:
* **(a)** paired bootstrap over evaluation seeds of the *seed-averaged* student. This covers
  episode noise for this particular trio of nets.
* **(b)** t-interval over the 3 training-seed means (df = 2). This covers training-seed noise and
  is wide with 3 seeds.

| T | seeds | success mean ± SD | per seed | Δ vs MLP r9, (a) | Δ vs MLP r9, (b) |
|---|---|---|---|---|---|
| 20 | 3 | **73.6 ± 2.7%** | 74.0 / 76.0 / 70.7 | −7.8 [−13.8, −1.6] | −7.8 [−14.5, −1.1] |
| 10 | 3 | **72.7 ± 7.3%** | 72.7 / 65.3 / 80.0 | −8.7 [−14.2, −2.9] | −8.7 [−26.9, +9.6] |
| 5 | 3 | **73.6 ± 9.5%** | 65.3 / 71.3 / 84.0 | −7.8 [−13.3, −2.2] | −7.8 [−31.5, +15.9] |
| 2 | 1 | 72.7% | 72.7 | −8.7 [−16.0, −1.3] | – |
| 1 | 3 | **72.9 ± 5.4%** | 78.7 / 68.0 / 72.0 | −8.4 [−14.0, −2.7] | −8.4 [−21.8, +4.9] |

Seed-averaged T contrasts (paired bootstrap):

| contrast | Δ (pts) | 95% CI |
|---|---|---|
| T = 20 − T = 10 | +0.9 | [−3.1, +4.9] |
| T = 20 − T = 5 | 0.0 | [−4.0, +4.0] |
| T = 20 − T = 1 | +0.7 | [−3.1, +4.4] |
| T = 10 − T = 5 | −0.9 | [−4.7, +2.9] |
| T = 5 − T = 1 | +0.7 | [−3.8, +5.1] |

Success by fault family (seed-averaged, %; n per family in brackets):

| controller | none (34) | dropout (34) | bias (35) | range (19) | drift (28) |
|---|---|---|---|---|---|
| MLP r9 + motion | 85 | 76 | 80 | 68 | **93** |
| SNN T = 20 (3 seeds) | 77 | 73 | 71 | 79 | 69 |
| SNN T = 10 (3 seeds) | 75 | 75 | 70 | 68 | 71 |
| SNN T = 5 (3 seeds) | 77 | 75 | 80 | 68 | 63 |
| SNN T = 1 (3 seeds) | 78 | 71 | 66 | 77 | 75 |

* About half of the MLP gap is **compass drift** (63–75% vs 93%). That is consistent with the
  missing motion / history information (R3 S3 target).

## 2. MLP-feature KD arm (task 2)

**Method** (`--kd-teacher`, `--kd-weight` in `scripts/t2_train_snn_seq.py`; BKDSNN-style feature
distillation):
* For each hidden layer l ∈ {1, 2}, the SNN's per-decision time-averaged spike rate (512) goes
  through a learned linear projection P_l (512 → 512, training-only, saved as `kd_proj`).
* That is regressed by MSE onto the frozen MLP r9 + motion's post-ReLU activations of layer l.
* The MLP is fed its own input: the same samples built with `t2_data` motion = True, asserted
  identical in the first 37 columns. The SNN keeps its no-motion direct input.
* Loss = KL + 0.1 CE + λ · mean_l MSE_l, with λ = 1. Gradients reach the SNN through the
  surrogate.
* Same recipe as task 1, seed 0, T = 20 and T = 5 (`scripts/wsl_t2_kd.sh`).

| student | T | success | Δ vs same-T no-KD seed 0 | Δ vs same-T 3-seed mean (a) | Δ vs MLP r9 | val acc | KD MSE (kept epoch) | L1 / L2 spikes per decision |
|---|---|---|---|---|---|---|---|---|
| seq_T20_reset_dm_kd | 20 | 72.7% | −1.3 [−8.7, +6.0] | −0.9 [−7.3, +5.6] | −8.7 [−16.0, −1.3] | 0.709 | 0.037 (ep 4) | 342 / 139 (no KD: 123 / 71) |
| seq_T5_reset_dm_kd | 5 | 68.7% | +3.3 [−3.3, +10.7] | −4.9 [−11.1, +1.3] | −12.7 [−20.0, −5.3] | 0.707 | 0.042 (ep 1) | 217 / 124 (no KD: 172 / 90) |

* The feature match itself works: the KD MSE falls from 0.06 (epoch 0) to 0.034 (epoch 11).
  The saved `kd_proj` is the last epoch's projection; it is training-only and not needed
  to run the student.
* It does not change what the student decides (val identical, closed loop within noise), and it
  pushes the hidden layers to fire more, because matching dense MLP activations needs more spikes.
* Only one λ was tried. A smaller λ, membrane-potential features, or KD from a no-motion MLP are
  untested; given the zero offline effect, they are low priority.

## 3. E1 energy re-cost (task 3; `energy.md`, `energy.json`)

**Model.** New function `snn_direct_energy` in `src/nmc/eval/energy_v2.py`; the existing
functions are untouched. Same 45 nm constants, int8 weights, int32 accumulate, int16 state, and
one SRAM weight fetch per MAC / SynOp, exactly as the E1 int8 rows.
* **Layer 1** is a dense analog MAC, 41 × 512 at int8. `tick` recomputes it every tick (T ×).
  `hold` computes it once per decision and holds the 512 currents (one write + T reads of state
  memory).
* **Layers 2–3** are event-driven, with SynOps = measured L1 spikes × 512 + L2 spikes × 4.
* **ALIF updates**: 4 MUL + 5 ADD per hidden neuron per tick. (v, a) are read and written in
  SRAM, or held in registers.
* **Readout**: 4 leaky integrators (1 MUL + 2 ADD per tick, with the membrane and its running sum
  as state) plus an argmax.
* **Inputs**: normalisation of the 41 inputs; no encoder or RNG.

**Spike counts.** Measured with the *reference* PyTorch `LIFNet` (the evaluator's path) on all
44,442 held-out validation decisions of the seed-0 split, faults on. Closed-loop mean rates (the
evaluator's column) are 93–100% of the offline ones; pricing with them changes energies by ≤ 4%
(`energy.md`).

**Exactness of `hold`.**
* `encode_nav_obs_direct` returns `np.repeat(feat[None], T)`: every tick is the same vector
  (checked at T = 20 and T = 5).
* `LIFNet.fc[0]` has no bias, and `fc[0](x_t)` is bitwise identical across the 20 ticks for 256
  real observations.
* The trainer's `direct_features` matches the numpy encoder to 6e-8.
* So computing W·x once per decision and injecting it every tick is the same network, exactly.

| T | L1 / L2 spikes per decision (mean of seeds) | L1 MACs (tick) | SynOps | tick, SRAM | tick, regs | **hold, SRAM** | **hold, regs** |
|---|---|---|---|---|---|---|---|
| 20 | 135 / 68 | 419,840 | 69.6k | 3752 ± 37 | 3547 ± 37 | **935 ± 37** | **702 ± 37** |
| 10 | 140 / 70 | 209,920 | 71.9k | 2133 ± 59 | 2030 ± 59 | **800 ± 59** | **683 ± 59** |
| 5 | 161 / 84 | 104,960 | 83.0k | 1392 ± 31 | 1341 ± 31 | **801 ± 31** | **742 ± 31** |
| 2 (1 seed) | 101 / 107 | 41,984 | 52.2k | 689 | 668 | **543** | **519** |
| 1 | 56 / 42 | 20,992 | 28.7k | 362 ± 7 | 352 ± 7 | **365 ± 7** | **352 ± 7** |

Energies are nJ per decision, mean ± SD over the 3 training seeds.

**References** (int8, SRAM, E1 conventions; the E1 numbers are reproduced and asserted in the
script):

| reference | nJ per decision |
|---|---|
| dense int8 MLP (E1 shape, 37-512-512-4 + value head) | 2037 |
| sparse int8 MLP, γ = 0.561 (E1 shape, zero-skipping) | 980 |
| sparse QNN twin, γ = 0.561, B = ⌈log2(T+1)⌉ (E1c addendum) | 968 / 963 / 959 / 955 / 951 (T = 20 / 10 / 5 / 2 / 1) |
| dense QNN twin (E1c) | 2012 … 1979 |
| dense int8 MLP r9 (the actual T2 comparator, 101-512-512-4) | 2376 |
| sparse int8 MLP r9, **measured** γ = 0.594 (on the same val decisions) | 1204 |
| old T2 SNN student (rate/vote, T = 20; 496 / 54 spikes, encoder 7.1%/tick), state SRAM / regs | 2603 / 2385 |

**Comparison**, hold with state in SRAM (ratio > 1 means the SNN is cheaper):

| T | vs dense int8 MLP | vs sparse MLP γ 0.561 | vs sparse QNN twin γ 0.561 | vs sparse MLP r9 (γ 0.594) | **vs its own structural QNN twin** |
|---|---|---|---|---|---|
| 20 | 2.2× | 1.05× | 1.03× | 1.29× | **0.54×** |
| 10 | 2.5× | 1.22× | 1.20× | 1.50× | **0.73×** |
| 5 | 2.5× | 1.22× | 1.20× | 1.50× | **0.89×** |
| 2 | 3.8× | 1.80× | 1.76× | 2.2× | **0.96×** |
| 1 | 5.6× | 2.69× | 2.61× | 3.3× | **0.98×** |

The structural twin uses the same 41-512-512-4 shape, int8 weights, B-bit activations, no
LayerNorm, and zero-skipping at the SNN's measured fraction of L1 neurons that stay silent for
the whole decision: 82 / 77 / 70 / 80 / 89% at T = 20 / 10 / 5 / 2 / 1.

Where the energy goes (seed 0, hold, SRAM):

| T | L1 MAC + weights (nJ) | L2/L3 SynOps + weights (nJ) | ALIF state compute (nJ) | state memory (nJ) |
|---|---|---|---|---|
| 20 | 150 | 439 | 71 | 232 |
| 10 | 150 | 492 | 35 | 117 |
| 5 | 150 | 611 | 18 | 59 |
| 2 | 150 | 362 | 7 | 24 |
| 1 | 150 | 204 | 4 | 13 |

The readout is < 1 nJ. Weight fetches for the L1 → L2 SynOps (~7 pJ each from the 285 KB SRAM)
dominate.

**Honest reading of the energy.**
* **Without the hold, the direct-input SNN loses badly.** It costs more than the dense int8 MLP
  at T ≥ 10, and more than the sparse MLP at every T ≥ 5. The hold is exact and costs one 512-word
  register file, so it is the design point the FPGA must implement. It makes the analog layer a
  fixed 150 nJ per decision.
* **With the hold, the SNN beats every MLP-derived row** at T ≤ 10: 1.2× at T = 10 / 5 against the
  sparse twin, 2.6× at T = 1. That meets the D23 energy goal ("below the sparse QNN twin at
  T ≤ 10").
  * At T = 20 it only ties (1.03×). With neuron state in registers it is 1.38×.
  * Against the r9-shaped MLP that it is actually compared with closed loop, the margins are
    larger (1.29–3.3×).
* **It loses to its own equally sparse quantised twin at every T.**
  * The SNN's advantage over the MLP rows is the *student's* sparsity (70–89% silent neurons per
    decision vs 56–59% ReLU zeros), which an event-driven, zero-skipping B-bit ANN of the same
    shape gets too.
  * The SNN does not get more out of it, because a neuron that spikes k times costs k fetches,
    while the twin moves one B-bit value; the SNN also carries state traffic.
  * The gap closes as T → 1, where the SNN is its own binary twin (0.98×).
  * For the thesis this is the Yan et al. (TCAD 2026) point, confirmed on our network: the
    efficiency comes from sparse low-bit activations and event-driven datapaths, not from time.
* **T is free in success and cheap in energy.** Closed loop is flat from T = 20 to T = 1, and
  energy falls 2.6× (935 → 365 nJ). On this evidence the deployable student is the T = 1–2 net,
  which is effectively a binary-activation network with an analog first layer.
* **Caveats.**
  * Analytical 45 nm model; the FPGA INA228 measurement is still pending.
  * Weight-stationary reuse is not modelled (it would help the dense MLP more).
  * Spike counts come from the seed-0 validation set (offline, teacher plus DAgger states). The
    closed-loop rates agree within 7%.

## 4. S5 prep (task 4)

`scripts/t2_collect.py`:
* **New student spec.** `--student snn:<checkpoint>` builds `t2_eval_students.Student`, so the
  `encoding / readout / carry / carry_adapt / motion` keys are honoured exactly as in closed-loop
  evaluation. A fresh Student is built per episode.
* **Student fed every step.** It sees the corrupted observation at every step, also when the
  teacher acts (β > 0), so a carried state follows the true trajectory. The executed action is
  the student's with probability 1 − β.
* **Teacher labels.** The MPC teacher labels the clean state as before.
* **New `--out`.** It writes elsewhere than `data/t2/round<r>.npz` (default unchanged).
* **Rate logging.** The student's hidden rate is logged.
* **MLP path unchanged** (same code in the `elif` branch).

Smoke test, 2 episodes only, `seq_T1_reset_dm`, β = 0, round 99 (seeds 119000–1, disjoint from
everything), 1 worker, output to the scratchpad (not `data/t2`); log in `s5_smoke.log`:

| seed | fault | steps | outcome | student rate | replay == a_exec | student–teacher agreement |
|---|---|---|---|---|---|---|
| 119000 | sensor_bias | 232 | reached | 0.092 | True | 0.737 |
| 119001 | none | 342 | reached | 0.087 | True | 0.635 |

The file has every field `t2_data.build` reads, and the soft labels normalise. The collection
was not launched.

## 5. Code changes

| file | change |
|---|---|
| `scripts/t2_train_snn_seq.py` | `--kd-teacher <mlp ckpt>`, `--kd-weight` (default off). The dataset loading is factored into `load_data(motion)` with identical behaviour; it also loads the teacher-input dataset and asserts sample alignment. `run_windows(..., return_hidden=False)` returns hidden rates when asked. Learned projections are added to Adam as a second param group (not clipped). KD MSE is logged per epoch (`hist["kd_mse"]`). The checkpoint gets `kd_teacher`, `kd_weight`, `kd_proj` only when KD is on. |
| `src/nmc/controllers/alif_fused.py` | `fused_lifnet_ticks(..., return_hidden=False)`. With True it additionally returns the hidden-layer spike trains; the default return value is unchanged. |
| `src/nmc/eval/energy_v2.py` | new `snn_direct_energy(...)` (direct-input + membrane-readout SNN, `hold_input` option). Nothing existing was changed. |
| `scripts/t2_collect.py` | `snn:` student spec (via the evaluator's `Student`), `--out`, student rate in the log. |
| `scripts/t2_energy_recost.py` (new) | `--measure` (spike counts, silent fractions, exactness checks, MLP r9 γ) → `spikes.json`. The default stage prices → `energy.md`, `energy.json`. |
| `scripts/t2_seeds_figure.py` (new) | `results.md` tables and `fig_seeds_energy.png` / `seeds_energy.gif` (42 KB). |
| `scripts/wsl_t2_seeds.sh`, `scripts/wsl_t2_kd.sh` (new) | training drivers. |

## 6. Verification

* **Default trainer path bit-identical** (`bitcheck_kd.txt`). The git-HEAD trainer and fused
  kernel were run twice (a determinism control), and the working tree once. Each run was 1 epoch
  on round 0, for two configs: the dm recipe, and the pure defaults (rate encoder, vote readout,
  carry).
  * HEAD vs HEAD: all state_dict tensors `torch.equal`, and identical loss / val / step-loss
    histories.
  * HEAD vs working tree: the same, for both configs.
  * The seed-1/2 trainings in batch 2 already used the edited file. They take the default path,
    so they are covered by this check.
* **KD path smoke** (round 0, 1 epoch): it runs, saves `kd_proj`, and logs `kd_mse`.
* **Energy model**: the E1 dense MLP (2037), dense twin (2012) and sparse twin (967) are
  reproduced and asserted by the script. `hold` exactness is checked as listed in §3.
* **S5 collector**: an offline replay through a fresh `Student` reproduces every executed
  action.
* **CPU budget.** At most 3 concurrent CPU processes throughout (the user's P1 job was running):
  3 GPU trainings at once, then a 2-worker eval plus 1 GPU job, then a 3-worker eval. All set to
  OMP / torch threads = 1.

## 7. Commands

```bash
# WSL, GPU (data at ~/t2data, cache ~/t2cache)
sed -i 's/\r$//' scripts/wsl_t2_seeds.sh scripts/wsl_t2_kd.sh
bash scripts/wsl_t2_seeds.sh      # seed 2 @ T=20,1; seeds 1,2 @ T=10,5 (3 jobs at a time)
bash scripts/wsl_t2_kd.sh         # KD @ T=20, T=5 (seed 0), sequential
NMC_T2_DATA=~/t2data NMC_T2_CACHE=~/t2cache python scripts/t2_energy_recost.py --measure

# Windows (nmc env), closed loop, appends to archive/T2_student_v2/eval_r3.csv (resumable)
C=assets/t2/carry
python scripts/t2_eval_students.py --students snn:$C/seq_T20_reset_dm_seed2.pt,snn:$C/seq_T10_reset_dm_seed1.pt,snn:$C/seq_T10_reset_dm_seed2.pt,snn:$C/seq_T5_reset_dm_seed1.pt,snn:$C/seq_T5_reset_dm_seed2.pt,snn:$C/seq_T1_reset_dm_seed2.pt --episodes 150 --workers 2 --tag r3
python scripts/t2_eval_students.py --students snn:$C/seq_T20_reset_dm_kd.pt,snn:$C/seq_T5_reset_dm_kd.pt --episodes 150 --workers 3 --tag r3
PYTHONIOENCODING=utf-8 python scripts/t2_energy_recost.py     # energy.md / energy.json
PYTHONIOENCODING=utf-8 python scripts/t2_seeds_figure.py      # results.md, fig + gif

# S5 smoke (2 episodes; not a collection)
python scripts/t2_collect.py --round 99 --beta 0 --episodes 2 --workers 1 \
    --student snn:assets/t2/carry/seq_T1_reset_dm.pt --out <scratch>/s5_smoke.npz
```

## 8. Files

| file | content |
|---|---|
| `results.md` | closed-loop tables (per student, per T, T contrasts, KD, fault families) |
| `energy.md`, `energy.json` | energy re-cost: activity, references, SNN rows, structural twin, closed-loop sensitivity, breakdown |
| `spikes.json`, `measure.log` | measured spike counts / silent fractions / exactness checks / MLP r9 γ |
| `seeds_energy.gif`, `fig_seeds_energy.png` | success vs T (per seed, mean ± SD, KD) and energy vs T |
| `bitcheck_kd.txt` | default-path bit-identity record (+ the driver script) |
| `s5_smoke.log` | S5 collector smoke test and replay check |
| `train_*.log`, `eval_seeds.log`, `eval_kd.log`, `wsl_*.log` | run logs |

The checkpoints are `assets/t2/carry/seq_T{20,1}_reset_dm_seed2.pt`,
`seq_T{10,5}_reset_dm_seed{1,2}.pt` and `seq_T{20,5}_reset_dm_kd.pt`.

## 9. What this means for the plan (D23)

* **S1 is closed.** The fix is direct input + membrane readout. TET and feature KD add nothing.
* The SNN is a robust ~73% student at any T ∈ [1, 20], 8 pts below the MLP. Training-seed
  variance (65–84%) is as large as the remaining gap, so any future arm needs ≥ 3 seeds, or
  paired evaluation of the same seeds, before a claim.
* **Next: S5**, on-policy DAgger with the SNN driving. The collector is ready; the natural driver
  is a T = 1–2 student (cheapest; success equal to the other T). Compass drift is the weakest
  family, which argues for S3 (event / motion input) after S5.
* **Energy claim for the thesis.**
  * Vs the MLP rows: 1.2× (T = 5–10) to 2.6× (T = 1) cheaper than a sparsity-exploiting
    low-bit MLP, *with the first-layer current held*.
  * Not cheaper than an equally sparse quantised twin of itself.
