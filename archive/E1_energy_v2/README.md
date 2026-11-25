# E1 — Navigation-layer energy, model v2 (memory + precision)

**Date:** 2026-11-18 · **Part of:** R1 thesis review, Phase A · **Status:** done (analytical; FPGA measurement pending)

![energy v2](energy_v2.gif)

## Why this was redone

M6 reported "SNN 10.4× cheaper per op / 2.4× per decision" using Horowitz 45 nm **arithmetic-only**
fp32 prices. The R1 review flagged three gaps, each of which the recent literature identifies
as the usual source of overstated SNN energy claims:

1. **Memory traffic ignored.** Weight, state and accumulator reads/writes cost 10–100× an
   add (Horowitz 2014; Dampfhoffer et al. 2023; Lemaire et al. 2022).
2. **Unfair precision.** An fp32 MLP was compared with an SNN priced at fp32 ACs. A deployed
   MLP is int8, and an int8 MAC (0.23 pJ) is cheaper than an fp32 add (0.9 pJ).
3. **Neuron-state updates ignored.** An ALIF neuron updates two state variables every tick
   (T = 20), whether or not it spikes.

## Method

* `src/nmc/eval/energy_v2.py` is the energy model. It covers:
  * Horowitz 45 nm arithmetic: int8 ADD 0.03 / MUL 0.2, int16 0.05 / 0.8, int32 0.1 / 3.1, fp32 0.9 / 3.7 pJ.
  * SRAM priced per 64-bit access, log-linearly interpolated over 8 KB → 10 pJ, 32 KB → 20 pJ and 1 MB → 100 pJ.
  * DRAM at 640 pJ per 32 bits.
* `scripts/energy_v2.py` re-measures the Frozen SNN's per-layer firing rates on 24 closed-loop
  episodes (sensor dropout 0.20, 3 seeds × 8 episodes, as in M6) → `rates.json`.
* The model then prices both networks under 7 accounting scenarios, from M6's (row 1) to a
  DRAM-streamed worst case.
* **Fairness check (E1b, `quant_check.md`).** The int8 rows are only valid if int8 doesn't
  break the controllers. Closed-loop paired check, 4 seeds × 20 episodes per cell:

  | network | no shift | dropout 0.20 |
  |---|---|---|
  | MLP | −3.7 pts (p = 0.57) | +3.7 pts (p = 0.06) |
  | SNN | +1.3 pts (p = 0.82) | +3.7 pts (p = 0.39) |

  No collapse in any cell, so the int8 rows stand.

## Measured activity

Mean spikes per neuron per tick:

| layer | encoder | hidden-1 | hidden-2 | readout |
|---|---|---|---|---|
| rate | 6.06% | 1.61% | 1.47% | 0.78% |

* Activation sparsity is 98.5%.
* Per decision: 139,140 SynOps vs 283,648 MLP MACs (**0.49×**, i.e. about half as many
  operations, not 10× fewer).
* Spikes per synapse per inference = **0.42**. That is inside Dampfhoffer's break-even band
  (0.15–1.38), so the SNN advantage is **not** guaranteed by sparsity alone.
* The per-tick rates (1.5–1.6%) are far below Yan et al. 2024's ~5–7% threshold. The spiking
  itself is efficient; the cost comes from T = 20 and the state updates.

## Result

Energy per decision in nJ; ratio = MLP / SNN, >1 means the SNN is cheaper.

| scenario | MLP | SNN | ratio |
|---|---|---|---|
| v1: fp32 arithmetic only (published M6) | 1322 | 549 | 2.41× |
| fp32 + SRAM | 16137 | 8765 | 1.84× |
| fp32 + SRAM, state in registers | 16137 | 8316 | 1.94× |
| **int8, SRAM** (fair, deployable) | **2037** | **1327** | **1.53×** |
| **int8, SNN state in registers** (FPGA-like) | **2037** | **1110** | **1.84×** |
| int8, accumulators read-modify-write in SRAM per SynOp | 2037 | 2719 | **0.75× (MLP cheaper)** |
| int8, weights streamed from DRAM | 45643 | 22570 | 2.02× |

What-if: shrinking T with the per-tick rates held fixed (optimistic). T = 10 → 3.1–3.7×,
T = 5 → 6.1–7.3×. Full table in `results.md`.

## Interpretation (what goes in the thesis)

* **The headline changes.** Under fair int8 accounting with memory, the SNN navigator is
  **~1.5–1.8× cheaper per decision** than the int8 MLP, not 10.4×. M6's 10.4× was a per-op
  ratio at fp32 and should not be quoted as a system claim.
* **The advantage depends on the architecture.** Whether neuron state and membrane
  accumulators live in registers / BRAM-adjacent flip-flops or in SRAM decides whether the SNN
  wins or loses (1.84× vs 0.75×). This makes the FPGA design choice, state in PL registers or
  LUTRAM, part of the thesis argument rather than an implementation detail.
* **T is the biggest lever.** Energy scales ~linearly with T because state updates dominate.
  The extrapolation assumes rates stay fixed, which is unlikely, so it is not a result.
  → **M13 launched**: ALIF navigators retrained at T = 5 and T = 10 (seeds 0, 1; GPU;
  `scripts/wsl_m13_tsweep.sh`) to *measure* the success-vs-energy trade-off in closed loop.
* **These numbers are still analytical (45 nm).** The FPGA chapter must replace them with a
  measured INA228 number at the DC input, per inference, with idle power subtracted.

## Files

| file | content |
|---|---|
| `results.md` | full generated report: NeuroBench metrics, break-even checks, 7 scenarios, T sweep |
| `fig_energy_v2.png`, `energy_v2.gif` | grouped bars per scenario (log scale), GIF builds row by row |
| `rates.json` | measured firing rates |
| `quant_check.md`, `quant_check.log` | E1b int8 closed-loop check |
| `energy_v2.log` | run log |

Code: `src/nmc/eval/energy_v2.py`, `scripts/energy_v2.py`, `scripts/quant_check.py`.

## References

Horowitz ISSCC 2014; Dampfhoffer et al. IEEE TETCI 2023 ("Are SNNs really more energy-efficient
than ANNs?"); Yan et al. 2024 (SNN vs quantised ANN energy break-even); Lemaire et al. 2022
(analytical SNN energy with memory); Yik et al. Nature Communications 2025 (NeuroBench). See
`docs/references/sota_review_2026-11.md`.

## E1c — QNN twin (Yan et al. TCAD 2026)

**Date:** 2026-11-25 · **Status:** done (analytical, pure arithmetic on `rates.json`; no simulation)

![QNN twin](qnn_twin.gif)

**Why.** Yan, Bai, Tang & Wong (arXiv:2409.08290 v6, accepted IEEE TCAD) argue that an SNN with
T timesteps carries at most ~log2(T+1) bits per activation. The fair baseline is therefore a
*QNN twin*: the same weights precision with B = ceil(log2(T+1))-bit activations (T = 1/2/5/10/20
→ 1/2/3/4/5 bits), not an int8 or fp32 MLP. Their headline: at T = 5 an SNN must average below
~5.7% spike rate to beat its twin (4-bit weights, N_src = 4096, twin sparsity γ = 0.8,
Loihi-like NoC).

**Model** (`qnn_twin_energy`, `snn_breakeven_rate`, `yan_neuron_energy` in
`src/nmc/eval/energy_v2.py`; report generated by `scripts/energy_v2_qnn.py` → `qnn_twin.md`):

* The twin has the int8 MLP's shape (283,648 weights incl. the value head), int8 weights and
  B-bit hidden activations.
* B×8 multiply priced at 0.2 pJ × (B−1)/7 (adder rows of an array multiplier). At B = 1 the
  MAC is just an accumulate. Accumulation is int32, as in all int8 rows.
* Weights are fetched from SRAM per used MAC; activations are moved at B bits.
* γ = zero-skipping sparsity of the twin. It is swept over 0 / 0.5 / 0.8 because the MLP's
  ReLU sparsity is not measured.
* The SNN uses the unchanged int8 scenarios, with rates held at the measured T = 20 per-tick
  values. That is **optimistic for small T**. A spike-count-conserving bound (0.419
  spikes/synapse/decision, rate = 0.419/T) is shown alongside.

| T | B | int8 MLP | QNN twin | SNN state SRAM (rates held) | SNN state regs (rates held) | break-even s* vs dense twin (SRAM / regs) | s* vs γ=0.8 twin (SRAM) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 2037 | 1979 | 66 | 56 | 79.6% / 80.0% | 20.2% |
| 2 | 2 | 2037 | 1987 | 133 | 111 | 39.7% / 40.1% | 9.8% |
| 5 | 3 | 2037 | 1996 | 332 | 278 | 15.6% / 16.0% | 3.6% |
| 10 | 4 | 2037 | 2004 | 664 | 555 | 7.5% / 8.0% | 1.5% |
| 20 | 5 | 2037 | 2012 | 1327 | 1110 | 3.5% / 3.9% | 0.46% |

Energies are nJ per decision. Measured synapse-weighted presynaptic rate of the T = 20 net:
**2.09%**.

**Findings**

* **The twin barely helps in our memory model.** 97% of its energy is int8 weight fetches
  (6.8 pJ each from a 278 KB SRAM). Shrinking activations to B bits saves only 1–3% against the
  int8 MLP.
* **T = 20 (the deployed net).** The SNN still beats the dense twin, **1.52× (state in SRAM) /
  1.81× (registers)**: 2.09% < s* = 3.5% / 3.9%.
* **The T = 20 win is fragile.** The SNN ties with a zero-skipping twin at γ = 0.37 (SRAM) /
  0.48 (registers). If the int8 MLP's ReLU outputs are sparser than ~40–50% *and* the hardware
  skips zeros, the twin wins. At Yan's γ = 0.8 it wins clearly (s* = 0.46%).
* **Smaller T is where the SNN's advantage would be decisive** (s* = 15.6% at T = 5), *if* a
  T = 5 net fires at no more than ~2–8% per tick. Even with spike count conserved (8.4% at
  T = 5), the SNN beats the dense twin at every T (1.7–1.9×). It loses to a γ = 0.8 twin at
  every T.
* **Yan's 5.7% versus our 15.6% at T = 5.**
  * Our re-implementation of their per-neuron equations reproduces 5.7%, with their unprinted
    SRAM weight energy calibrated to 0.14 pJ per 4-bit weight. It also reproduces their
    weight-energy sensitivity (5.4–6.0% vs their 5.4–6.1%).
  * Their break-even is set by NoC movement *per bit*: sparse spike events cost 3.0 pJ/bit/hop,
    dense B-bit activations 0.25 pJ/bit, and local weights are cheap.
  * Ours is a single-chip accelerator dominated by ~7 pJ weight fetches. Plugging our
    weight-fetch energy into their equations gives 15.5%, which matches ours.
  * So the threshold is a property of the memory system, not of the network.
* **Placeholders.**
  * The closed-loop rates of the M13 T = 5 / T = 10 networks
    (`assets/snn_tsweep/snn_T{5,10}_seed{0,1,2}.pt`) are **not measured yet**. Save them as
    `rates_T5.json` / `rates_T10.json` and re-run `scripts/energy_v2_qnn.py`. The "measured at
    this T" column then fills in.
  * The MLP's ReLU sparsity (γ) also needs measuring. It decides the T = 20 verdict.

| file | content |
|---|---|
| `qnn_twin.md`, `qnn_twin.log` | full E1c report: assumptions, energies, break-even table, MUL sensitivity, Yan reproduction |
| `fig_qnn_twin.png`, `qnn_twin.gif` | energy vs T, and break-even rate vs T with the measured rate and Yan's 5.7% |

Code: `src/nmc/eval/energy_v2.py` (`twin_bits`, `mul_pj_bx8`, `qnn_twin_energy`,
`snn_breakeven_rate`, `yan_neuron_energy`, `yan_breakeven`), `scripts/energy_v2_qnn.py`.

### E1c addendum — measured MLP sparsity decides the T = 20 verdict (2026-11-25)

**Measurement.** The frozen MLP (`assets/mlp_frozen_go2.pt`) was forward-passed on all
61,082 DAgger observations (`data/imitation_go2_dagger.npz`). ReLU zero fraction:

| layer | zero fraction (γ) |
|---|---|
| hidden-1 | 0.582 |
| hidden-2 | 0.541 |
| mean | **0.561** |

Per-sample range is 0.45–0.65. These are training-distribution states, not closed-loop
shifted ones, so treat γ as an approximation.

**Energy per decision**, with a QNN twin that skips zero activations at γ = 0.56
(SNN rows hold the measured T = 20 per-tick rates):

| T | sparse twin (nJ) | SNN, state in SRAM (nJ) | SNN, state in registers (nJ) | SNN advantage |
|---|---|---|---|---|
| 20 | 967 | 1327 | 1110 | **0.73× / 0.87× — the SNN loses** |
| 10 | 963 | 664 | 555 | 1.45× / 1.73× |
| 5 | 959 | 332 | 278 | 2.9× / 3.4× |

**Honest reading.**
* Against a fair, sparsity-exploiting low-bit ANN, the current T = 20 navigator is **not**
  more energy-efficient.
* The SNN's energy case therefore rests on **reducing T** (M13). The rows for T < 20 hold
  per-tick rates fixed, so they are a hypothesis until the M13 T = 5 / 10 nets' closed-loop
  rates are measured.
* Zero-skipping in the twin needs the same kind of sparse, event-driven datapath the SNN
  uses. A dense int8 MLP accelerator gets the γ = 0 rows instead, where the T = 20 SNN still
  wins 1.52× / 1.81×.
* The thesis must state which hardware assumption each number uses.
