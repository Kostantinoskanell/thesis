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
