# M13 — Navigator timestep sweep (T = 5, 10 vs 20)

**Date:** 2026-11-18 → 2026-11-25 · **Status:** closed-loop result done; firing rates and the
membrane-carry follow-up pending

## Why

E1 showed that the SNN's energy is dominated by T = 20 ticks of neuron-state updates. With
the measured MLP sparsity, the T = 20 SNN loses to a fair zero-skipping QNN twin (E1c), so the
energy argument needs a smaller T. The question is whether it keeps working.

## Training

* Same ALIF 73→512→512→64 recipe and data as M3, 25 epochs, GPU.
* Script: `scripts/wsl_m13_tsweep.sh`.
* Checkpoints: `assets/snn_tsweep/snn_T{5,10}_seed{0,1,2}.pt`.

Validation accuracy (offline):

| T | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 20 (M3) | ≈ 0.63 | | |
| 10 | 0.615 | 0.621 | 0.611 |
| 5 | 0.576 | 0.569 | 0.564 |

## Closed loop (P1 protocol: dropout 0.20, 120 paired units, 30 episodes each)

| controller | success | Δ vs T = 20 frozen | 95% CI |
|---|---|---|---|
| Frozen SNN T = 20 | 17.5% | — | — |
| SNN T = 10 | 10.9% | **−6.6 pts** | [−8.1, −5.1] |
| SNN T = 5 | 4.0% | **−13.6 pts** | [−14.8, −12.3] |

**The loss is far larger than the offline accuracy suggests.** T = 10 loses only ~1 point of
validation accuracy but 38% of its closed-loop success. This is the closed-loop error
amplification described by Xu et al. (ICML 2026): small per-step action errors become
temporally correlated and compound.

## Consequences

1. **The navigation energy argument does not get T reduction for free.**
   * At T = 20 the SNN beats a dense int8 MLP (1.5–1.8×) but not a zero-skipping QNN twin
     (0.73–0.87×).
   * At T = 10 it would win on energy, but it is worse at the task.
   * The thesis must report energy **together with** task quality, as the Loihi-2 template
     does.
2. **Next test: carrying membrane state across decisions (CRPI-style).** This is the fix that
   made T = 1–3 walk in the locomotion layer (L8: T = 1 fails with reset but walks with carry).
   It needs sequence training of the navigator (truncated BPTT over consecutive decisions).
3. **To do:** run the T = 5 / 10 nets with `--shift none`, to separate generic degradation from
   fault sensitivity, and measure their closed-loop firing rates so the E1c T-rows use measured
   rates instead of extrapolated ones.

Analysis: `archive/P1_powered_retest/analysis_sensor_0.2_M13DR.md`
(+ `fig_forest_sensor_0.2_M13DR.png`).
