# P1 — Powered paired re-test of online plasticity (sensor dropout 0.20)

**Date:** 2026-11-18 → 2026-11-25 · **Part of:** R1 review, Phase A · **Status:** core result done;
mechanism controls queued

![learning curves](learning_curves_sensor_0.2_P1core.gif)

## Why

The original M5/D19 comparisons evaluated **one** trained network on 10 seeds, unpaired. That
could only detect effects of ~13–20 points. The R1 review asked for a powered, paired design
before any plasticity claim (positive or null) goes into the thesis.

## Design

| item | setting |
|---|---|
| controllers | Frozen SNN · R-STDP SNN (η 0.05, TD third factor, input + readout plastic, anchor 0.005) · e-prop SNN (η 0.005, same TD third factor, input + readout plastic, anchor 0.005) |
| networks | 3 independently trained ALIF navigators (`assets/snn_seeds/snn_seed{0,1,2}.pt`) |
| units | 3 nets × 40 evaluation seeds = **120 units** |
| episodes | 30 consecutive adaptation episodes per unit; weights persist across episodes |
| fault | sensor dropout, 20% of the LiDAR, contiguous block, starting at 8 s of each episode |
| pairing | `env.reset(seed = seed·100 + ep)` identical for every controller → same layouts, same fault |
| total | 10,800 episodes |

**Analysis** (`scripts/powered_analysis.py`):
* paired t-test on unit means with Holm correction, plus Wilcoxon;
* TOST equivalence test at ±5 pts;
* early-vs-late difference-in-differences (DiD) learning test;
* GEE logistic `reached ~ controller × episode`, exchangeable within unit;
* failure composition;
* minimum detectable effect (MDE).

## Result

| controller | success (unit mean) | 95% CI |
|---|---|---|
| Frozen SNN | 17.5% | [16.1, 19.0] |
| R-STDP SNN | 18.0% | [16.8, 19.4] |
| **e-prop SNN** | **27.6%** | [26.2, 29.1] |

| paired comparison | Δ | 95% CI | Holm p | TOST ±5 |
|---|---|---|---|---|
| R-STDP − Frozen | +0.5 pts | [−1.0, +1.9] | 0.51 | **equivalent** (p < 1e-4) |
| e-prop − Frozen | **+10.1 pts** | [+8.4, +11.9] | < 1e-10 | — |
| e-prop − R-STDP | +9.6 pts | [+7.8, +11.5] | < 1e-10 | — |

* **Consistency:** the e-prop gain holds on all three networks (+7.9, +13.2, +9.2 pts).
* **Sensitivity:** MDE at 80% power is **2.8 pts**, against ~13–20 pts for the old design.
* **Learning over the block** (DiD vs frozen):
  * R-STDP: +2.7 pts [−0.4, +6.0], p = 0.09;
  * e-prop: +3.5 pts [−0.7, +7.8], p = 0.11.
  * The GEE interaction slopes are borderline (R-STDP p = 0.04, e-prop p = 0.05).

**Failure composition:**

| controller | reached | static coll. | dynamic coll. | fell | timeout |
|---|---|---|---|---|---|
| Frozen | 17.5% | 17.6% | 40.6% | 4.9% | 19.4% |
| R-STDP | 18.0% | 17.8% | 40.5% | 5.0% | 18.7% |
| e-prop | 27.6% | 20.5% | 36.0% | 3.9% | **12.0%** |

## Interpretation — what we can and cannot claim yet

1. **R-STDP is now a powered, equivalence-tested null.** Under this fault it is within ±5 pts
   of frozen (TOST). The earlier "no effect" conclusion is confirmed with real power.
2. **e-prop gives a large, highly significant, replicated gain.** This reverses the earlier
   underpowered verdict: D19 had seen +7.3 pts with MDE 8.5 and called it inconclusive.
3. **But the gain is present from the first adaptation episode** (≈25% vs 19% at episode 0)
   and does not clearly grow over the block. So it is **not** slow learning across episodes.
   Candidate mechanisms:
   * (a) fast adaptation within the episode after the fault;
   * (b) generic online fine-tuning unrelated to the fault;
   * (c) weight updates acting as perturbation noise that breaks stalls (timeouts drop
     19.4% → 12.0%).
4. **Ruled out: an implementation artefact.** The e-prop controller computes its own forward
   pass in numpy. On 400 dataset observations with the same seed it gives **100% the same
   actions and identical layer rates** as the frozen PyTorch network, so the difference comes
   from the weight updates.

## Mechanism controls (queued; run after M13/DR)

| control | what it tests | command |
|---|---|---|
| `e-prop shufTD SNN` | TD error replaced by a random draw from its own recent history (same magnitude, no timing) → noise vs credit assignment | `--controllers "e-prop shufTD SNN"` |
| `e-prop epreset SNN` | weights, traces and critic reset at every episode end → within-episode adaptation | `--controllers "e-prop epreset SNN"` |
| no fault | Frozen + e-prop with `--shift none` → fault-specific vs generic | `--shift none --severity 0 --controllers "Frozen SNN,e-prop SNN"` |
| readout-only e-prop | plasticity scope (M14) | `--controllers "e-prop readout SNN"` |

Each control appends to the same CSV and pairs on the same units. The thesis claim is worded
only after these four are in.

## Files

* `episodes_sensor_0.2_P1core.csv`: frozen snapshot of the 3-controller core (10,800 rows).
* `episodes_sensor_0.2.csv`: the live file; new arms are appended here.
* `analysis_sensor_0.2_P1core.md`: full statistics.
* `fig_forest_sensor_0.2_P1core.png`, `fig_learning_curves_sensor_0.2_P1core.png`,
  `learning_curves_sensor_0.2_P1core.gif`.
* `run_sensor_part1.log`, `run_sensor.log`: the run was interrupted at 157/360 tasks when the
  session closed on 2026-11-18, and resumed on 2026-11-25. The runner skips completed
  (controller, net, seed) tasks, so no episode was run twice.
* Code: `scripts/powered_retest.py`, `scripts/powered_analysis.py`,
  `src/nmc/controllers/eprop_controls.py`.
