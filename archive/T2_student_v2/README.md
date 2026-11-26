# T2 — Student v2: fault-aware DAgger from the MPC teacher

**Date:** 2026-11-25 · **Status:** MLP student done (81% under faults). SNN student raised
from 54% to **≈ 73% at every T from 20 to 1** (3 training seeds each, ≈ −8 pts vs the MLP) by
direct input + membrane readout (`carry/`, `seeds_energy/`, R3 S1). Membrane carry across
decisions failed closed loop.

## Why

The A* teacher (72% success) capped every student at about 40–45%. T1 built a 98% MPC teacher.
T2 asks how much of that a LiDAR-only student can absorb, **including when its sensors fail**.

## Recipe

All from the 2025–2026 literature; see `archive/R2_literature_2026-11-25`.

1. **Clean labels, corrupted inputs.**
   * The teacher always labels from the true privileged state.
   * The student sees observations corrupted by one sampled fault per episode
     (`src/nmc/envs/faults.py`): dropout / bias / range / compass drift, p_none 0.2, random
     onset.
   * Precedents: TAME-Nav 2026; Sensor Dropout 2017.
2. **Soft labels.** KL to softmax(−Q/0.5) over the MPC's per-first-action costs, + 0.1 CE
   (Rusu et al. 2016 policy distillation).
3. **DAgger with a β schedule.**
   * Round 0 is teacher-driven (150 episodes; each one is re-corrupted twice offline with
     fresh faults).
   * Rounds 1–2: β = 0.5 and 0.25.
   * Rounds 3–9: student-driven (β = 0), 100 episodes each.
   * Total: 10 rounds, 348k labelled steps.
4. **ON/OFF LiDAR motion channels** (ablation). An event-camera-like change over 0.16 s, so a
   reactive student can perceive obstacle motion (Hart et al. 2021: missing velocity hurts
   dynamic avoidance).

## Data collection: student driving alone, faults on, teacher labelling

| round | driving student | success |
|---|---|---|
| 3 | MLP r2 | 47% |
| 4 | MLP r3 + motion | 58% |
| 5 | r4 + motion | 69% |
| 6 | r5 + motion | 77% |
| 7 | r6 + motion | 63% |
| 8 | r7 + motion | 79% |
| 9 | r8 + motion | 80% |

Round 3 exposed the classic covariate shift: 88% offline accuracy, but the student agreed with
the teacher on only 46% of the steps it drove itself.

## Paired closed-loop evaluation

Setup:
* 150 seeds (30000+); each seed has one fixed fault, identical for all students; identical
  layouts.
* Script: `scripts/t2_eval_students.py`; data: `eval_r3.csv`.

| student | success | 95% Wilson | none | dropout | bias | range | drift |
|---|---|---|---|---|---|---|---|
| old MLP (A* teacher, M2) | 43% | 35–51 | 50 | 41 | 29 | 37 | 57 |
| old SNN (A* teacher, M3) | 40% | 33–48 | 47 | 32 | 31 | 37 | 54 |
| MLP r2 (β-mixed rounds only) | 50% | 42–58 | 50 | 56 | 40 | 58 | 50 |
| MLP r3 | 65% | 57–72 | 62 | 76 | 54 | 79 | 61 |
| MLP r3 + motion | 70% | 62–77 | 68 | 74 | 69 | 79 | 64 |
| MLP r6 + motion | 76% | 69–82 | 82 | 79 | 66 | 79 | 75 |
| **MLP r9 + motion** | **81%** | 74–87 | 85 | 76 | 80 | 68 | 93 |
| **SNN (ALIF T = 20, all rounds, no motion)** | **54%** | 46–62 | 53 | 65 | 49 | 32 | 64 |
| SNN + motion channels | 51% | 43–59 | 59 | 56 | 29 | 42 | 71 |

Spike rates (mean hidden-layer rate):

| student | rate |
|---|---|
| old SNN | 1.57% |
| new SNN | 2.78% |
| new SNN + motion | 3.08% |

New SNN vs old SNN on the same seeds: 43 episodes won where the old one failed, 22 lost
(exact McNemar p ≈ 0.01).

## Update: fixing the spiking student (`carry/README.md`)

Same data, same paired 150 faulted seeds. Full table with CIs in `carry/results.md`.

| SNN student (no motion input) | T | success | Δ vs old SNN 54% | Δ vs MLP r9 81% | hidden rate |
|---|---|---|---|---|---|
| old: Bernoulli rate input, spike-count vote | 20 | 54.0% | — | −27.3 | 0.028 |
| **direct analog input + membrane readout, reset** (2 seeds) | 20 | **74.0 / 76.0%** | +20 / +22 | −7.3 [−15.0, +0.3] / −5.3 [−12.7, +2.0] | 0.009 |
| same | 10 / 5 / 2 | 72.7 / 65.3 / 72.7% | +19 / +11 / +19 | −9 / −16 / −9 | 0.02 / 0.05 / 0.10 |
| same (2 seeds) | **1** | **78.7 / 68.0%** | +25 / +14 | **−2.7 [−8.8, +3.5]** / −13.3 | 0.10 |
| membrane + adaptation carried across decisions | 20 / 10 / 5 | 13 / 5 / 0% | −37 … −51 | | |
| direct + membrane, carried | 20 / 10 / 5 / 1 | 53 / 49 / 46 / 35% | −1 … −19 | | |

1. **The gap came from the encoder and the readout, not from too little training.** Training the
   old recipe longer makes it worse (34%). Its loss was barely below a uniform output (0.29 vs
   0.33), and its spike-count votes were tied in 36–59% of decisions.
2. **Direct input + membrane readout** makes offline accuracy independent of T (0.71 at every T
   from 20 to 1). So M13's "lower T costs 7–14 pts" was mostly Bernoulli encoder noise.
3. **Carrying the state across decisions fails closed loop.**
   * Carrying the ALIF adaptation silences the vote output (62–84% of decisions), and silence
     decodes to "forward" into walls.
   * Carrying the membrane only looks better offline but copies the previous action
     (copycat / causal confusion): −19 to −43 pts closed loop.
   * The principled remedy is DAgger collected with the carry student driving (R3 S5). Not
     tried yet.
4. **Weakest fault family for the new SNN: compass drift** (61–82% vs 93% for the MLP).
5. **Seed replication (`seeds_energy/README.md`): 3 training seeds per T.**

   | T | mean ± SD | per seed | Δ vs MLP r9 [paired 95% CI] |
   |---|---|---|---|
   | 20 | 73.6 ± 2.7% | 74.0 / 76.0 / 70.7 | −7.8 [−13.8, −1.6] |
   | 10 | 72.7 ± 7.3% | 72.7 / 65.3 / 80.0 | −8.7 [−14.2, −2.9] |
   | 5 | 73.6 ± 9.5% | 65.3 / 71.3 / 84.0 | −7.8 [−13.3, −2.2] |
   | 1 | 72.9 ± 5.4% | 78.7 / 68.0 / 72.0 | −8.4 [−14.0, −2.7] |

   * **T does not matter** (all contrasts within ±1 pt).
   * **The seed spread (65–84%) is as large as the remaining gap.**
   * **The earlier "T = 1 matches the MLP" (78.7%) was a lucky seed and does not replicate.**
   * Compass drift accounts for about half of the remaining gap.
   * MLP-feature KD (λ = 1) did not help and made the net fire more; TET did not help either.
     S1 = direct input + membrane readout only.
6. **Energy** (`seeds_energy/energy.md`).
   * The direct input is constant across ticks (verified bitwise), so the layer-1 current can be
     computed once per decision and held.
   * With the hold, the SNN costs 935 / 800 / 801 / 365 nJ per decision at T = 20 / 10 / 5 / 1.
     The dense int8 MLP costs 2037 nJ and the sparse MLP / QNN twin about 951–980 nJ, so
     T ≤ 10 is 1.2–2.7× cheaper.
   * Without the hold the SNN loses at T ≥ 10.
   * **Honest limit:** an equally sparse quantised twin of the same network is cheaper at every T
     (0.54–0.98×). The saving comes from activation sparsity (70–89% of layer-1 units silent),
     not from spiking itself.
7. **Caveats.**
   * At T = 1 with reset there are no temporal dynamics: it is a binary-activation network.
   * The analog first layer is a dense multiply-accumulate (41 × 512), so E1 energy must be
     re-costed before any energy claim.

## Update: S5, SNN-driven DAgger (`s5_dagger/README.md`)

* Three DAgger rounds driven by the spiking student itself (T = 5, 3 seeds, MPC labels,
  fine-tune per round) take the SNN from 73.6 ± 9.5% to **77.3 ± 2.4%** (round 2: 78.7 ± 1.3%).
* The gain is +3.8 [−0.2, +7.8] pts, short of the plan's +5. About half of it is reproduced by
  the same extra epochs without new data: S5 − control = +2.0 [−1.6, +5.6].
* The gap to the MLP r9 is now −4.0 [−9.6, +1.6], no longer significant.
* Compass drift 63 → 76%; sensor bias 80 → 70%.
* The carry student driving its own rounds: 46 → 61%, +20 pts over its no-new-data control.
  It is still 17 pts below reset.

## Update: S3, event-style motion input (`s3_events/README.md`)

T = 5, 3 seeds per arm, paired 150 faulted seeds.

| motion input | success (3 seeds) | Δ vs no motion |
|---|---|---|
| none (S1) | 73.6 ± 9.5% | — |
| dense ON/OFF Δ, analog | 76.7 ± 3.7% | +3.1 [−0.9, +7.3] |
| **sigma-delta events (θ = 0.01)** | **78.2 ± 3.8%** | **+4.7 [+0.2, +8.9]**; dynamic collisions −18% |
| ego-motion-cancelled events (our efference-copy idea) | 74.4 ± 3.0% | +0.9 |
| + 8 LGMD looming sectors | 72.4 ± 6.4% | −1.1 |
| **sigma-delta + 2 SNN-driven DAgger rounds** | **80.9 ± 1.4%** | vs MLP r9: **−0.4 [−5.8, +5.1]** |

* **The efference-copy idea fails on real 32-ray scans.** Occlusion edges cannot be predicted
  at sub-ray accuracy with 11.25° spacing. Masking them hides the moving obstacle, and the
  cancelled stream is fragile to sensor bias. It is a negative result
  (`docs/debug-log/2026-11-26_ego-cancel-toy-vs-real-lidar.md`).
* **Caveats.**
  * Arm c was picked among four on the same evaluation seeds, so its +4.7 should be read
    with that in mind. Over training seeds no CI excludes 0.
  * As in S5, part of the DAgger gain comes from the extra epochs: vs the no-new-data
    control, +1.6 [−1.8, +4.9].
  * Dynamic collisions are still 25.7 vs 21 per 150 for the MLP.
* **SNN v2 candidate:** direct input + sigma-delta motion events + membrane readout, T = 5,
  reset, 2 SNN-driven DAgger rounds (`assets/t2/s3/s5/seq_T5_reset_dm_sd*_s5r2.pt`).

## Reading (original run, before the S1 fix)

1. **The teacher was the bottleneck.** Under faults, the same MLP architecture goes from 43% to
   **81%** with the MPC teacher and fault-aware DAgger. Student-driven rounds contributed most
   of the gain (50% → 65% after the first β = 0 round).
2. **Motion channels help the MLP** (+5 pts at r3, mostly under sensor bias) but **not the SNN**
   as currently encoded. Rate-coding a small change signal at ≤ 0.2 spikes/tick is probably
   too noisy. An event-style (TTFS or threshold-crossing) encoding is the natural fix.
3. **The SNN student lags the MLP by 27 pts** (offline accuracy 0.63 vs ≈ 0.76).
   * Candidate causes: under-training (12 epochs on 436k samples) and closed-loop error
     amplification.
   * Both are being tested in `carry/`: longer training, plus membrane-state carry across
     decisions, the fix that made T = 1–3 walk in L8.
4. **The SNN now fires more** (2.8% vs 1.6%). The E1 energy rows must be recomputed for
   whichever student becomes the thesis navigator.

## Files

| what | where |
|---|---|
| data | `data/t2/round0..9.npz` (git-ignored) |
| students | `assets/t2/mlp_r*.pt`, `assets/t2/snn_*_seed0.pt` |
| logs | `collect_round*.log`, `train_mlp_r*.log`, `train_snn_*.log`, `chain_*.log`, `eval_*.log` |
| code | `scripts/t2_collect.py`, `t2_data.py`, `t2_train_mlp.py`, `t2_train_snn.py`, `t2_eval_students.py`, `t2_dagger_chain.sh`, `wsl_t2_snn.sh` |

![T2 summary](t2_summary.gif)

*To do: a side-by-side episode render
(old SNN vs new MLP vs new SNN), once the SNN student is final.*
