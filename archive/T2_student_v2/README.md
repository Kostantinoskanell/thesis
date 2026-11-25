# T2 — Student v2: fault-aware DAgger from the MPC teacher

**Date:** 2026-11-25 · **Status:** MLP student done (81% under faults); SNN student 54%,
fidelity / membrane-carry work in progress (`carry/`)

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

## Reading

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
