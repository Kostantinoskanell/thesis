# Ceiling test: how much of the sensor-dropout loss can be recovered at all?

## Question

All online learners (R-STDP, e-prop, online MLP) recovered essentially none of
the success lost to sensor dropout. Two explanations are possible: the dropout
destroys information that no learner could recover (nothing to gain), or
headroom exists and the learners fail to reach it. This test separates them by
training networks offline on the shifted sensor and measuring what they reach.

## Method (screen-level)

- Shift: sensor dropout 0.20, 6 contiguous dead beams from beam 8 (read as max
  range), onset t = 0.5 s; same seeding as M5 (`seed*100+ep`).
- "Retrained" networks: the existing 61,082-step DAgger dataset with the env's
  own dead-beam rule applied to the stored LiDAR observations
  (`scripts/ceiling_make_masked_data.py`), then the standard MLP / ALIF-SNN
  training recipes (`train_mlp_go2.py`, `train_snn_go2.py`, seed 0).
- Evaluation: `scripts/ceiling_eval.py`, 5 seeds x 15 episodes per cell.

## Result

| variant | success under the shift | success without the shift |
|---|---|---|
| Frozen MLP (original) | 20.0% +/- 15.6% | 45.3% +/- 5.6% |
| Frozen SNN (original) | 20.0% +/- 17.6% | 42.7% +/- 12.1% |
| MLP retrained on the shifted sensor | 40.0% +/- 8.2% | 30.7% +/- 13.8% |
| SNN retrained on the shifted sensor | 37.3% +/- 15.3% | 36.0% +/- 16.1% |

Under the shift, retraining recovers about three quarters of the lost success
(MLP +20.0 pts, Welch p = 0.044; SNN +17.3 pts, p = 0.137; both uncorrected).

## What this does and does not show

- **Headroom exists.** The dropout does not remove so much information that
  performance is unrecoverable: a network that has seen the faulty sensor
  reaches roughly 37-40%, against 43-45% before the fault. The online learners'
  lack of recovery is therefore about how they learn (a scalar TD reward, about
  30 episodes, safe learning rates that are tiny), not about information loss.
- **It is an upper bound that online learners cannot reach as tested.** The
  retrained networks used the privileged A* teacher's action labels and knew
  exactly which beams fail. An online learner has only a reward signal. The
  gap may partly reflect the missing supervision, not only a weak rule.
- **Screen-level evidence only.** 75 episodes per cell, seed-to-seed SD of
  8-17 points. The SNN difference is not significant on its own, and the
  ceiling was measured for a single training seed per network.
- **Approximation.** The masked states are those visited without the fault; a
  full DAgger under the shift would visit somewhat different states.
- **Not free.** Retrained networks score lower without the shift (MLP 30.7% vs
  45.3%), so this is a trade-off, not a strictly better policy.

## Next step this motivates

A learner that receives a denser, more informative adaptation signal than the
scalar TD error (for example progress toward the goal, or a few labelled
corrections) has a measurable target to reach, about 37-40% on this shift.
