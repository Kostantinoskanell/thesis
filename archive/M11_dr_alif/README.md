# M11 — Domain-randomised frozen ALIF navigators (leave-one-family-out)

**Date:** 2026-11-18 · **Part of:** R1 review, Phase B · **Status:** trained (12 nets); closed-loop evaluation pending

![M11 validation curves](m11_val_acc.gif)

## Why

The R1 review identified this as the baseline every plasticity claim must beat. If a *frozen* network
trained on a distribution of sensor faults already handles a new fault, online plasticity
adds nothing. Recent work on test-time adaptation and in-context RL has the same baseline at
its centre: robustness from training-time randomisation versus adaptation at run time. So:

* **M10 (meta-learned rule)** must beat **both** the original frozen SNN **and** the M11 net
  on the *held-out* family.
* Leave-one-family-out keeps the test fair. Each net never sees the family it is tested on,
  exactly like M10, which meta-trains on bias / range / drift and is tested on dropout.

## Data

`scripts/m11_dr_data.py` augments the DAgger set `data/imitation_go2_dagger.npz`
(61,082 steps × 37-d obs).

Observation layout:

| index | content |
|---|---|
| 0–31 | 32 lidar rays, normalised by 8 m |
| 32, 33 | goal dx, goal dy |
| 34 | heading error |
| 35, 36 | vx, yaw rate |

Corruptions (one family per sample, p_clean = 0.25):

| family | corruption |
|---|---|
| dropout | contiguous ray block, fraction ~ U[0.10, 0.35], random start → 1.0 (reads max range = "nothing there", as in the env) |
| sensor_bias | b ~ U[0.5, 3] m: obs → max(obs − b/8, 0) |
| sensor_range | r ~ U[1.5, 6] m: obs > r/8 → 1 |
| goal_drift | δ ~ ±U[0.15, 1.2] rad added to the heading error (wrapped) |

* Labels (teacher actions) are unchanged. The teacher acted on the clean state, so this
  teaches the net to act correctly *despite* the fault.
* 3 corrupted copies per holdout → 183,246 samples per file. Four files, one per held-out family.

## Training

* `scripts/wsl_m11_train.sh [seed]`, run on the GPU (WSL `isaac` env).
* Same ALIF 73→512→512→64 recipe as M3 (T = 20), 9 epochs.
* 9 epochs over 3× data ≈ 27 original-data passes, comparable to M3's 25 epochs.
* Seeds 0, 1, 2.
* `scripts/train_snn_go2.py` gained a `--device` flag; checkpoints are saved on CPU.

## Validation accuracy

Final epoch. Measured on the **augmented** validation split, so it is harder than M3's clean 0.63.

| held-out family | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| dropout | 0.625 | 0.603 | 0.629 | 0.619 |
| sensor_bias | 0.603 | 0.596 | 0.599 | 0.599 |
| sensor_range | 0.597 | 0.553 | 0.610 | 0.587 |
| goal_drift | 0.587 | 0.588 | 0.605 | 0.593 |

* Imitation fit on corrupted inputs is within 1–8 pts of the clean M3 net.
* The capacity is enough to absorb the randomisation.
* `sensor_range` seed 1 dropped at the last epoch (0.578 → 0.553). It is kept as is: no
  cherry-picking, and the seed is reported.

Offline accuracy is not the metric. The test is closed loop.

## Next: closed-loop evaluation, same units as P1 (paired)

```
python scripts/powered_retest.py --shift sensor --severity 0.20 --seeds 40 \
    --controllers "DR SNN" --dr-holdout dropout
```

* Appends to `archive/P1_powered_retest/episodes_sensor_0.2.csv`.
* Each DR net *k* is paired with Frozen / R-STDP / e-prop net *k* on identical seeds and layouts.
* Analysis: `scripts/powered_analysis.py`.
* Also planned:
  * the sensor_bias holdout nets on the bias-3.0 P1 condition;
  * a no-shift check that DR costs nothing on clean inputs.

## Files

* `train_ho-<family>_seed<k>.log`: training logs.
* `train_ho-<family>/fig_snn_training_seed<k>.png`: per-run curves.
* `fig_m11_val_acc.png`, `m11_val_acc.gif`: summary (`scripts/m11_summary_figure.py`).
* Checkpoints: `assets/snn_dr/snn_dr_ho-<family>_seed<k>.pt`.

## Closed-loop result on the held-out family (P1 protocol, 2026-11-25)

Setup: sensor dropout 0.20, same 120 paired units as P1. Each DR net *k* (trained with
dropout **held out**) is paired with frozen net *k*.

| | success | Δ vs frozen | 95% CI | TOST ±5 |
|---|---|---|---|---|
| Frozen SNN | 17.5% | — | — | — |
| DR SNN (dropout held out) | 19.5% | +2.0 pts | [−0.1, +4.1] (p = 0.064) | equivalent |

Per net: −8.7, +11.5 and +3.2 pts, i.e. inconsistent.

**Reading.**
* Training on the *other* three fault families does not transfer reliably to an unseen fault
  family.
* This is the control the R1 review made mandatory. It makes the P1 e-prop gain
  (+10.1 pts on the same units) **5× larger than what domain randomisation buys**.
* e-prop's mechanism is still being dissected (P1 README).

Analysis: `archive/P1_powered_retest/analysis_sensor_0.2_M13DR.md`.
