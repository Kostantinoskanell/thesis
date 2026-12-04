# 2026-12-04: M12f — more training on DAgger data lowers agreement with T1 on fresh episodes; unhandled "no candidate" branch

**Track:** M12f (`archive/M12f_imitation_fidelity/`).

## Symptom

* All 48 grid nets (2 inputs × 8 recipes × 3 seeds) agree with T1 *less* than Frozen SNN v2 on the fixed unseen
  validation set: −1.9 to −4.7 pts overall, −0.0 to −2.6 pts at TTC < 2 s (confirmation half).
* 16 epochs is worse than 4.
* The M12p r0 nets (1 epoch on the base rounds + teacher-driven mover data) are +3–5 pts *above* Frozen.

## Cause (exploratory diagnosis, `analysis/diag_train_vs_val.txt`)

* The grid nets fit their training rounds better. On a student-driven M12p round, agreement goes 0.60 → 0.76.
  Validation agreement falls (0.754 → 0.711), equally on T1-driven and SNN-driven validation states.
* The 2,400 student-driven DAgger episodes are learned, but the labels do not generalise. A likely mechanism,
  untested: T1 labels student-visited states with re-plans that keep T1's own warm start and hysteresis from a
  trajectory it did not execute. These labels are less consistent across episodes, so longer training memorises
  episode-specific labels.
* M12p's T2 trainer had silently avoided this. Its best-validation-epoch selection picked epoch 0 every time,
  which amounts to early stopping.
* Separately, `m12f_choose.py final` assumed that a stage-A recipe r* exists. With no admissible cell it would
  have built stage-B cells for r* = None.

## Fix / what was done

* No rule change. The pre-registered rule stopped the track: no admissible cell, margin failed, no closed loop.
* The choose script got a guard for r* = None (B cells skipped). The original is archived as
  `logs/m12f_choose.py.prereg_locked`.

## Lesson

* "Best val epoch" in the T2 trainer is doing real work. When comparing training recipes, either keep it or
  measure on an unseen fixed set, as here.
* More DAgger data is not automatically better when the expert's labels on off-trajectory states are noisy.
* Code paths for "no candidate passes" must be tested before the prereg is locked.
