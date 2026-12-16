# 2026-12-15 — I10: dense-twin distillation overfit and requantisation bias overflow

**Context.** I10 (archive/I10_activity_power) needs a dense int8 MLP with S_star's exact layout as the power
comparator (PLAN design D3). It is distilled on CPU from closed-loop observations of the integer S_star
(36 MuJoCo episodes, seeds 102000-102083) and quantised to int8 weights / uint7 ReLU activations.

**Symptoms.**
1. With 20,000 Adam steps (batch 512) the held-out MSE (test episodes, seeds 101000-101031) was lowest at ~2,000 steps
   (0.056) and then rose to 0.077 while the training MSE kept falling: overfitting to 18k training frames.
2. `DenseInt` aborted: a scaled bias `round(b / a_out * 2^S)` reached 1.37e12 > 2^31. The requantisation shift S was
   chosen only from the multipliers (largest S with every Q < 2^23); one layer had small multipliers, so S became large
   and the bias term overflowed the int32 word the IP loads.

**Fix (before any dense HLS / power run).**
* 3,000 steps + weight decay 1e-4 (cosine lr). Final: action MAE vs integer S_star 0.172 (int vs float 0.0096).
* `DenseInt.shift_for(q, b)` takes the largest S with every multiplier < 2^23 AND every scaled bias < 2^30.
  Shifts became S1..S4 = 27, 26, 26, 27; SD = 24.
* Bit-exact g++ C-sim of `fpga/hls/i10/dense_core.cpp` against `DenseInt.forward`: 2,464 frames, 0 mismatching words.

**Why it does not matter for the result.** The dense twin is a power load, not a walker: what matters for switching
activity is that its ReLU activations are realistic (nonzero fraction on the power window 0.44 / 0.60 / 0.73 / 0.67
for h1..h4, no saturation at 127). Its imitation quality (MAE 0.17 per joint) is reported as descriptive only.
