# 2026-11-27 — Golden model: int64 overflow in the int16 sanity preset; ThreshAdapt 16-bit deadband

**Context.** D1 integer golden model of SNN v2 (`src/nmc/fpga/fixed_point.py`, `archive/F1_fixed_point/`).

## 1. int64 overflow (bug, caught before any result was reported)

* **Symptom.** `test_toy_network_matches_float_reference_at_high_precision` failed: about 25 % of random
  inputs gave logit errors of ~3 % at the *high-precision* (int16) preset, while int8 looked fine.
  Spike trains were identical until one layer-0 neuron had membrane −15.3 (float) vs +4.3 (integer).
* **Cause.** The int16 preset used a 48-bit membrane and 24-bit leak coefficient. The leak product
  `BQ * M` needs 48 + 24 = 72 bits, and numpy int64 wraps silently. The int8/6/4 presets (32 + 16 bits)
  were never affected. The first open-loop sweep had an int16 row computed with the overflow;
  it was re-run.
* **Fix.** `build_params` now raises `ValueError` unless `mem_bits + leak_bits ≤ 62`, `out_bits ≤ 62`,
  `KA·A < 2^62` and the threshold fits the membrane width. The int16 preset became 40-bit membrane / 20-bit
  leak. A test checks that the guard fires.
* **Lesson.** A bit-exact reference written in a fixed-width language needs its own static overflow
  bounds. "Bigger widths = closer to float" is only true until the host integer type overflows.

## 2. ThreshAdapt leak deadband at 16-bit offset state (design finding)

* **Symptom.** With the integer rule fed the float model's own spike counts, the threshold offset
  error stayed at a constant ≈ 2⁻⁸ (median = max) instead of shrinking.
* **Cause.** The leak term `rsr(D, lam_shift)` (λ = 2⁻⁸) is 0 for |D| < 2⁷ LSB. Offsets with
  |dth| < 2⁻⁹ (Fd = 16) therefore never decay, and they settle at a rounding equilibrium instead of
  η z / λ. This is the same sub-LSB underflow as the int8 case (D28), only smaller.
* **Fix.** The default is now Fd = 24 (int24 offset register, error 7.6e-6). 16 bits + stochastic rounding
  gives 4.5e-4. 16-bit round-to-nearest is kept as a documented variant (error ≤ 2⁻⁸ ≈ 0.4 % of v_th).
* **Lesson.** Check every leak/decay term, not only the learning-rate step, for underflow.
