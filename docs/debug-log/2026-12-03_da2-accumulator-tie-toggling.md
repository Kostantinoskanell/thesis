# 2026-12-03 — D-A2: accumulate-then-write "≥ ½ step" rule toggles ±1 pulse every decision on the tie

**Found by:** Track D-A2, from the write-pulse side-car after the A1/A2 runs and during A3
(`archive/DA2_accumulate_write/`).

**Symptom.** The buffered arms issued *more* device pulses than the per-update stochastic-rounding
(SR) arms they were meant to improve:
* A1 (L16 realistic): 3.9×10⁶ vs 1.3×10⁶ pulses on the input layer per unit;
* A3 (L16 linear, noiseless): 3.1×10⁸, i.e. 235× the SR arm, ≈ 280 pulses per synapse per episode,
  close to one per decision.

The A3 tasks also ran ≈ 20 % slower. `accmax` in the weight logs was exactly 0.5.

**Cause.**
* The pre-registered rule (D26) fires when |acc| ≥ θ with θ = ½ step and carries the nominal amount.
* In a fixed-point buffer (LSB 2⁻⁹ step) the value ±0.5 is exactly representable. A buffer at +0.5
  fires +1 and lands on −0.5, which fires −1 at the next decision and lands on +0.5 again.
* Typical e-prop updates are ≪ 1 LSB, and the SR into the buffer rounds them to 0 most of the
  time, so nothing knocks the buffer off the tie.
* On the noiseless linear device each toggle is exactly reversible, so the weight flips between two
  adjacent levels every decision. On realistic devices c2c noise and the nonlinear step break the
  cycle sooner (3× traffic).

**Fix (additive).**
* New token `gt`: fire only when |acc| > θ. Default "≥" unchanged, so the pre-registered arms are
  reproducible.
* Unit test `tests/test_eprop_device_acc.py::test_tie_toggling_and_strict_fix` documents both.
* A strict-threshold re-run of the L16 arms was pre-registered as **amendment 1**
  (`preregistration_amendment1.json`, frozen before its episodes) and labelled
  post-hoc-motivated / secondary.

**Lesson.** A threshold-with-carry quantiser needs a half-open interval (or a dead zone) so that the
residual after a write cannot itself satisfy the threshold. Check write-traffic counters, not only
success, before calling a hardware scheme "cheap".

**Update (same day, after amendment 1 ran; correction of the cause above).** The exact tie is only
a small part of the problem.
* The strict `gt` arms (120 units each) keep the gain (88–89 %) but cut the traffic by only 7–24 %.
* The general cause is **threshold ping-pong**. With θ = ½ and nominal carry, the residual left
  after any write lies within a few LSB of the opposite threshold. Per-decision updates are about
  0.7 LSB and change sign with the TD error, so the reverse write follows almost at once.
* Measured on screening unit net 0 seed 6000 (`scripts/da2_pingpong_diag.py`, `pingpong_diag.log`):
  * 88–99 % of writes reverse the previous one;
  * θ = 1 (hysteresis: the residual after a write is ≈ 0) removes it, with 0–0.6 % reversals and
    18–6000× fewer writes.
* θ = 1 is untested for the closed-loop gain and is the recommended next arm.
* Lesson revised: a threshold-with-carry quantiser needs **hysteresis** (θ ≥ 1 step, or a dead
  zone), not just a half-open interval.

**Update 2 (2026-12-04, amendment 2, 120 units per arm; `archive/DA2_accumulate_write/amend2/`).**
The θ = 1 recommendation above was wrong on both counts.
* Over 30 episodes, θ = 1 still has 86 % reversing writes (A1: 89 %). It only makes writes about 4×
  rarer. The 0–0.6 % reversal rate came from a 400-decision screening window with almost no writes.
* θ = 1 loses most of the gain: 38 % vs 95 % retained (A7 − A1 = −5.8 pts, p 2e-8).

The θ = ½ "ping-pong" is useful dither for learning on 16-level devices, not a defect to remove.
The real trade-off is write energy/endurance against gain.

Lesson: never extrapolate a write-statistics diagnosis from a few hundred decisions of one
screening unit. It must be measured over the full adaptation run before a design recommendation.
