# 2026-12-16: I9. Why S_star wobbles in yaw: white, per-step threshold jitter on the hip-abduction outputs

Context: T1C C1 failed the spiking terrain walker S_star (`p_dsnn+scan64+nc`) on yaw (5/26 cells; p_mlp_ref 24/26).
I9 Steps 1-2 (`archive/I9_yaw_wobble/`, `step1_tables.md`, `step2_results.md`) looked for the cause. Step 2 used fresh
seeds 9101 / 9201, flat + rough_04, 6 commands, 16 episodes per cell, per-step logs; no training.

**What the error is (Step 1, T1C data).** Split per episode into a steady part (|mean wz - c|) and a fluctuating part:
* no turn commanded (flat + rough_04): S_star 0.061 rad/s = 0.017 steady + 0.045 fluctuating; teacher 0.035 =
  0.017 + 0.019. **The steady part is the same as the teacher's. The whole excess is within-episode fluctuation.**
* turning in place: the deficit is steady (gain 0.75 at +0.5, 0.90 at +1.0 on every terrain), not fluctuation.

**Where it comes from (Step 2).**
* Spectrum of (wz - c), no-turn cells: S_star has 6x the teacher's power above 4 Hz (0.0025 vs 0.0004 rad^2/s^2) and
  2-4x below 1.5 Hz. Broadband, not one gait-locked peak. S_star also steps faster (touch-down 2.1 Hz vs 1.5).
* Action error vs the teacher **on the same states** (offline shadows): rms 0.16-0.24, 3x p_mlp_ref's, and **nearly
  white** (lag-1 autocorrelation 0.24-0.30, decorrelated after 1 step; p_mlp_ref's error: 0.6, 2-2.5 steps). Relative
  to the teacher's action SD the hip-abduction error is the largest (0.48, vs 0.26-0.32 for thigh / calf).
* Discontinuity: a 0.003 perturbation of the normalised input moves S_star's action 6.5x more than p_mlp_ref's.
  Even CPU vs GPU float rounding flips single spikes (max action difference 0.097, mean 7e-7).
* Closed-loop interventions (same spawns):
  - hip-abduction outputs (4 joints) taken from the teacher: no-turn error 0.063 -> 0.042 (teacher 0.040), turn gain
    0.77 / 0.88 -> 1.01 / 0.99;
  - thigh + calf from the teacher: 0.056, turn gain fixed too;
  - scan input frozen after 2 s: unchanged (0.064). Encoder spike flips between steps: 0.3 %. **Not the encoder.**
  - yaw command x 1.3: wobble unchanged; turn gain 1.06 / 1.18. **The command input is not mis-scaled** (S_star's
    d action / d command is 0.94x the teacher's, cosine 0.99); the under-turn is a closed-loop gain deficit;
  - average of 16 input-dithered copies: wobble 0.063 -> 0.047, but turning in place at +0.5 collapses (gain 0.17).
    The same dither on p_mlp_ref changes nothing (control). S_star's smoothed policy has a stand-still basin;
  - true int8 (dsnn_int): same wobble (0.061); int8 adds its own white error (rms 0.10-0.14, lag-1 0.02).

**Conclusion.** The wobble is the T = 2, no-carry spiking net's per-step quantisation jitter: each control step is an
independent threshold decision, so action errors are large, white and uncorrelated in time. They hurt most on the 4
small hip-abduction actions, which set yaw. It is **not** the "sign-correlated error accumulation" of the I9
hypothesis (CRPI-style): the errors decorrelate after one step. It is also not the scan encoder or the command scaling.
Implication for fixes: a temporal low-pass (EMA / readout carry) attacks white jitter directly; a PI on the yaw
command can fix the steady under-turn but cannot remove > 4 Hz jitter. Step 3 tests this (PLAN locked 15 Dec 20:08).
