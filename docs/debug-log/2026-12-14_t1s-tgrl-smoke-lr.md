# 2026-12-14: T1-S teacher-guided RL smoke. lr 3e-4 breaks the distilled spiking actor on its first update; RMA init device bug

**Context.** Smoke test of `scripts/t1s_tgrl.py`: 512 envs, 3 iterations, init = pilot actor `p_dsnn+scan64+nc_s99`,
`--imit lagrange`, critic warm-up 1 iteration. S1 DAgger was sharing the GPU.

**Symptom 1.** (See the correction below for the imitation-MSE and fall numbers.) On the first iteration with actor updates (it 1):
* the mean KL(old || new) was **3.48**;
* the imitation MSE rose 0.21 → 0.57;
* student falls 0/12 → 23/38 episodes;
* the adaptive schedule dropped the lr to its floor (1e-5) within the iteration.

The parity mask was 0 (replay == rollout), so this is not the L9c replay-divergence bug.

**Cause.** The initial lr of 3e-4 (the rsl_rl MLP default range) is far too large for a distilled spiking actor.
Twenty minibatch steps at 3e-4 move the mean action by ≈ 0.19 per joint, against a policy std of 0.25. L9's spiking
PPO fine-tune used 3e-5.

**Fix.** Defaults `--lr 5e-5`, `--lr-min 1e-6`, `--lr-max 3e-4`. The KL-adaptive schedule (desired KL 0.01) can still
raise the lr.

**Symptom 2.** `--rma` crashed in `RMAStudent.init_from`: `torch.full` built the z-padding of `obs_mean / obs_std` on the
CPU while the actor was on CUDA. **Fix:** `device=v.device, dtype=v.dtype`. The CPU unit test could not catch this.

**Lesson.** When porting a PPO recipe from MLPs to a distilled SNN actor, start from the SNN's own fine-tuning lr
(L9) and watch the first-update KL in the smoke test. One iteration shows it.

## Follow-up (15:16): the sensitivity is a property of the T = 2 spiking actor, and it matters for int8 deployment
Setup: offline, random normalised inputs, 4096 samples, per-output-row symmetric weight quantisation.

| | mean \|Δμ\|, int8 | p99, int8 | MSE added, int8 | mean \|Δμ\|, int6 |
|---|---|---|---|---|
| direct SNN | 0.081 | 0.38 | ≈ 0.014 (its BC MSE is 0.031) | 0.13 |
| MLP | 0.014 | 0.05 | | 0.054 |

Cause: hidden neurons emit 0, 1 or 2 spikes per control step, so any change in the input current that crosses a
threshold moves the output by a whole readout weight.

Consequence: the F5-style int8 deployment of this actor needs **quantisation-aware fine-tuning** (fake-quant with
straight-through estimation in the last training stage) plus a closed-loop check of the integer model. Post-training
quantisation alone is not safe. This is tracked in PLAN §8.4 / the FPGA note.

## Correction (15:19): the imitation-MSE and fall jump at it 1 was NOT update damage
In the lr pilot at lr 1e-6, the policy barely moved (KL 3e-5), yet the numbers jumped exactly as in the smoke:

| | it 0 | it 1 | it 2 |
|---|---|---|---|
| imitation MSE | 0.21 | 0.64 | 0.61 |
| falls | 0/14 | 25/36 | 43/54 |

Iteration 0 covers the first 24 steps after a reset (standing-start states). From it 1 on, the robots are on
curriculum terrain (level ≈ 3.5), where the BC-only actor is poor and falls.

The KL numbers are genuine policy change: 3.5 at lr 3e-4, 0.92 at 5e-5, 3e-5 at 1e-6. That, together with the
perturbation test, still supports the fixed-lr change. But "the first update doubled the imitation error" was a
misreading of a state-distribution shift.

Lesson: compare RL diagnostics against a near-zero-lr run before attributing changes to the update.
