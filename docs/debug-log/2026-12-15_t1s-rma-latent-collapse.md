# 2026-12-15: T1-S S4. The ROA latent collapsed, so the spiking-adapter question is not answered

**Setup** (PLAN §8.4 + amendments).
* Blind spiking base `b_dsnn+nc` (from S1) + 16-d latent z.
* Privileged encoder (friction, mass offset, noise-free height scan, foot contacts) → z.
* Adapter (spiking ALIF bipolar, or GRU) → ẑ.
* ROA loss: ‖ẑ − sg z‖² + λ_r ‖z − sg ẑ‖², λ_r ramped 0 → 1.
* Envs acting on ẑ ramped to 50 %.
* Base lr 1e-5; adapter / encoder lr 1e-3; 300 iterations; `T1-Go2-Rough-RMA-v0`.

**Result** (quick screen, 16 episodes per cell):

| arm | flat | rough_04 | slope_up_20 | stairs_up_10 | stairs_up_15 |
|---|---|---|---|---|---|
| b-rma-snn | 1 | 1 | 1 | 1 | 0.06 |
| b-rma-gru | 1 | 1 | 1 | 1 | 0.06 |
| b-plain | 1 | 1 | 1 | 1 | 0.06 |
| start (S1 blind) | 1 | 1 | 1 | 1 | 0.00 |

The three arms are indistinguishable.

**Why: latent collapse.**
* The adapter-regression MSE was 0.032 at it 0, 4e-5 by it 60, and 0.0 from it 240, while the privileged inputs vary
  across envs (friction 0.3–1.25, mass offset, terrain). ẑ can match z this exactly only if z is (nearly) input-
  independent.
* The base's z-input weights ended at mean |w| 0.0011, against 0.033 for its proprio inputs: the base ignores z.

Mechanism (the known ROA failure mode): z starts unused (zero weights; the base is distilled without z, and the RL lr is
small), so the RL gradient keeping z informative is tiny. The regulariser and the adapter loss are both minimised by a
constant z, and the encoder at lr 1e-3 gets there within ≈ 60 iterations.

**Consequence.**
* H4 (adapter helps / spiking vs GRU estimator) is expected to be null, and *uninformative* about spiking estimators.
* The final evaluation keeps the S4 arms as pre-registered, and H4 is reported with this caveat.
* The planned friction sweep is dropped: with a collapsed latent it can only compare plain against plain.

**What would be needed.**
* Standard two-phase RMA: train the teacher-level base *with* z from scratch, so the policy depends on z, then fit
  the adapter.
* Or ROA with the regulariser held at 0 until the base uses z (monitor ‖w_z‖ and Var(z)), plus a larger base lr.

Neither was feasible in the remaining budget.
