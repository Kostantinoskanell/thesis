# 2026-12-14: T1-S S4. The spiking-adapter RMA arm crashed with "CUDA error: unknown error" in backward

**Symptom.** `t1s_tgrl.py --rma rma-snn-z16` (blind base `b_dsnn+nc`, 2048 envs, RMA env) died at its first PPO update
with `torch.AcceleratorError: CUDA error: unknown error` inside `loss.backward()`. Nothing was logged and no checkpoint
was written. The chain went on to the GRU arm, which runs.

**Likely cause** (not proven; the error is opaque under WSL). The RMA replay stepped the whole actor (ALIF adapter + 3 × 256
T = 2 spiking base + scan-free input) sequentially over 24 steps for 512 envs per minibatch. That is the largest autograd
graph in T1-S, with Isaac Lab resident on an 8 GB laptop GPU. The 512-env ROA smoke passed. An out-of-memory condition
surfacing as an unknown error is common in WSL.

**Fix.** The base actor is stateless (no carried state), so only the adapter needs sequential processing:
* `RMAStudent.replay_split` steps the adapter over the 24 steps, then runs the base once on the flattened (24·B) batch.
* CPU equivalence test against the sequential path: max |Δμ| 7e-7 (snn) and 5e-7 (gru); adapter and ROA losses are
  identical.
* `t1s_tgrl.py` uses it automatically for RMA actors with a stateless base.

**Recovery.** The arm is re-run by `scripts/t1s_s4b.sh` after the original chain finishes (same settings), followed by
the S4 screen.
* The GRU arm ran with the old sequential replay. The two are mathematically equal (test above), so the comparison
  is unaffected.
