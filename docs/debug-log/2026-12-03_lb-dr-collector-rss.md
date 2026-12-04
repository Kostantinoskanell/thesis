# 2026-12-03 — L-B: per-shift Go2Batch groups cost 2.8–4.5 GB RSS per DR collector (one MjModel per group)

**Symptom.** The first version of `scripts/lb_collect_dr.py` (leg-weakness DR DAgger collection, 512 envs) split the
envs into 32 groups of 16, each a `Go2Batch` with its own shifted MjModel. Two collectors running side by side
showed 2.8 and 4.5 GB RSS, while the L-B budget was 5 GB in total (shared machine, three other tracks).

**Cause.** `Go2Batch` loads its own MjModel (Playground Go2 scene with meshes) and shares it across its envs, so a
per-env (or per-group) shift needs one model per shift. 32 models × ~100 MB plus the 512 MjData and the stored
rollouts.

**Fix.** Aborted the queue (exact PIDs), deleted all its outputs (data/lb_data, assets/lb_dr; logs kept in
`archive/LB_weak_leg/logs/dr_train_aborted_v1/`), and replaced the groups by `PerEnvShiftBatch`: ONE model; before
stepping env i, its actuator gain / bias / force-range rows (computed once with `mujoco_walker.apply_shift` on a
template copy) are written into the shared model. Every env now has its own DR draw (more diversity than 32 group
draws) and the collector needs ~1.5 GB. Test `tests/test_lb_adapt.py::test_per_env_shift_batch_applies_each_env_shift`:
with identical actions, each env's trajectory equals a separate `Go2Batch(shift)` bit for bit. (With the teacher in
the loop a 2e-10 difference appears because the batched NumPy matmul is batch-size dependent, not the physics.)
The DR / nominal-FT training was then run one job at a time (a fine-tune process holds 2.4–2.9 GB).

**Lesson.** On this machine a MuJoCo model is ~100 MB; never build one per env. Parameters that differ per env can be
swapped into a shared model inside the step loop.
