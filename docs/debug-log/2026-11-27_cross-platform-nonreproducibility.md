# 2026-11-27 — Archived PC-1 (Windows) episodes are not bit-reproducible on PC 2 (Linux)

**Found by:** the lead agent, weekend session W1, Step 0 verification.

**Symptom.**
* Re-running a frozen SNN v2 unit (net 1, seed 7000, sensor dropout 0.20, 30 eps; `scripts/p2_runner.py`)
  reproduced only 4/30 episodes of `archive/P2_snn_v2/episodes_sensor_0.2_pilot.csv`.
* A P1 unit (net 1, seed 7001; `scripts/powered_retest.py`, `Frozen SNN` + `e-prop SNN`) reproduced
  1/30 episodes per arm of `archive/P1_powered_retest/episodes_sensor_0.2_P1core.csv`.
* Re-running on PC 2 is itself deterministic (30/30 identical across runs).

**Diagnosis** (`archive/W1_weekend_2026-11-28/repro_check/mujoco_version_sweep.md`).
* torch build: CPU torch 2.15 vs CUDA torch 2.11 give identical trajectories → not torch.
* MuJoCo version: swept 3.2.7, 3.3.7, 3.4.0, 3.10.0–3.17.0, 4.0.1 (overlay installs on the same venv).
  3.11.0–3.17.0 are identical to each other (30/30), 3.10 and 4.0.1 differ, ≤ 3.4 differ more.
  **None** matches the archive beyond 5/30. Episode 0 is 347 steps on 3.11–3.17 vs 350 in the archive
  — the closest of all, so PC 1 most likely ran a 3.11–3.17 build.
* Remaining cause: platform floating point (Windows MSVC CRT vs Linux glibc `sin/cos/exp/sqrt`
  last-ulp differences, possibly SIMD code paths). Contact-rich legged dynamics amplify a 1-ulp
  difference into a different trajectory within seconds. Not fixable from Python.

**Fix / policy (decided autonomously 2026-11-27, revisit).**
* Pin MuJoCo **3.17.0** on PC 2 (`.venv`), the last 3.x, stable across seven releases.
* **Never pair PC-2 rows with archived PC-1 rows.** Every reference arm is re-run on PC 2 on the
  same units: Track A re-runs P1 `Frozen SNN` / `e-prop SNN` alongside the device arms
  (`archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv`); Track B re-runs Frozen and ThreshAdapt
  SNN v2 on the phase-1 units.
* The re-runs double as a **distributional replication** of P1 (+10.1) and P3 on new hardware.
* "Bit-identical defaults" (hard rule 5) is now checked **within PC 2**: a reference unit is
  re-run after any shared-module change and compared with its PC-2 baseline, not the archive.

**Lesson.** Bit-exact reproduction is a per-platform property. Record `mujoco.__version__`,
OS and CPU in every run json; the paired design must be generated on one machine.
