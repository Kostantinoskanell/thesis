# T1C walker checks: progress and resume guide

Deadline: results by Wed 16 Dec 12:00 (supervisor meeting Thu 17 Dec). Nothing committed (main session commits).
Rule: one Isaac / GPU job at a time; CPU work <= 4 processes.

## Resume
* GPU chain (idempotent; C1 eval -> QAT self-distillation -> C3 int8 eval):
  `MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd ~; nohup setsid bash /mnt/c/Users/hapos/Desktop/thesis/scripts/t1c_chain.sh > /home/hapos/t1/t1c_chain.out 2>&1 < /dev/null & disown"`
  Check: `wsl.exe -e bash -lc "pgrep -fa 't1c_'; tail -3 ~/t1/t1c_chain.out"`. Logs `~/t1/t1c_{c1,qat,c3}.log`.
* Data: `assets/t1_terrain/t1c/{c1,qat,c3}/`.
* C4 (CPU): `python scripts/t1c_energy.py --out archive/T1C_walker_checks/c4_energy.json`.

## Log
| time (12-15) | event |
|---|---|
| 13:05 | Read T1 README / PROGRESS / code. Stock Go2 rough command ranges checked in the WSL Isaac Lab source (vx, vy U(-1,1); heading U(-pi,pi) -> yaw rate clip(0.5 err, +-1); resample 10 s; 2 % standing). |
| 13:10 | Integer model `src/nmc/fpga/dsnn_int.py` written; self-test: torch == numpy bit-exact; on random inputs int vs fake-quant MAE 0.0026, fake-quant vs float 0.149; no saturation at 32-bit state (max 28 bits, scan encoder). |
| 13:12 | C4 computed (`scripts/t1c_energy.py` -> `c4_energy.json`). |
| 13:15 | GPU smoke tests (seeds 1/2, 4 episodes, 150 steps): `t1c_eval.py` command mode + T1 mode + int8 arm + shadow, `t1c_qat_distill.py` 3 iterations: all exit 0. Clip renderer `t1c_clips.py` tested on the smoke trajectories. |
| 13:20 | PLAN.md written, sha256 434dd539...416d (`PLAN.sha256`). |
| 13:21 | GPU chain launched (`t1c_chain.sh`). |
| 13:28 | **C1 eval done** (3 arms x 2,080 episodes, about 2 min per arm). `t1c_analyze.py c1` -> `c1_results.md`, `c1_bar.csv`, `c1_cells.csv`, `c1_verdict.json`, `c1_tracking.png`. Bar: S_star 5/26 -> FAIL (yaw-rate error); p_mlp_ref 24/26. |
| 13:30-13:40 | Clips rendered (`t1c_clips.py`, 8 cells x S_star + teacher, k = 0) plus foot check and close-ups (`t1c_footcheck.py`, added because the overview strips are too coarse to show foot lift). Verdicts written in `clips/index_c1_7101.md`: gate FAIL (2/8 clips pass); the teacher shows the same skimming gait. |
| 13:36 | QAT run 1 crashed at iteration 50 (bake_qat deep-copy bug) and resumed; its on-policy MSE rose 0.027 -> 0.05. Stopped by me at iteration 76 (`kill` by PID; `pkill -f` inside `bash -lc` matches its own shell, so it did nothing). Data moved to `assets/t1_terrain/t1c/qat_run1_lr1e-4/`. |
| 13:42 | **PLAN amendment A1** (lr 1e-5 -> 1e-6, safe bake; the run-1 snapshot at iteration 50 becomes a descriptive arm), sha256 56957e04...377e (`PLAN_A1.sha256`). `t1c_chain2.sh` launched: QAT run 2, then the C3 eval. |
| 13:50 | Interim message sent to main. Debug-logs: `2026-12-15_t1c-{energy-attribution,qat-run1,teacher-yaw-dead-zone}.md`. |
| 14:04 | QAT run 2 done (150 iterations; on-policy MSE to float 0.027 -> 0.030, no improvement). |
| 14:11 | **C3 eval done** (5 arms x 160 episodes, 0 tracebacks). `t1c_analyze.py c3` -> `c3_results.md`: qat_int8 FAIL (stairs_up_15 -3 episodes), ptq_int8 FAIL (-2 episodes); all other cells 32/32 for every arm; paired CIs include 0. Energy at the int8 rates recomputed (`c4_energy.json`, 329.0 nJ). |
| 14:15 | Raw data copied to `data/`; README written; numbers re-checked against the raw CSVs. **T1C finished.** GPU idle. |
