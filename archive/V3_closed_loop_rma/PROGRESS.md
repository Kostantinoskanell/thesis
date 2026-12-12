# V3 progress (closed-loop predictive-coding RMA, LiDAR yaw)

Env: `C:/Users/hapos/miniconda3/envs/nmc/python.exe`, `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`, repo root cwd.
PC: Windows 11, MuJoCo 3.10.0 (= D42 / X3 platform), 20 logical cores -> 14 workers.

## Stages
- [x] 0a. Code: `src/nmc/controllers/rtma_closed_loop.py`, `scripts/v3_runner.py`, `tests/test_rtma_closed_loop.py` (7/7 pass, `logs/tests.log`)
- [x] 0b. Bit-check 19:31-19:34: ALL OK, 168/168 rows identical for Frozen, ReS-RMA-v2 (D42), Heuristic-Paths, Oracle-Paths (X3), CL-Heur-OL, CL-SNN-OL
- [x] 0c. Exploratory probe 19:35-19:37 (seeds 65900-65901) -> `design/probe_summary.txt`: lag_comp fixed False
- [x] 0d. Pre-registration 19:39:25, sha256 d5be43206b6ebe5cb4b1990bf85a6a19cdc4881490852ac01400c1d1c212bbb3
- [x] 1. Screening 19:39:30-21:25:15 (8580 units, 34,320 rows). choice.json 21:25 (sha256 307815f58a7e1793233b79ed8c4ceb04557af3a108246f51184be2cec684d7a7): CL-Heur c7 (k_i 0.2, deadband 2, psi_max 180, leak 0), CL-SNN c0 (k_i 0.1, deadband 0.5, psi_max 90, leak 0)
- [x] 2. Evaluation: d42 21:25:31-21:50:28 (1680 units), oor 21:50-22:14:28 (2160), dose 22:14:30-22:18:35 (360); stage-4 calibration 22:18:36-22:33:40 (900 units, seeds 65000-65004)
- [x] 3. Analysis (`results/results.md|json`), figures, GIFs 23:52-23:55 (36/36 replays match, `gifs/replay_check.json`)
- [x] 4. Safety trigger: addendum `preregistration_stage4.json` 23:52:03 (sha256 9b67c5616e77a8cd3765fb313fcbdf47f5cc2ae5d34f3b7d5da9fcdc25df5d44), then mon 23:52-00:43 (2700 units), safe 00:43-01:36 (2580 units), analyze 01:36 (`results/safety_results.md|json`, `figures/fig_safety.png`). Monitor rows = stage-2 CL rows 2400/2400.
- [x] 5. README.md written 01:45 (2026-12-13); `logs/raw_sha256.txt` hashes of all result CSVs/JSON/GIFs; both preregs re-verified unchanged.
- [ ] 6. (parent session) PLAN Stage-5 bookkeeping outside the archive: ROADMAP row, DIARY_SHORT line, debug-log, IDEA_BUCKET I6/I4 status; commit.

**STATUS: ALL EXPERIMENT STAGES DONE. Nothing needs resuming.** The commands below are only for reproduction.

## Resume
```
cd C:/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
L=archive/V3_closed_loop_rma/logs
$PY scripts/v3_runner.py screen --workers 14 >> $L/screen.log 2>&1                 # stage 1 (resumable)
$PY scripts/v3_choose.py | tee $L/choose.log                                       # once, after screen complete
$PY scripts/v3_runner.py eval --block d42  --workers 14 >> $L/eval_d42.log 2>&1    # stage 2 (resumable)
$PY scripts/v3_runner.py eval --block oor  --workers 14 >> $L/eval_oor.log 2>&1
$PY scripts/v3_runner.py eval --block dose --workers 14 >> $L/eval_dose.log 2>&1
$PY scripts/v3_analysis.py > $L/analysis.log 2>&1 && $PY scripts/v3_gifs.py > $L/gifs.log 2>&1   # stage 3
```
Unattended chain (started 19:50): `bash archive/V3_closed_loop_rma/logs/chain_stage1to2.sh` waits for the screen,
then runs choose -> eval d42 -> oor -> dose -> `scripts/v3_safety.py calib` (log `logs/chain_stage1to2.log`). After a
laptop sleep / reboot: first re-issue the screen command above if the screen is not done, then re-run the chain script
(every step skips finished work; the choose step is skipped when choice.json exists).
Stage 4: the addendum is written (never re-run it). Resume with `bash archive/V3_closed_loop_rma/logs/chain_stage4.sh >
$L/chain_stage4.log 2>&1` (mon -> safe -> analyze; resumable).

All runner commands are resumable (re-issue the same command; finished units are skipped, a truncated CSV tail is
repaired, a half-written unit only appends its missing episodes). Check alive: `cat $L/heartbeat.json` (time
advancing) and `tasklist | grep python`. If the laptop slept and the python processes are gone, re-issue the command
of the current stage. Never delete results/*.csv; never re-run v3_prereg.py / v3_choose.py (they refuse to overwrite).
