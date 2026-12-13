# V3.1 progress (gated closed-loop ReS-RMA + safety trigger v2)

Env: `C:/Users/hapos/miniconda3/envs/nmc/python.exe`, `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src`,
repo-root cwd, Git Bash. **<= 10 workers** (CPU shared with the FPGA agent).

## Stages
- [x] 0a. Exploratory design probe (seeds 66900-66902): `design/probe_summary.txt` (logs/probe*.log)
- [x] 0b. Code: `src/nmc/controllers/rtma_closed_loop_gated.py`, `rtma_safety_v2.py`, `scripts/v31_*.py`;
      tests `tests/test_rtma_closed_loop_gated.py` 9/9 pass (`logs/tests.log`)
- [x] 0c. Bit-check 02:51-03:00: ALL OK (`bitcheck/bitcheck_result.txt`)
- [x] 0d. Pre-registration 2026-12-13 13:35:10, sha256 1e47f4dcbd0c085cb9459d8f5161d7b0c875cf8c9763ed6bfca1fe94a97f50e6
- [x] 1. Screening 13:35:24-14:57:48 (4860 units, 19,440 rows). choice.json 14:57:50, sha256 a98f34fb754d3c2c7861689192de985ccd7c8b478d210db4ee0864fe2a275d7c:
      CL-Heur-G h1 (leak 0.001, ev_n 1, holdoff 2.5 s), CL-SNN-G s1 (leak 0.006, deadband 1.0, ev_n 3, holdoff 1.0 s, psi_max 80)
- [x] 2a. Stage-2 calibration 14:58-15:11 (600 units, seeds 66000-66004) -> preregistration_stage2.json 15:11:17,
      sha256 b4ade7ad8e4ae5755bc5832a9b5718d03eeb4d10959e0c99f44478369bea66bd
- [x] 2b. Main evaluation d42 15:11-19:35 (8400 units) + oor 19:36-20:38 (3600 units), 48,000 rows, seeds 66100-66119;
      analysis 20:38 -> results/results.md, results.json, figures/fig_forest|fig_ablation|fig_diagnostics.png
- [x] 2c. Safety evaluation 20:39-22:09: mon 600 units, safe 1500, safe_d42 452; safety analyze 22:09 -> results/safety_results.{md,json},
      figures/fig_safety.png. Derived-rows check printed False (str-cast bug '0' vs '0.0'); value-level re-check
      scripts/v31_verify_derived.py -> results/derived_rows_verification.json: 1064/1064 identical, OK
- [x] 3. GIFs 22:11 (2 GIFs + psi traces, all replays match), logs/raw_sha256.txt 22:12, README.md; all locked hashes re-verified.
      DONE -- nothing left to run. Not committed (parent verifies and commits).

## Resume
```
cd C:/Users/hapos/Desktop/thesis; export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe; L=archive/V3_1_gated_closed_loop/logs
bash $L/chain_stage1.sh >> $L/chain_stage1.log 2>&1        # stage 1 (screen -> choose), resumable
bash $L/chain_stage2.sh >> $L/chain_stage2.log 2>&1        # stage 2+ (waits for choice.json): calib -> addendum ->
#   eval d42 -> eval oor -> analysis -> safety mon/safe/safe_d42 -> safety analyze -> gifs; every step resumable
```
Both chains were started with nohup at 13:35 / 13:38. After a laptop sleep: if `tasklist | grep python` is empty
and the heartbeat is stale, re-issue BOTH chain commands (chain 1 is a no-op once choice.json exists).
Every runner command is resumable (re-issue it; finished units are skipped, a truncated CSV tail is repaired). Check
alive: `cat $L/heartbeat.json` (time advancing) and `tasklist | grep python`. Never delete results/*.csv; never re-run
v31_prereg.py / v31_choose.py / the stage-2 addendum (they refuse to overwrite).

## Incidents
- 14:58: two chain-2 instances ran calibration in parallel for ~1 min (the first, launched 13:38 with nohup, was alive
  but waiting; a second was started by mistake). The second instance's process tree was killed at ~15:00. The CSV had
  no malformed lines; 68 keys were written twice and every duplicate is identical on all columns (deterministic
  replay); all consumers drop duplicates on (arm, cond, net, seed, ep), keeping the first.
