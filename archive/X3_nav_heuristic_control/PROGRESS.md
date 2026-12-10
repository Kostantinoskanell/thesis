# X3 progress (heuristic-estimator control for D42 navigation spiking RMA)

Env: `C:/Users/hapos/miniconda3/envs/nmc/python.exe`, `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`, repo root cwd.
PC: Windows, MuJoCo 3.10.0, torch 2.13.0+cpu, numpy 2.4.6 (= D42's PC 1). i7-13700H, laptop on battery:
measured throughput in the runner ~1 unit (4 eps)/s with 14 workers.

## Stages
- [x] 0. Code: `src/nmc/controllers/rtma_heuristic.py` (new, additive; subclass of RTMAController, `act()` not overridden)
- [x] 1. Exploratory feature probe (seeds 64900-64901, ReS-RMA-v2 behaviour policy): `scripts/x3_probe.py` -> `design/feature_probe.npz`
      Spot bit-check: ReS-RMA-v2 lidar_yaw_pos net0 seed63000, 4/4 rows identical to D42 (all columns).
- [x] 2. Probe analysis -> `design/probe_summary.txt` (s_y=+1, k_y=1, tau_l=0.02 fixed; grid centred)
- [x] 3. Pre-registration written 2026-12-10 13:58:58, sha256 cb54a966de549576e06d13f47a3c03d6aa8ec9ee04a17b0e51204228a179bcc2
- [x] 4. Bit-check 13:54-13:57: 168/168 rows identical for Frozen, ReS-RMA-v2, Oracle-TM and Oracle-TM-sub (`bitcheck/bitcheck_result.txt`, ALL OK)
- [x] 5. Screening 13:58:59-14:32:11 (1890 units, 7560 rows). choice.json written 14:32:22: c5 (k_s 1.15, lam_s 0, tau_y 0.08, k_l 1), sha256 d7f70516f713bce52f97ea69d69847fdbe414f09e4db909d791b2207c1a8783a
- [ ] 6. Evaluation (seeds 63000-63019, 14 conds, 4 eps) â€” resumable
- [x] 7. Analysis (`results/results.md|json`), figures, GIFs (6/6 replays match), README.md — DONE 2026-12-10 ~15:40. Nothing left running.

## Resume
(updated at each stage boundary). Throughput ~1 unit (4 eps)/s with 14 workers.
Check alive: `tail logs/<stage>.log` advancing and python processes present (`tasklist | grep python`).
If dead, re-issue the same command (resumable, skips finished units, repairs truncated tail):
```
cd C:/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
$PY scripts/x3_runner.py screen --workers 14 >> archive/X3_nav_heuristic_control/logs/screen.log 2>&1      # stage 5
$PY scripts/x3_choose.py | tee archive/X3_nav_heuristic_control/logs/choose.log                           # once, after screen complete
$PY scripts/x3_runner.py eval --block primary --workers 14 >> archive/X3_nav_heuristic_control/logs/eval_primary.log 2>&1   # stage 6
$PY scripts/x3_runner.py eval --block optional --workers 14 >> archive/X3_nav_heuristic_control/logs/eval_optional.log 2>&1 # stage 6b
$PY scripts/x3_analysis.py                                                                                 # stage 7
```
Never delete results/*.csv; never re-run x3_prereg.py / x3_choose.py (they refuse to overwrite).
