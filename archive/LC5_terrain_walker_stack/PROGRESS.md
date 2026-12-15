# L-C5 progress (resume guide + log)

**Resume:** `bash archive/LC5_terrain_walker_stack/run_all.sh >> archive/LC5_terrain_walker_stack/logs/bulk.log 2>&1`
Finished units are files in `results/units/` (atomic rename); unfinished ones are simply re-run (deterministic).

| time (EET, 15 Dec) | event |
|---|---|
| ~13:08 | read L-C / L-C2 / L-C3 / L-C4 / T1 READMEs, lc_core, T1 bridge, debug-log 2026-12-14 |
| ~13:12 | found: data/l9_final and data/lc2_final not on this PC -> baseline = assets/lrtma/t2c_sp_s{k} |
| ~13:13 | `scripts/lc5_core.py`; parity S_star arena model vs unchanged bridge: max abs dqpos = 0.0 (300 steps) |
| ~13:14 | command check (`results/cmdcheck.json`): + wz = left for both walkers |
| ~13:15 | smoke test, 12 GIFs in `smoke/` (seeds 179900-179903), strips viewed; fixed a recursion bug in my L9 env factory (my own code, before any data) |
| ~13:20 | throughput pilot (`pilot/`, seeds 178000+/179000+, 6 workers): a 1.1, b 1.7, c 3.3 s/episode |
| ~13:22 | coordinator: baseline caveat prominent, add archived L-C/L-C2 rows, c2 descriptive -> added teacher anchor arm t_teacher (descriptive) |
| ~13:25 | PLAN.md frozen, sha256 in PLAN.sha256; bulk run started (`run_all.sh`) |
| ~13:48 | 100/600 nominal units done (24 min, ~4 units/min; 6 workers slower than pilot: c ~150 s/unit); clips success/failure rendered by rule, replays MATCH |
| ~14:23 | 303/600 nominal units (blocks 0-19 done); speed rose to ~8 units/min once the CPU freed up |
| 15:02 | nominal 600/600 units done (98.6 min) |
| 15:08 | robustness 48/48 units done; `[run_all] DONE`; 648 unit files, 16200 rows, 0 duplicates, 0 .part files |
| 15:09 | `lc5_analysis.py` -> results/analysis.{json,md}, episodes.csv; clips re-rendered by the PLAN §6 rule, 7/7 replays MATCH, strips viewed |
| 15:15 | weak-leg diagnostic (`lc5_weakdiag.py`): S_star's RL torque saturates 0.13 % of ticks under the fault |
| 15:20 | figures; numbers re-checked against episodes.csv (independent pandas pass); README |
| 15:25 | README written; PLAN hash + all 19 planned code/checkpoint hashes re-verified unchanged; task complete (nothing committed) |
