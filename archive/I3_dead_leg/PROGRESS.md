# I3 dead-leg feasibility: progress and resume commands

All commands from the repo root in Git Bash:

```bash
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
```

Every step is resumable: re-running the same command skips finished jobs (append-only JSONL, one write per job, every
row carries `job_key` and `n_job`; torn or partial jobs are ignored by `load_rows` and re-run). CMA state is pickled
every generation, and PPO checkpoints are written every 20 iterations. Heartbeat: `logs/heartbeat.json`.

**Rule: one writer per JSONL file.** Concurrent runs write to different `results/confirm*.jsonl` files. The analysis
reads all of them.

| # | step | status | resume command |
|---|---|---|---|
| 0 | criterion fixed (`STAGE1_CRITERION.md`, mtime 22:51:23, sha in `.sha256` 22:51:27) | done 2026-12-13 | - |
| 1 | baselines Frozen / Heuristic-A / Oracle-A on the confirmation set -> `results/confirm.jsonl` | done 23:00 | `$PY scripts/i3_run.py --arms baseline --out archive/I3_dead_leg/results/confirm.jsonl --workers 8` |
| 2 | c1/c2 CMA-ES tuning (seeds 78000-78003), then c1 on the confirmation set (`confirm.jsonl`) | done 01:11 | `W=5 nohup bash archive/I3_dead_leg/logs/chain_c1.sh > /dev/null 2>&1 &` |
| 3 | c4 PPO fine-tune with RL dead, walkers s0-s2 (400 it each) | done 23:56 | `nohup bash archive/I3_dead_leg/logs/chain_c4.sh K RL 0.0 400 &` (K = 0, 1, 2) |
| 3b | c4 on the confirmation set -> `results/confirm_c4.jsonl` | done 00:52 | `nohup $PY scripts/i3_run.py --arms-json archive/I3_dead_leg/results/specs/c4_RL0.json --out archive/I3_dead_leg/results/confirm_c4.jsonl --workers 2 > archive/I3_dead_leg/logs/confirm_c4.log 2>&1 &` |
| 2w | c1w: c1 re-tuned with the progress-aware 'walk' objective (warm start = c1), 10 gens | done ~01:50 (confirm_c1w done) | `nohup $PY scripts/i3_tune_cross.py --targets RL_0.35,RL_0.2,RL_0.1,RL_0 --fitness walk --tag w --warm archive/I3_dead_leg/results/specs/c1_best.json --sigma0 0.5 --gens 10 --workers 4 >> archive/I3_dead_leg/logs/tune_cross_w.log 2>&1 &`, then `i3_run.py --arms-json .../specs/c1w_best.json --out .../confirm_c1w.jsonl` |
| 4 | c3 residual MLP (sep-CMA-ES, walk objective, base = c1, seeds 78200-78901), 150 -> 100 gens | done (100 gens; best = gen 0; confirm_c3 1,536 eps) | `nohup $PY scripts/i3_train_resid.py --name RLw --base c1 --fitness walk --popsize 16 --gens 100 --faults-per-gen 1 --val-every 10 --workers 8 >> archive/I3_dead_leg/logs/resid_RLw.log 2>&1 &` (resumes), then `i3_run.py --arms-json .../specs/c3_RLw.json --out .../confirm_c3.jsonl` |
| 4b | c1 ablation (posture only / command only) | done ~02:00 | `$PY scripts/i3_make_ablation.py; $PY scripts/i3_run.py --arms-json .../specs/c1_ablation.json --out .../confirm_abl.jsonl --faults RL_0.35,RL_0.2,RL_0.1,RL_0` |
| 5 | analysis / figures / GIFs (c1 gate GIFs + 3 comparison GIFs, video_gate.json) | done (final analysis incl. c3, logs/analysis_final.log) | `$PY scripts/i3_analysis.py`; `$PY scripts/i3_render.py ...` (see README) |

Log of interruptions:
* 2026-12-13 ~23:10 to 2026-12-14 00:41: the agent was paused by an API rate limit. The background jobs kept running,
  and none died (c4 finished; tuning reached gen 22/25).
* 00:43: the c4 confirmation run was first started on `confirm.jsonl`. It was stopped before it wrote any row (0 `Retrain`
  rows) and restarted on `confirm_c4.jsonl`, so it does not share a file with the c1 run.
* 01:15: the first c3 run (objective = success_up-based fitness) was stopped at generation 0 and set aside as
  `results/_aborted_resid_RL_successup_fitness/`. Reason: c1 and c4 showed that this objective rewards **standing
  still**. Under the L9b metric, a robot that does not move passes 8 of 16 commands (see README). All later
  optimisers use the progress-aware `walk` objective (`deadleg_core.episode_fitness(mode="walk")`). The
  criterion is unchanged.
* 01:22: c1w budget cut from 20 to 10 generations. Its walk score stayed flat (6-9 %) over generations 1-3.
* ~02:10: c3 restart with workers 4 -> 5 and budget 150 -> 100 generations (validation walk score flat over gens
  10-50; the best checkpoint was still gen 0 = the c1 base). 02:25: workers 5 -> 8 after the renders finished.
* ~02:25: the agent session ended and all python processes died (last heartbeat 02:24, `RLw gen 60/100`). 02:30: c3
  resumed from `results/resid_RLw/state.pkl` at gen 60 (no rows duplicated; CMA state is per generation).
