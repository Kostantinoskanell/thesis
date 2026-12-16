# I8 progress (resume notes)

Env for every command (repo root, Git Bash):
`OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src C:/Users/hapos/miniconda3/envs/nmc/python.exe ...`
At most 6 worker processes. No GPU.

## Done
- 15 Dec 19:40: timing smoke (AV runner on this laptop).
- Seed scan: 84xxx rejected (LC2); **eval seeds 113000–113039** fresh (`seed_scan.json`, `logs/seed_scan*.log`).
- New code:
  - `src/nmc/controllers/scan_tracker.py`, `src/nmc/controllers/observable_mpc.py`;
  - `scripts/i8_{runner,tune,analysis,figures,gifs,checks,lock,seed_scan}.py`;
  - `tests/test_i8_tracker.py` (2/2 pass).
- Debug log: `docs/debug-log/2026-12-15_i8-crlf-hash-check.md`.
- 15 Dec 19:45–20:20: tracker tuning on pilot seeds 84904–84909.
  - Logs: `results/tune/log_*.npy` (24).
  - Grid of 36 configs: `results/tune/grid.json`, chosen config in `tracker_params.json`.
  - Chosen: q 0.5, sig1 0.35, n_confirm 2, coast 0.8 s.
- (API pause 20:20 → 00:00.)
- 16 Dec 00:00–00:10:
  - oracle_check: MPC-oracle ≡ MPC-T1, 30/30 rows (`results/oracle_check/identity.json`);
  - pilot (seed 84902, 10 eps): `results/pilot/`.
- **16 Dec 00:10: PLAN locked** (`PLAN.sha256`, PLAN.md sha `9b95853b…2666`); `.gitattributes` pins the I8 files.
- **16 Dec 00:10: eval launched**: 1800 units (phase 1 = 1640 units, then MPC-vis 160), 6 workers, log
  `logs/eval.log`.

## Running
- `i8_runner.py --exp eval` (detached, `nohup`). Rows in `results/eval/episodes.jsonl`, tracker records in
  `results/eval/track/`.

## How to resume (after sleep / crash)
- Check whether it is still running: `tasklist | grep python` and the tail of `logs/eval.log`.
- If not running, restart. It skips finished units:
  `nohup <env> python scripts/i8_runner.py --exp eval --workers 6 >> archive/I8_observable_velocity_mpc/logs/eval.log 2>&1 &`
- Interim: `python scripts/i8_analysis.py --interim && python scripts/i8_figures.py --interim`.
- After eval: `i8_analysis.py`, `i8_figures.py`, `i8_gifs.py pick`, `i8_gifs.py render`. Then look at every strip and
  write the README.

## Log
- 16 Dec 00:45: amendment A1 (analysis UTF-8 fix + amendment-aware lock check in the runner; see PLAN.md).
- 16 Dec 01:55: 252/1800 units. First interim look at 6 seeds (descriptive, nothing changed):
  - ρ(obs): none ≈ 1.0, fast ≈ 0.46, pursuer inconclusive (T1's own R is only ~11 %), crowd ≈ 0.78.
  - Exploratory `scripts/i8_explore.py` (not pre-registered):
    - in obs/PA moving collisions the impacting mover was tracked and confirmed for the whole last 1 s, with a median
      velocity error < 0.03 m/s;
    - on fast movers the error spikes for ~0.5 s after the ×5 onset and has a heavy tail (bounces, births).
    - The MPC-vis arm (phase 2) will tell whether late visibility explains the fast-mover gap.
- 16 Dec 03:56 → 04:57: runner stopped cleanly at 751/1800 (shell closed); resumed at 04:57 with 6 workers (skipped 751 finished units).
- 16 Dec 09:07: **1800/1800 units (54,000 episodes) COMPLETE** (exit 0).
- 16 Dec 09:08–09:12: final `i8_analysis.py`, `i8_figures.py`, `i8_gifs.py pick` + `render` (**32/32** replay checks PASS); all 7 unique contact strips inspected visually; `README.md` written and `IDEA_BUCKET.md` updated.
  - **Final verdict (40 seeds): CONTINUE** (`H1` supported 3/4: `none 0.98`, `crowd 0.77`, `pursuer 0.86`; `fast_movers 0.45` inconclusive). `MPC-vis` achieves `ρ = 0.92` on `fast_movers` (vs. `MPC-PA 0.48`), proving KF lag on the ×5 jump/bounces — not visibility — drives the fast-mover gap. **I8 COMPLETE** (uncommitted per PLAN).
