# 2026-12-03 — L-C: `lc_run.py` workers leak ~18 MB per episode (OOM); `max_tasks_per_child` fix hangs on Python 3.11

**Symptom.** The pre-registered L-C evaluation (`scripts/lc_run.py`, 12000 MuJoCo episodes, process
pool) could not finish in one go.
* Part 1 (W1, Sat 28 Nov): 8 workers; the whole agent session was OOM-killed at 06:27 after 4111
  episodes (`archive/LC_full_stack/logs/eval_run_part1_oom.log`).
* Part 2 (3 Dec): resumed, 8 workers reached ~3.3 GB RSS each within 4 min; the lead killed the run
  at 8567 episodes before it took the 30 GB machine down again (`eval_run_part2.log`).
* First fix attempt `scripts/lc_run_recycle.py` (ProcessPoolExecutor with `max_tasks_per_child` +
  spawn context): a 24-episode test hung for 10 min with no output.

**Cause 1 — the leak.** `lc_core.run_episode` builds a fresh `Go2NavEnv` per episode and replaces
`env.bot.step` by the closure `logged_step`, which closes over `bot` (and arm a's `kin_step` does the
same). That is a reference cycle `bot -> bot.step -> closure cell -> bot`, so reference counting never
frees the bot, the env and their MuJoCo `MjModel`/`MjData`. Only the cyclic GC can, and CPython
triggers it from Python allocation counts, which are small here, while the memory held is C-side
and large. Measured in one process (c_snn, net 0, seeds 14000+):

| episodes | RSS, no `gc.collect()` | RSS, `gc.collect()` after each |
|---|---|---|
| 10 | 1314 MB | 944 MB |
| 20 | 1489 MB | 913 MB |
| 30 | 1669 MB | 955 MB |

That is ~18 MB more per episode without collection, and flat with it. At ~2.5 episodes/s per worker
this comes to ~1 GB/min per worker (the leak is in the episode code, not in the pool).
(`archive/LC_full_stack/determinism/diagnostics/leak_probe.py`, `leak_probe_output.txt`.)

**Cause 2 — the hang.** It has nothing to do with spawn re-imports, `sys.path` or the `__main__` guard:
`ProcessPoolExecutor(4, max_tasks_per_child=2, mp_context=spawn)` with a **trivial** task
(`diagnostics/ppe_test.py`) hangs the same way on our CPython 3.11.17. In
`concurrent/futures/process.py` (3.11), when a worker retires after its quota the manager thread
calls `_adjust_process_count()`, which first does `_idle_worker_semaphore.acquire(blocking=False)`
and returns **without spawning a replacement** whenever a stale "idle" token is present (every
completed task releases one). Retired workers therefore are not replaced, the pool drains to zero
processes, and the pending futures wait forever. This looks like the upstream CPython bug in the
`max_tasks_per_child` respawn path that later releases fixed. I did not look up the issue number
or the release it was fixed in. 3.11 is a security-fix-only branch. With `fork`, 3.11 refuses
`max_tasks_per_child` outright (`ValueError`).

**Fix (execution-only, no change to any hash-locked file).** `scripts/lc_run_gc.py` imports
`lc_run`, replaces the module-global `lc_run.task` with a wrapper that calls the original task and
then `gc.collect()`, and runs `lc_run.main()` unchanged. The task list, resume logic and output stay
the same, and so does the pool: the stock `ProcessPoolExecutor`, default `fork` start, as in parts 1–2.
Episode code is untouched. Each episode builds its own env, its own seeded controller and its own walker, so collecting between
episodes cannot change a result.
* **Determinism proof:** re-ran 96 already-logged episodes (nets 0, 1, 2 × seeds i < 8 × 4 arms, i.e.
  60 keep-trajectory rows + 36 plain rows) through `lc_run_gc.py` into
  `archive/LC_full_stack/determinism/rerun_episodes.jsonl`; `scripts/lc_determinism_check.py`:
  **96/96 identical on every field except `wall_s`** (including full decision-rate trajectories).
* **Memory in part 3** (6 workers, 3433 remaining episodes, 310 s): worker RSS ~0.95–1.1 GB each,
  ~6 GB total, flat from the first to the last minute (before the fix: ~3.3 GB/worker after 4 min,
  still growing).
* `scripts/lc_run_recycle.py` is kept but marked DO NOT USE.

**Lesson.**
1. A per-episode simulator object plus a monkey-patched bound method on it gives a reference cycle,
   and cycles that hold C memory must be collected explicitly (`gc.collect()` per episode) or
   avoided (`weakref`, or patching the class rather than the instance). Watch RSS for the first
   minutes of every long pool run, not only CPU.
2. `ProcessPoolExecutor(max_tasks_per_child=...)` is unreliable on Python 3.11. If worker recycling
   is really needed, use `multiprocessing.Pool(maxtasksperchild=...)`.
3. Before blaming spawn, imports or paths, reproduce a hang with a trivial task. It took one minute
   here and pointed straight at the library.
