"""L-C runner with a per-episode gc.collect() in the workers (execution-only deviation, 2026-12-03).

scripts/lc_run.py is hash-locked in archive/LC_full_stack/preregistration.json, so it is not edited.
Its workers leak ~18 MB per episode (c_snn; measured in a single process): lc_core.run_episode
replaces env.bot.step by the closure `logged_step`, which references `bot` -> reference cycle
(bot -> step -> closure -> bot). Reference counting never frees the env and its MuJoCo model/data;
only the cyclic GC does, and its sweeps are triggered by Python allocation counts, not by the
(large) C-side memory held. 8 workers x ~1 GB/min OOM-killed the W1 session (Sat 28 Nov 06:27) and nearly did again on 3 Dec.

This wrapper runs lc_run.main() UNCHANGED (same task list, resume logic, output format, stock
ProcessPoolExecutor with the default 'fork' start method) except that the module-level task
function is wrapped so that each worker calls gc.collect() after every episode. The episode itself
(lc_core.run_episode) is untouched; each episode builds a fresh env, a freshly seeded controller and
a fresh walker, so collection between episodes cannot change results. Verified by re-running
already-logged episodes and comparing every field except wall_s (archive/LC_full_stack/determinism/).

(A first attempt, scripts/lc_run_recycle.py with ProcessPoolExecutor(max_tasks_per_child=...),
hangs on CPython 3.11: see docs/debug-log/2026-12-03_lc-worker-memory-leak.md.)

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc_run_gc.py --base 14000 --n 1000 --workers 6 \
        --out archive/LC_full_stack/results/episodes.jsonl
"""
from __future__ import annotations

import gc
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lc_run  # noqa: E402

_task = lc_run.task


def task_gc(arm, net, seed, keep):
    """lc_run.task, then free the episode's env/model/data reference cycle before the next task."""
    try:
        return _task(arm, net, seed, keep)
    finally:
        gc.collect()


def main():
    lc_run.task = task_gc          # lc_run.main looks `task` up as a module global at submit time
    lc_run.main()


if __name__ == "__main__":
    main()
