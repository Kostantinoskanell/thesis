"""DO NOT USE -- hangs on CPython 3.11 (ProcessPoolExecutor(max_tasks_per_child=...) never respawns
retired workers; reproduced with a trivial task). Superseded by scripts/lc_run_gc.py; kept only as the
record of the failed first attempt (docs/debug-log/2026-12-03_lc-worker-memory-leak.md).

L-C runner with worker recycling (execution-only deviation, W2 2026-12-03).

scripts/lc_run.py is hash-locked in archive/LC_full_stack/preregistration.json, so it is not edited.
Its worker processes leak ~1 GB/min (each episode builds a MuJoCo env whose bot.step is replaced by
a closure -> reference cycle holding C-side MuJoCo memory that the cyclic GC frees too late); with
8 workers this OOM-killed the W1 session (Sat 28 Nov 06:27) and nearly did again on 3 Dec.

This wrapper runs lc_run.main() UNCHANGED except that the process pool replaces each worker after
--max-tasks episodes (ProcessPoolExecutor(max_tasks_per_child=..., spawn context)). Episodes are
self-contained (fresh env, fresh seeded controller, fresh walker), so results are unaffected;
verified by re-running already-logged episodes and comparing rows field by field (wall_s excepted).

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc_run_recycle.py --max-tasks 40 -- \
        --base 14000 --n 1000 --workers 8 --out archive/LC_full_stack/results/episodes.jsonl
"""
from __future__ import annotations

import functools
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lc_run  # noqa: E402


def main():
    argv = sys.argv[1:]
    max_tasks = 40
    if argv and argv[0] == "--max-tasks":
        max_tasks = int(argv[1])
        argv = argv[2:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    lc_run.ProcessPoolExecutor = functools.partial(
        ProcessPoolExecutor, max_tasks_per_child=max_tasks, mp_context=mp.get_context("spawn"))
    sys.argv = [sys.argv[0]] + argv
    lc_run.main()


if __name__ == "__main__":
    main()
