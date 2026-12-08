"""X2 launcher: screening grid or locked evaluation.

  screen : Frozen-TM + Heuristic grid + Constant grid on screening seeds 74000-74007 (8 blocks)
  eval   : Frozen-native, Frozen-TM, Heuristic-A, Constant-A, Oracle-A (choice.json) on eval seeds
           75000-75039 (40 blocks, run as two 20-block jobs per arm x cond x walker)
Usage: python scripts/x2_launch.py screen|eval --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x2_pathwayA import LOCO_CONDS, ROOT, run_tasks  # noqa: E402

ARCH = ROOT / "archive/X2_pathwayA_controls"
N_STEPS = 1000
SCREEN_START, SCREEN_BLOCKS = 74000, 8
EVAL_START, EVAL_BLOCKS, EVAL_CHUNK = 75000, 40, 20
K_W_GRID = [1.0, 1.5, 2.0, 3.0, 4.0]
K_I_GRID = [0.0, 0.4, 0.6]
C_GRID = [0.15, 0.2, 0.3, 0.4, 0.5]


def screen_specs():
    specs = [("Frozen-TM", {"mode": "zero"})]
    specs += [(f"H_kw{kw}_ki{ki}", {"mode": "heur", "k_w": kw, "k_i": ki}) for kw in K_W_GRID for ki in K_I_GRID]
    specs += [(f"C_{c}", {"mode": "const", "c": c}) for c in C_GRID]
    return specs


def eval_specs():
    ch_p = ARCH / "choice.json"
    raw = open(ch_p, "rb").read()
    sha = open(ARCH / "choice.sha256").read().split()[0]
    assert hashlib.sha256(raw).hexdigest() == sha, "choice.json does not match its sha256 lock"
    ch = json.loads(raw)
    return [
        ("Frozen-native", {"mode": "native"}),
        ("Frozen-TM", {"mode": "zero"}),
        ("Heuristic-A", {"mode": "heur", "k_w": ch["heuristic"]["k_w"], "k_i": ch["heuristic"]["k_i"]}),
        ("Constant-A", {"mode": "const", "c": ch["constant"]["c"]}),
        ("Oracle-A", {"mode": "oracle"}),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["screen", "eval"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    assert args.workers <= 4
    pre = ARCH / "preregistration.json"
    assert pre.exists() and (ARCH / "preregistration.sha256").exists(), "preregistration must be locked first"
    assert hashlib.sha256(open(pre, "rb").read()).hexdigest() == open(ARCH / "preregistration.sha256").read().split()[0]
    conds = list(LOCO_CONDS)
    if args.set == "screen":
        specs = screen_specs()
        tasks = [(a, s, c, w, SCREEN_START, SCREEN_BLOCKS, N_STEPS) for c in conds for a, s in specs for w in (0, 1, 2)]
        out = ARCH / "results/screen.jsonl"
    else:
        specs = eval_specs()
        tasks = [(a, s, c, w, EVAL_START + j, EVAL_CHUNK, N_STEPS)
                 for c in conds for a, s in specs for w in (0, 1, 2) for j in range(0, EVAL_BLOCKS, EVAL_CHUNK)]
        out = ARCH / "results/eval.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    logf = open(ARCH / f"logs/{args.set}.log", "a")

    def log(m):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"start {args.set}: {len(tasks)} jobs, pid {os.getpid()}")
    run_tasks(tasks, str(out), args.workers, log=log)
    log("done")


if __name__ == "__main__":
    main()
