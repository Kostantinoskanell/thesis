"""X2 EXPLORATORY (decided after screening, before seeing any evaluation row): Constant-A at c = 0.3, the constant
level with the lowest screening S9 (32.4 %) that the pre-registered nominal rule excluded (N0 2.60 % > 2.26 %).
Same eval seeds/jobs as the locked evaluation; written to results/eval_explore_c03.jsonl. NOT part of any
pre-registered family."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x2_pathwayA import LOCO_CONDS, run_tasks
from x2_launch import ARCH, EVAL_START, EVAL_BLOCKS, EVAL_CHUNK, N_STEPS
tasks = [("Constant-0.3-expl", {"mode": "const", "c": 0.3}, c, w, EVAL_START + j, EVAL_CHUNK, N_STEPS)
         for c in LOCO_CONDS for w in (0, 1, 2) for j in range(0, EVAL_BLOCKS, EVAL_CHUNK)]
logf = open(ARCH / "logs/explore_c03.log", "a")
def log(m):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
log(f"start: {len(tasks)} jobs, pid {os.getpid()}")
run_tasks(tasks, str(ARCH / "results/eval_explore_c03.jsonl"), int(sys.argv[1]) if len(sys.argv) > 1 else 4, log=log)
log("done")
