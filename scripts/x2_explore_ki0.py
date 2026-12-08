"""X2 EXPLORATORY (decided AFTER seeing the evaluation results and GIFs): Heuristic-A with the ice channel off
(k_w 1.5, k_i 0). Prompted by the GIFs, where the heuristic's yaw-slip ice channel fired during weak-leg episodes
(false ice damping). Same eval seeds/jobs as the locked evaluation; written to results/eval_explore_ki0.jsonl.
NOT part of any pre-registered family."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x2_pathwayA import LOCO_CONDS, run_tasks
from x2_launch import ARCH, EVAL_START, EVAL_BLOCKS, EVAL_CHUNK, N_STEPS
tasks = [("Heuristic-ki0-expl", {"mode": "heur", "k_w": 1.5, "k_i": 0.0}, c, w, EVAL_START + j, EVAL_CHUNK, N_STEPS)
         for c in LOCO_CONDS for w in (0, 1, 2) for j in range(0, EVAL_BLOCKS, EVAL_CHUNK)]
logf = open(ARCH / "logs/explore_ki0.log", "a")
def log(m):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
log(f"start: {len(tasks)} jobs, pid {os.getpid()}")
run_tasks(tasks, str(ARCH / "results/eval_explore_ki0.jsonl"), int(sys.argv[1]) if len(sys.argv) > 1 else 4, log=log)
log("done")
