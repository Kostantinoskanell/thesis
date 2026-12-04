#!/bin/bash
# waits for the evaluation run, then launches the S3 reference re-runs (4 workers; 1 slot left for GIF rendering)
cd /home/ricky-stanicky/Bobot_Kanellos/thesis
while kill -0 $(cat archive/BL_deadlock_baselines/logs/eval.pid) 2>/dev/null; do sleep 20; done
OMP_NUM_THREADS=1 .venv/bin/python scripts/bl_runner.py --exp e1,drop,none,cmd_latency,steer_bias \
  --arms-json archive/BL_deadlock_baselines/eval/eval_ref_arms.json --out archive/BL_deadlock_baselines/eval_ref \
  --workers 4 > archive/BL_deadlock_baselines/logs/eval_ref.log 2>&1 &
echo $! > archive/BL_deadlock_baselines/logs/eval_ref.pid
