#!/usr/bin/env bash
# P4: the shared teacher-driven ceiling rounds (dr_distribution.md §3): 200 episodes each, beta 1.
# Waits for the teacher check to finish (CPU budget). W workers (default 2). Resumable.
set -u
cd "$(dirname "$0")/.."
. .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
L=archive/P4_dr_ceiling/logs
# (teacher check finished before launch)
for spec in "500 fixed:steer_bias" "600 fixed:cmd_latency" "700 fixed:lidar_yaw" "800 trap"; do
  set -- $spec
  [ -f data/p4/round$1.npz ] || python -u scripts/p4_collect.py --rid $1 --mode $2 --beta 1 --episodes 200 \
      --workers ${W:-2} > $L/collect_round$1.log 2>&1
  tail -n 1 $L/collect_round$1.log
done
