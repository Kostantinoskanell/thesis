#!/bin/bash
# I3 stage 1: c1/c2 CMA tuning (resumable) -> c1 on the confirmation set (resumable). 5 workers (3 PPO c4 procs run alongside).
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
W=${W:-5}
$PY scripts/i3_tune_cross.py --gens 25 --workers $W >> archive/I3_dead_leg/logs/tune_cross.log 2>&1 || exit 1
$PY scripts/i3_run.py --arms-json archive/I3_dead_leg/results/specs/c1_best.json --out archive/I3_dead_leg/results/confirm.jsonl --workers $W >> archive/I3_dead_leg/logs/confirm_c1.log 2>&1 || exit 1
echo "chain_c1 done $(date)" >> archive/I3_dead_leg/logs/tune_cross.log
