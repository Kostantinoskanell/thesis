#!/bin/bash
# I3 stage 1: c4 = PPO fine-tune of walker s$1 with RL dead (g=0), resumable from its checkpoint.
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
K=$1; LEG=${2:-RL}; G=${3:-0.0}; IT=${4:-400}
mkdir -p archive/I3_dead_leg/results/c4
$PY scripts/i3_ppo_c4.py --init assets/lrtma/t2c_sp_s$K.pt --leg $LEG --g $G --iters $IT --seed $K \
   --out archive/I3_dead_leg/results/c4/c4_${LEG}${G}_s$K.pt >> archive/I3_dead_leg/logs/c4_${LEG}${G}_s$K.log 2>&1
