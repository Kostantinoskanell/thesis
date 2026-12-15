#!/usr/bin/env bash
# T1-S lr pilot (PLAN 8.3a): 4 fixed lrs x 40 iterations on the pilot BC actor. Resumable (each run has its ckpt.pt).
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
for LR in 1e-6 3e-6 1e-5 3e-5; do
  OUT=$A/t1s_lrpilot/lr$LR
  [ -f $OUT/actor_final.pt ] && grep -q "^39," $OUT/log.csv 2>/dev/null && { echo "skip $LR"; continue; }
  T1_LOG=/home/hapos/t1/t1s_lrpilot.log bash $TH/scripts/t1_wsl.sh t1s_tgrl.py --init $A/t1s_pilot/p_dsnn+scan64+nc_s99.pt \
    --teacher $A/teacher/teacher_final.pt --out-dir $OUT --iters 40 --num-envs 512 --imit lagrange --lr $LR --seed 7
  echo "$(date +%T) LRPILOT_DONE $LR"
done
echo "$(date +%T) T1S_LRPILOT_ALL_DONE"
