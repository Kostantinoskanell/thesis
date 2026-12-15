#!/usr/bin/env bash
# T1-S S1b (PLAN 8.3b): re-distil the perceptive arm with the encoder firing penalty OFF (S1's encoder died at the
# start of the enc-lam ramp). Otherwise identical to S1. Resumable from ckpt.pt.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
OUT=$A/t1s_s1b
for try in 1 2 3 4 5 6; do
  [ -f "$OUT/p_dsnn+scan64+nc_s0.pt" ] && break
  T1_LOG=/home/hapos/t1/t1s_s1b.log bash $TH/scripts/t1_wsl.sh t1_dagger.py --arms "p_dsnn+scan64+nc" --seed 0 --envs-per-arm 512 \
    --teacher $A/teacher/teacher_final.pt --out-dir $OUT --iters 600 --enc-lam 0
  sleep 20
done
echo "$(date +%T) T1S_S1B_DONE"
