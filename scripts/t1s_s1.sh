#!/usr/bin/env bash
# T1-S stage S1 (PLAN 8.3): DAgger recipe v2 (600 it, seed 0, 512 envs/arm) of the pilot-winner spiking architecture,
# perceptive + blind. Usage: ARMS="p_dsnn+...,b_dsnn+..." bash t1s_s1.sh   (resumable from ckpt.pt)
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
OUT=$A/t1s_s1
for try in 1 2 3 4 5 6; do
  ls $OUT/*_s0.pt >/dev/null 2>&1 && [ "$(ls $OUT/*_s0.pt | wc -l)" -ge 2 ] && break
  T1_LOG=/home/hapos/t1/t1s_s1.log bash $TH/scripts/t1_wsl.sh t1_dagger.py --arms "$ARMS" --seed 0 --envs-per-arm 512 \
    --teacher $A/teacher/teacher_final.pt --out-dir $OUT --iters 600
  sleep 20
done
echo "$(date +%T) T1S_S1_DONE"
