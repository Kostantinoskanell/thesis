#!/usr/bin/env bash
# T1-S architecture BC capacity pilot (PLAN 8.2): seed 99, BC phase only (stop at it 80), 256 envs per arm. Resumable.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
ARMS="p_snn+h256-256-256,p_dsnn,p_dsnn+scan64,p_dsnn+scan64+T4,p_dsnn+scan64+alif,p_dsnn+scan64+bn,p_dsnn+scan64+cnt,p_dsnn+scan64+nc"
for try in 1 2 3 4; do
  T1_LOG=/home/hapos/t1/t1s_pilot.log bash $TH/scripts/t1_wsl.sh t1_dagger.py --arms "$ARMS" --seed 99 --envs-per-arm 256 \
    --teacher $A/teacher/teacher_final.pt --out-dir $A/t1s_pilot --iters 600 --stop-at 80 && break
  sleep 20
done
echo "$(date +%T) T1S_PILOT_DONE"
