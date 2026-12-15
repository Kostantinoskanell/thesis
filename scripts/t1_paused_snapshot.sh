#!/usr/bin/env bash
# T1 paused-students snapshot (user, 2026-12-14): seed-0 it-600 p_mlp / b_mlp / b_gru, quick screen 4 cells x 16 eps
# (terrain 1234 / spawn 100, num-rows 1, record all 16), same protocol as the SNN gates. Output assets/t1_terrain/paused/.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
S=$A/students/s0
mkdir -p $A/paused
T1_LOG=/home/hapos/t1/paused_eval.log bash $TH/scripts/t1_wsl.sh t1_eval.py \
  --arms "p_mlp=p_mlp:$S/p_mlp_s0.pt,b_mlp=b_mlp:$S/b_mlp_s0.pt,b_gru=b_gru:$S/b_gru_s0.pt" --tag paused --episodes 16 \
  --num-rows 1 --cells flat,rough_04,slope_up_20,stairs_up_10 --terrain-seed 1234 --spawn-seed 100 \
  --out-csv $A/paused/paused_eval.csv --record 16 --rec-dir $A/paused/traj --export-terrain $A/paused/paused_tiles.npz
echo "$(date +%T) PAUSED_EVAL_DONE exit $?"
