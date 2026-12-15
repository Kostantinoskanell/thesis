#!/usr/bin/env bash
# T1-S quick screen (gate protocol): TAG ARMS_SPEC [CELLS] -> assets/t1_terrain/t1s_gate/ (16 eps/cell, terrain 1234,
# spawn 100, num-rows 1, record all 16, tiles exported). Resumable via CSV keys.
set -u
TAG=$1; SPEC=$2; CELLS=${3:-flat,rough_04,slope_up_20,stairs_up_10,stairs_up_15}
TH=/mnt/c/Users/hapos/Desktop/thesis
G=$TH/assets/t1_terrain/t1s_gate
mkdir -p $G
T1_LOG=/home/hapos/t1/t1s_screen_$TAG.log bash $TH/scripts/t1_wsl.sh t1_eval.py --arms "$SPEC" --tag $TAG --episodes 16 \
  --num-rows 1 --cells $CELLS --terrain-seed 1234 --spawn-seed 100 --out-csv $G/screen.csv \
  --rates-json $G/rates.json --record 16 --rec-dir $G/traj --export-terrain $G/tiles_$TAG.npz
echo "$(date +%T) T1S_SCREEN_DONE $TAG exit $?"
