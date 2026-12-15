#!/usr/bin/env bash
# T1-S FINAL evaluation (preregistration.json; run ONLY after scripts/t1s_prereg.py has locked it).
# All 32 eval cells, 32 episodes per cell, terrain seeds 5001/5002/5003 with spawn seeds 6001/6002/6003 (one tag per seed,
# because t1_eval skips by (tag, arm, cell)). Seed 5001 also records 4 episodes per cell and exports its tiles (videos,
# MuJoCo sim-to-sim). Arms come from archive/T1_terrain_walker/t1s/choice.json. Resumable (CSV keys).
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
F=$TH/assets/t1_terrain/t1s_final
[ -f $TH/archive/T1_terrain_walker/preregistration.json ] || { echo "NO PREREG: refusing"; exit 1; }
SPEC=$(python3 -c "import json;c=json.load(open('$TH/archive/T1_terrain_walker/t1s/choice.json'));print(','.join(f\"{n}={a['kind']}:{a['path_wsl']}\" for n,a in c['arms'].items()))")
mkdir -p $F
for i in 1 2 3; do
  TS=$((5000+i)); SS=$((6000+i)); EXTRA=""
  [ $i = 1 ] && EXTRA="--record 4 --rec-dir $F/traj --export-terrain $F/tiles_5001.npz"
  T1_LOG=/home/hapos/t1/t1s_final.log bash $TH/scripts/t1_wsl.sh t1_eval.py --arms "$SPEC" --tag t1s_final_$TS --episodes 32 \
    --num-rows 1 --cells all --terrain-seed $TS --spawn-seed $SS --out-csv $F/final.csv --rates-json $F/rates.json $EXTRA
  echo "$(date +%T) FINAL_SEED_DONE $TS"
done
echo "$(date +%T) T1S_FINAL_ALL_DONE"
