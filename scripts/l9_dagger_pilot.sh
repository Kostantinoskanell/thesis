#!/usr/bin/env bash
# L9 pilot DAgger lineage (seed 99, not a final seed): collect with the current student, retrain on the union.
# usage: bash scripts/l9_dagger_pilot.sh <prefix> <first_round> <last_round> <kind-args...>
set -euo pipefail
cd "$(dirname "$0")/.."
PFX=$1; R0=$2; R1=$3; shift 3
ARGS="$@"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
L=archive/L9_mujoco_spiking_walker/logs
DATA=data/l9_data/teacher_0.npz,data/l9_data/teacher_1.npz,data/l9_data/teacher_2.npz
for f in data/l9_data/dagger_*.npz; do [ -e "$f" ] && DATA=$DATA,$f; done
for r in $(seq $R0 $R1); do
  prev=data/l9_ckpt/${PFX}_r$((r-1)).pt
  beta=0.0; [ "$r" -eq 1 ] && beta=0.3
  out=data/l9_data/dagger_${PFX}_r${r}.npz
  $PY scripts/l9_collect.py --student $prev --beta $beta --seed $((10000100 + r + 1000*$(echo $PFX | cksum | cut -c1-3))) --out $out > $L/collect_${PFX}_r${r}.log 2>&1
  DATA=$DATA,$out
  $PY scripts/l9_distill.py $ARGS --seed 99 --init $prev --data $DATA --epochs 10 --out data/l9_ckpt/${PFX}_r${r}.pt > $L/train_${PFX}_r${r}.log 2>&1
  $PY scripts/l9_walktest.py --set selection --spec ${PFX}_r${r}=data/l9_ckpt/${PFX}_r${r}.pt --workers 1 --out archive/L9_mujoco_spiking_walker/results/pilot/walk_sel_${PFX}_r${r}.json > $L/walk_${PFX}_r${r}.log 2>&1
  grep "falls" $L/walk_${PFX}_r${r}.log
done
