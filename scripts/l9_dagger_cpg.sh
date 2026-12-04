#!/usr/bin/env bash
# L9 pilot DAgger lineage for the CPG + spiking residual walker (seed 99): collect with the CPG student
# (records its phase), label by causal CPGLabeller replay, retrain on the union of CPG-labelled data.
# usage: bash scripts/l9_dagger_cpg.sh <prefix> <first_round> <last_round> <distill-args...>
set -euo pipefail
cd "$(dirname "$0")/.."
PFX=$1; R0=$2; R1=$3; shift 3
ARGS="$@"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
L=archive/L9_mujoco_spiking_walker/logs
DATA=data/l9_data/cpglab_teacher_0.npz,data/l9_data/cpglab_teacher_1.npz,data/l9_data/cpglab_teacher_2.npz
for f in data/l9_data/cpglab_dagger_*.npz; do [ -e "$f" ] && DATA=$DATA,$f; done
for r in $(seq $R0 $R1); do
  prev=data/l9_ckpt/${PFX}_r$((r-1)).pt
  beta=0.0; [ "$r" -eq 1 ] && beta=0.3
  out=data/l9_data/dagger_${PFX}_r${r}.npz
  $PY scripts/l9_collect.py --student $prev --beta $beta --seed $((10000500 + r)) --out $out > $L/collect_${PFX}_r${r}.log 2>&1
  $PY scripts/l9_cpg_labels.py label $out >> $L/collect_${PFX}_r${r}.log 2>&1
  DATA=$DATA,data/l9_data/cpglab_dagger_${PFX}_r${r}.npz
  $PY scripts/l9_distill.py $ARGS --label-key label17 --seed 99 --init $prev --data $DATA --epochs 10 --out data/l9_ckpt/${PFX}_r${r}.pt > $L/train_${PFX}_r${r}.log 2>&1
  $PY scripts/l9_walktest.py --set selection --spec ${PFX}_r${r}=data/l9_ckpt/${PFX}_r${r}.pt --workers 1 --out archive/L9_mujoco_spiking_walker/results/pilot/walk_sel_${PFX}_r${r}.json > $L/walk_${PFX}_r${r}.log 2>&1
  grep "falls" $L/walk_${PFX}_r${r}.log
done
