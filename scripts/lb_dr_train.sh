#!/usr/bin/env bash
# L-B: DR-trained walker (leg-weakness randomisation) and its matched nominal-data control.
# Two DAgger rounds from the archived t2c_sp_s<K> (L9 stage-C recipe: same arm λ, 10 epochs, cosine 5e-4 -> 5e-5),
# fine-tuning data = teacher_<K> + dagger_pilot_t2c_r4 + own_t2c_sp_s<K> + this arm's rounds
# (a subset of L9's union U so that one process stays < 2 GB RSS).
#   round r: collect 512 envs x 1000 steps with the current student (beta 0), mode dr|nominal
#            (scripts/lb_collect_dr.py), then fine-tune from the current student on base + rounds 1..r.
# Final walker = round 2: assets/lb_dr/<mode>2_s<K>.pt   (dr2_s* = DR walker, nominal2_s* = control).
# usage: bash scripts/lb_dr_train.sh <mode: dr|nominal> <seed K>
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=$1; K=$2
export OMP_NUM_THREADS=1
PY=.venv/bin/python
L=archive/LB_weak_leg/logs/dr_train
OD=assets/lb_dr
DD=data/lb_data
mkdir -p $L $OD $DD
NENV=${LB_NENV:-512}; EP=${LB_EPOCHS:-10}
MI=0; [ "$MODE" = nominal ] && MI=1
BASE="data/l9_data/teacher_${K}.npz,data/l9_data/dagger_pilot_t2c_r4.npz,data/l9_final/own_t2c_sp_s${K}.npz"
COMMON="--kind snn --label-key label --T 2 --carry --lam 0.3 --enc-lam 0.3 --seed $K --epochs $EP --lr-final 5e-5"
CUR=data/l9_final/t2c_sp_s${K}.pt
DATA=$BASE
for R in 1 2; do
  SEED=$((10800000 + 1000*MI + 100*R + K))
  RD=$DD/${MODE}_r${R}_s${K}.npz
  echo "[$(date +%H:%M:%S)] $MODE s$K round $R collect (seed $SEED, student $CUR)" >> $L/progress.log
  [ -f $RD ] || $PY scripts/lb_collect_dr.py --student $CUR --mode $MODE --n-envs $NENV --seed $SEED --out $RD > $L/${MODE}_r${R}_s${K}_collect.log 2>&1
  DATA=$DATA,$RD
  OUT=$OD/${MODE}${R}_s${K}.pt
  echo "[$(date +%H:%M:%S)] $MODE s$K round $R train -> $OUT" >> $L/progress.log
  [ -f $OUT ] || $PY scripts/l9_distill.py $COMMON --init $CUR --data $DATA --out $OUT > $L/${MODE}${R}_s${K}_train.log 2>&1
  CUR=$OUT
done
echo "[$(date +%H:%M:%S)] $MODE s$K done" >> $L/progress.log
