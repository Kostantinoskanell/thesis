#!/usr/bin/env bash
# P4 (archive/P4_dr_ceiling): train one DR-frozen or ceiling SNN v2 net (one training seed).
# Recipe and data: archive/P4_dr_ceiling/dr_distribution.md (hash-recorded before training).
#
#   bash scripts/p4_train_chain.sh dr <seed>            # needs data/p4/round400.npz (shared)
#   bash scripts/p4_train_chain.sh steer_bias <seed>    # needs data/p4/round500.npz (shared)
#   bash scripts/p4_train_chain.sh cmd_latency <seed>   # round600
#   bash scripts/p4_train_chain.sh lidar_yaw <seed>     # round700
#   bash scripts/p4_train_chain.sh trap <seed>          # round800 (training trap layouts)
# Env: W = collection workers (default 3). Resumable: existing rounds / checkpoints are skipped.
set -eu
cd "$(dirname "$0")/.."
. .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
export NMC_T2_DATA=$PWD/data/p4 NMC_T2_CACHE=$PWD/data/p4/cache
kind=$1; seed=$2; W=${W:-3}
case "$seed" in 0|1|2) ;; *) echo "seed must be 0, 1 or 2"; exit 2;; esac
L=archive/P4_dr_ceiling/logs; mkdir -p $L
BASE=0,1,2,3,4,5,6,7,8,9
R="--tsteps 5 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane --no-carry --events sd:theta=0.01"
train() {   # out, log, extra args...
  out=$1; log=$2; shift 2
  if [ ! -f "$out" ]; then
    python -W ignore -u scripts/t2_train_snn_seq.py --seed $seed $R --out "$out" "$@" > "$log" 2>&1
  fi
  tail -n 1 "$log"
}
collect() {  # rid, mode, driver
  rid=$1; mode=$2; drv=$3
  if [ ! -f data/p4/round${rid}.npz ]; then
    python -u scripts/p4_collect.py --rid $rid --mode $mode --beta 0 --episodes 100 --workers $W \
        --student "snn:$drv" > $L/collect_round${rid}.log 2>&1
  fi
  tail -n 1 $L/collect_round${rid}.log
}
if [ "$kind" = dr ]; then
  A=assets/snn_v2_dr; mkdir -p $A
  [ -f data/p4/round400.npz ] || { echo "missing data/p4/round400.npz"; exit 1; }
  rounds=$BASE,400
  train $A/base_seed$seed.pt $L/train_dr_base_seed$seed.log --rounds $rounds --epochs 12 --lr 5e-4
  drv=$A/base_seed$seed.pt
  for k in 1 2; do
    rid=$(( 400 + 10 * seed + k ))
    collect $rid dr $drv
    rounds=$rounds,$rid
    train $A/dagger${k}_seed$seed.pt $L/train_dr_dagger${k}_seed$seed.log --rounds $rounds \
        --val-base-rounds $BASE,400 --init $drv --epochs 4 --lr 2e-4
    drv=$A/dagger${k}_seed$seed.pt
  done
  cp -n $drv $A/snn_v2_dr_seed$seed.pt
  sha256sum $A/snn_v2_dr_seed$seed.pt
else
  case $kind in
    steer_bias) b=500; mode=fixed:steer_bias;;
    cmd_latency) b=600; mode=fixed:cmd_latency;;
    lidar_yaw) b=700; mode=fixed:lidar_yaw;;
    trap) b=800; mode=trap;;
    *) echo "unknown kind $kind"; exit 2;;
  esac
  A=assets/snn_v2_ceil; mkdir -p $A
  [ -f data/p4/round$b.npz ] || { echo "missing data/p4/round$b.npz"; exit 1; }
  rounds=$BASE,$b
  drv=assets/snn_v2/snn_v2_seed$seed.pt        # warm start: SNN v2 of the same seed
  for k in 1 2; do
    rid=$(( b + 10 * seed + k ))
    collect $rid $mode $drv
    rounds=$rounds,$rid
    train $A/ceil_${kind}_seed${seed}_r$k.pt $L/train_ceil_${kind}_r${k}_seed$seed.log --rounds $rounds \
        --val-base-rounds $BASE --init $drv --epochs 4 --lr 2e-4
    drv=$A/ceil_${kind}_seed${seed}_r$k.pt
  done
  cp -n $drv $A/ceil_${kind}_seed$seed.pt
  sha256sum $A/ceil_${kind}_seed$seed.pt
fi
echo "chain $kind seed $seed done"
