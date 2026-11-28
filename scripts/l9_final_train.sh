#!/usr/bin/env bash
# L9 final training of one arm x training seed (pre-registered recipe, preregistration.json "arms").
# usage: bash scripts/l9_final_train.sh <arm_id> <seed>
# run all: printf '%s\n' "mlp 0" ... | xargs -P 3 -L 1 bash scripts/l9_final_train.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=$1; SEED=$2
export OMP_NUM_THREADS=1
PY=.venv/bin/python
L=${L9_LOGDIR:-archive/L9_mujoco_spiking_walker/logs/final}
OD=${L9_OUTDIR:-data/l9_final}
EA=15; EB=15; EC=10; NENV=256
if [ "${L9_SMOKE:-0}" = 1 ]; then EA=1; EB=1; EC=1; NENV=8; fi
mkdir -p $L $OD
U="teacher_0 teacher_1 teacher_2 dagger_pilot_t2c_r1 dagger_pilot_t2c_r2 dagger_pilot_t2c_r3 dagger_pilot_t2c_r4 dagger_pilot_cpg_r1 dagger_pilot_cpg_r2 dagger_pilot_cpg_r3"
case $ARM in
  mlp)        IDX=0; KIND=mlp;     T=1; LAM=0;    ENC=0;;
  t2c)        IDX=1; KIND=snn;     T=2; LAM=0.015; ENC=0;;
  t1c_sp)     IDX=2; KIND=snn;     T=1; LAM=0.1;  ENC=0.1;;
  t2c_sp)     IDX=3; KIND=snn;     T=2; LAM=0.3;  ENC=0.3;;
  cpg_t2c_sp) IDX=4; KIND=cpg_snn; T=2; LAM=0.3;  ENC=0.3;;
  cpg_t3c_sp) IDX=5; KIND=cpg_snn; T=3; LAM=0.3;  ENC=0.3;;
  *) echo "unknown arm $ARM"; exit 2;;
esac
PFX=""; LK="label"
if [ "$KIND" = cpg_snn ]; then PFX="cpglab_"; LK="label17"; fi
DATA=$(for f in $U; do printf "data/l9_data/${PFX}%s.npz," $f; done); DATA=${DATA%,}
CARRY="--carry"; [ "$KIND" = mlp ] && CARRY=""
LAM_A=0.015; [ "$KIND" = mlp ] && LAM_A=0
O=$OD/${ARM}_s${SEED}
COMMON="--kind $KIND --label-key $LK --T $T $CARRY --seed $SEED"
echo "[$(date +%H:%M)] $ARM s$SEED stage A" >> $L/progress.log
$PY scripts/l9_distill.py $COMMON --lam $LAM_A --data $DATA --epochs $EA --out ${O}_A.pt > $L/${ARM}_s${SEED}_A.log 2>&1
echo "[$(date +%H:%M)] $ARM s$SEED stage B" >> $L/progress.log
$PY scripts/l9_distill.py $COMMON --lam $LAM --enc-lam $ENC --init ${O}_A.pt --data $DATA --epochs $EB --out ${O}_B.pt > $L/${ARM}_s${SEED}_B.log 2>&1
echo "[$(date +%H:%M)] $ARM s$SEED own round" >> $L/progress.log
OWN=$OD/own_${ARM}_s${SEED}.npz
$PY scripts/l9_collect.py --student ${O}_B.pt --beta 0 --seed $((10100000 + 100*IDX + SEED)) --n-envs $NENV --out $OWN > $L/${ARM}_s${SEED}_collect.log 2>&1
if [ "$KIND" = cpg_snn ]; then
  $PY scripts/l9_cpg_labels.py label $OWN >> $L/${ARM}_s${SEED}_collect.log 2>&1
  OWN=$OD/cpglab_own_${ARM}_s${SEED}.npz
fi
echo "[$(date +%H:%M)] $ARM s$SEED stage C" >> $L/progress.log
$PY scripts/l9_distill.py $COMMON --lam $LAM --enc-lam $ENC --init ${O}_B.pt --data $DATA,$OWN --epochs $EC --lr-final 5e-5 --out ${O}.pt > $L/${ARM}_s${SEED}_C.log 2>&1
echo "[$(date +%H:%M)] $ARM s$SEED done" >> $L/progress.log
