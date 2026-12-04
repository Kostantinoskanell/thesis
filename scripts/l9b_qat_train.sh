#!/usr/bin/env bash
# L9b follow-up 2: device-aware fine-tuning recipe for one (levels, seed) (pre-registered, prereg_qat.json).
# usage: bash scripts/l9b_qat_train.sh <levels> <seed> [outdir] [logdir]
set -euo pipefail
cd "$(dirname "$0")/.."
LV=$1; K=$2
OD=${3:-data/l9b_qat}; LG=${4:-archive/L9b_walker_followups/logs/qat}
export OMP_NUM_THREADS=1
PY=.venv/bin/python
E1=${QAT_E1:-4}; E2=${QAT_E2:-4}; NENV=${QAT_NENV:-256}
mkdir -p $OD $LG
U=""; for f in teacher_0 teacher_1 teacher_2 dagger_pilot_t2c_r1 dagger_pilot_t2c_r2 dagger_pilot_t2c_r3 dagger_pilot_t2c_r4 dagger_pilot_cpg_r1 dagger_pilot_cpg_r2 dagger_pilot_cpg_r3; do U="$U,data/l9_data/$f.npz"; done; U=${U#,}
OWN=data/l9_final/own_t2c_sp_s$K.npz
O=$OD/t2c_sp_s${K}_dq${LV}
echo "[$(date +%H:%M)] L$LV s$K Q1" >> $LG/progress.log
$PY scripts/l9b_qat.py --init data/l9_final/t2c_sp_s$K.pt --levels $LV --c2c 0.02 --d2d 0.05 --data $U,$OWN --epochs $E1 \
    --lr 2e-4 --lr-final 2e-5 --seed $K --out ${O}_Q1.pt > $LG/L${LV}_s${K}_Q1.log 2>&1
echo "[$(date +%H:%M)] L$LV s$K device-DAgger round" >> $LG/progress.log
DR=$OD/devround_t2c_sp_s${K}_dq${LV}.npz
$PY scripts/l9b_collect_dev.py --variant "dev:L$LV s2 d5@$((100 + K))" --student ${O}_Q1.pt --beta 0 \
    --seed $((10200000 + 100 * LV + K)) --n-envs $NENV --out $DR > $LG/L${LV}_s${K}_collect.log 2>&1
echo "[$(date +%H:%M)] L$LV s$K Q2" >> $LG/progress.log
$PY scripts/l9b_qat.py --init ${O}_Q1.pt --levels $LV --c2c 0.02 --d2d 0.05 --data $U,$OWN,$DR --epochs $E2 \
    --lr 2e-4 --lr-final 2e-5 --seed $((K + 1000)) --out ${O}.pt > $LG/L${LV}_s${K}_Q2.log 2>&1
echo "[$(date +%H:%M)] L$LV s$K done" >> $LG/progress.log
