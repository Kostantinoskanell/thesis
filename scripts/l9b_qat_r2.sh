#!/usr/bin/env bash
# L9b follow-up 2b (prereg_qat_r2.json): a second device-DAgger round on top of dq16.
# usage: bash scripts/l9b_qat_r2.sh <seed>
set -euo pipefail
cd "$(dirname "$0")/.."
K=$1; LV=16
OD=data/l9b_qat; LG=archive/L9b_walker_followups/logs/qat
export OMP_NUM_THREADS=1
PY=.venv/bin/python
U=""; for f in teacher_0 teacher_1 teacher_2 dagger_pilot_t2c_r1 dagger_pilot_t2c_r2 dagger_pilot_t2c_r3 dagger_pilot_t2c_r4 dagger_pilot_cpg_r1 dagger_pilot_cpg_r2 dagger_pilot_cpg_r3; do U="$U,data/l9_data/$f.npz"; done; U=${U#,}
OWN=data/l9_final/own_t2c_sp_s$K.npz
DR1=$OD/devround_t2c_sp_s${K}_dq16.npz
DR2=$OD/devround2_t2c_sp_s${K}_dq16.npz
echo "[$(date +%H:%M)] r2 s$K collect" >> $LG/progress_r2.log
$PY scripts/l9b_collect_dev.py --variant "dev:L$LV s2 d5@$((200 + K))" --student $OD/t2c_sp_s${K}_dq16.pt --beta 0 \
    --seed $((10300000 + 100 * LV + K)) --n-envs 256 --out $DR2 > $LG/r2_s${K}_collect.log 2>&1
echo "[$(date +%H:%M)] r2 s$K Q3" >> $LG/progress_r2.log
$PY scripts/l9b_qat.py --init $OD/t2c_sp_s${K}_dq16.pt --levels $LV --c2c 0.02 --d2d 0.05 --data $U,$OWN,$DR1,$DR2 --epochs 4 \
    --lr 2e-4 --lr-final 2e-5 --seed $((K + 2000)) --out $OD/t2c_sp_s${K}_dq16r2.pt > $LG/r2_s${K}_Q3.log 2>&1
echo "[$(date +%H:%M)] r2 s$K done" >> $LG/progress_r2.log
