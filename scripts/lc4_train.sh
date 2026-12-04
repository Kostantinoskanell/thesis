#!/usr/bin/env bash
# L-C4 candidate training for ONE walker seed k (pre-registered, archive/LC4_turn_tracking/preregistration.json).
#   Y1a  PPO turn tracking of lc2_s{k}: real navigator command streams on 75 % of envs, yaw weight 2, fall penalty 10
#   Y1b  same with yaw weight 4 + forward-speed weight 1
#   Y2   yaw-weighted distillation of lc2_s{k} (L-C2 rounds R1 + R2 re-weighted by the yaw deficit)
# usage: bash scripts/lc4_train.sh <k>
set -euo pipefail
cd "$(dirname "$0")/.."
K=$1
SEED=$((400 + K))
export OMP_NUM_THREADS=1
PY=.venv/bin/python
L=archive/LC4_turn_tracking/logs/train
mkdir -p $L assets/lc4/y1a_ppo_yaw2 assets/lc4/y1b_ppo_yaw4_v1 assets/lc4/y2_dagger_yw
log() { echo "[$(date '+%F %T')] s$K $*" >> $L/progress.log; }
PPO="--init data/lc2_final/lc2_s$K.pt --iters 150 --envs 256 --horizon 48 --epochs 4 --minibatches 4 --lr 5e-5 --clip 0.2 \
     --gamma 0.99 --lam-gae 0.95 --log-std0 -2.3 --bc0 1.0 --bc1 0.2 --bc-scale 50 --power-w 0 --fall-penalty 10 \
     --pg-mask-diverged 1e-3 --nav-frac 0.75 --nav-source streams --streams data/lc4_data/navcmd_streams.npz --seed $SEED"

log "Y1a PPO yaw2 start"
$PY scripts/lc4_ppo.py $PPO --yaw-w 2.0 --out assets/lc4/y1a_ppo_yaw2/lc4_y1a_s$K.pt > $L/y1a_s$K.log 2>&1
log "Y1b PPO yaw4 speed1 start"
$PY scripts/lc4_ppo.py $PPO --yaw-w 4.0 --speed-w 1.0 --out assets/lc4/y1b_ppo_yaw4_v1/lc4_y1b_s$K.pt > $L/y1b_s$K.log 2>&1
log "Y2 yaw-weighted distillation start"
D=""
for f in teacher_0 teacher_1 teacher_2; do D="$D,data/l9_data/$f.npz"; done
D="${D#,},data/l9_final/own_t2c_sp_s$K.npz,data/lc4_data/yw_r1_s$K.npz,data/lc4_data/yw_r2_s$K.npz"
$PY scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.3 --enc-lam 0.3 --seed $SEED --epochs 10 --lr 5e-4 \
    --lr-final 5e-5 --init data/lc2_final/lc2_s$K.pt --data $D --name lc4_y2_s$K \
    --out assets/lc4/y2_dagger_yw/lc4_y2_s$K.pt > $L/y2_s$K.log 2>&1
log "done"
