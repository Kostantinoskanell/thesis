#!/usr/bin/env bash
# L-C3 candidate training for ONE walker seed k (pre-registered, archive/LC3_speed_tracking/preregistration.json
# "candidates"). Runs the trained candidates one after another (RAM budget: one GPU job at a time):
#   S2a  PPO speed-tracking fine-tune of lc2_s{k}, speed weight 2.0   -> assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s{k}.pt
#   S2b  same with speed weight 1.0                                    -> assets/lc3/s2b_ppo_w1/lc3_ppo_w1_s{k}.pt
#   S3   speed-weighted distillation of lc2_s{k}                       -> assets/lc3/s3_dagger_sw/lc3_dsw_s{k}.pt
# S1 (gain) needs no training; its gain is set by the calibration rule (scripts/lc3_select.py calibrate).
# usage: bash scripts/lc3_train.sh <k>
set -euo pipefail
cd "$(dirname "$0")/.."
K=$1
SEED=$((300 + K))
export OMP_NUM_THREADS=1
PY=.venv/bin/python
L=archive/LC3_speed_tracking/logs/train
mkdir -p $L assets/lc3/s2a_ppo_w2 assets/lc3/s2b_ppo_w1 assets/lc3/s3_dagger_sw
log() { echo "[$(date '+%F %T')] s$K $*" >> $L/progress.log; }
PPO="--init data/lc2_final/lc2_s$K.pt --iters 80 --envs 256 --horizon 48 --epochs 4 --minibatches 4 --lr 5e-5 --clip 0.2 \
     --gamma 0.99 --lam-gae 0.95 --log-std0 -2.3 --bc0 1.0 --bc1 0.2 --bc-scale 50 --power-w 0 --fall-penalty 5 \
     --pg-mask-diverged 1e-3 --nav-frac 0.75 --seed $SEED"

log "S2a PPO w2 start"
$PY scripts/lc3_ppo.py $PPO --speed-w 2.0 --out assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s$K.pt > $L/s2a_ppo_w2_s$K.log 2>&1
log "S2b PPO w1 start"
$PY scripts/lc3_ppo.py $PPO --speed-w 1.0 --out assets/lc3/s2b_ppo_w1/lc3_ppo_w1_s$K.pt > $L/s2b_ppo_w1_s$K.log 2>&1
log "S3 speed-weighted distillation start"
D=""
for f in teacher_0 teacher_1 teacher_2; do D="$D,data/l9_data/$f.npz"; done
D="${D#,},data/l9_final/own_t2c_sp_s$K.npz,data/lc3_data/sw_r1_s$K.npz,data/lc3_data/sw_r2_s$K.npz"
$PY scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.3 --enc-lam 0.3 --seed $SEED --epochs 10 --lr 5e-4 \
    --lr-final 5e-5 --init data/lc2_final/lc2_s$K.pt --data $D --name lc3_dsw_s$K \
    --out assets/lc3/s3_dagger_sw/lc3_dsw_s$K.pt > $L/s3_dagger_sw_s$K.log 2>&1
log "done"
