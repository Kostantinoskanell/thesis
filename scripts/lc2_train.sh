#!/usr/bin/env bash
# L-C2 closed-loop DAgger recipe for ONE walker training seed k (pre-registered,
# archive/LC2_closed_loop_dagger/preregistration.json "recipe").
#   R1: full-stack rollouts of t2c_sp_s{k} driven by navigator net k on env seeds 80000+1000k+i (i<1000),
#       teacher labels at the visited states -> fine-tune t2c_sp_s{k} on U + own_t2c_sp_s{k} + R1
#   R2: rollouts of the R1 walker on env seeds 83000+1000k+i -> fine-tune R1 on U + own + R1 + R2
# Fine-tune = L9 stage C recipe unchanged (10 epochs, cosine lr 5e-4 -> 5e-5, lambda 0.3 hidden + 0.3 encoder,
# T 2, carried state, window 32 / burn-in 8, batch 32 windows, torch seed k). Final walker = R2.
# usage: bash scripts/lc2_train.sh <k>      (run seeds one after another: CPU/RAM budget)
set -euo pipefail
cd "$(dirname "$0")/.."
K=$1
export OMP_NUM_THREADS=1
PY=.venv/bin/python
L=archive/LC2_closed_loop_dagger/logs/train
R=archive/LC2_closed_loop_dagger/results/collect
mkdir -p $L $R data/lc2_data data/lc2_ckpt data/lc2_final
U=""
for f in teacher_0 teacher_1 teacher_2 dagger_pilot_t2c_r1 dagger_pilot_t2c_r2 dagger_pilot_t2c_r3 dagger_pilot_t2c_r4 \
         dagger_pilot_cpg_r1 dagger_pilot_cpg_r2 dagger_pilot_cpg_r3; do U="$U,data/l9_data/$f.npz"; done
U="${U#,},data/l9_final/own_t2c_sp_s${K}.npz"
COMMON="--kind snn --T 2 --carry --lam 0.3 --enc-lam 0.3 --seed $K --epochs 10 --lr 5e-4 --lr-final 5e-5"
log() { echo "[$(date '+%F %T')] s$K $*" >> $L/progress.log; }

log "R1 collect (walker data/l9_final/t2c_sp_s$K.pt, seeds $((80000+1000*K))-$((80999+1000*K)))"
$PY scripts/lc2_collect.py --walker data/l9_final/t2c_sp_s$K.pt --net $K --base 80000 --n 1000 --workers 4 \
    --out data/lc2_data/r1_s$K.npz --rows $R/r1_s$K.jsonl > $L/collect_r1_s$K.log 2>&1
log "R1 train"
$PY scripts/l9_distill.py $COMMON --init data/l9_final/t2c_sp_s$K.pt --data $U,data/lc2_data/r1_s$K.npz \
    --name lc2_s${K}_r1 --out data/lc2_ckpt/lc2_s${K}_r1.pt > $L/train_r1_s$K.log 2>&1
log "R2 collect (walker data/lc2_ckpt/lc2_s${K}_r1.pt, seeds $((83000+1000*K))-$((83999+1000*K)))"
$PY scripts/lc2_collect.py --walker data/lc2_ckpt/lc2_s${K}_r1.pt --net $K --base 83000 --n 1000 --workers 4 \
    --out data/lc2_data/r2_s$K.npz --rows $R/r2_s$K.jsonl > $L/collect_r2_s$K.log 2>&1
log "R2 train"
$PY scripts/l9_distill.py $COMMON --init data/lc2_ckpt/lc2_s${K}_r1.pt \
    --data $U,data/lc2_data/r1_s$K.npz,data/lc2_data/r2_s$K.npz \
    --name lc2_s${K} --out data/lc2_final/lc2_s${K}.pt > $L/train_r2_s$K.log 2>&1
log "done -> data/lc2_final/lc2_s${K}.pt"
