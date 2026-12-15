#!/usr/bin/env bash
# T1-S S4 spiking RMA, ROA-style (PLAN 8.4): blind arms b-rma-snn / b-rma-gru / b-plain, same budget ($ITERS),
# imitation mode $IMIT, lr $LR and env $TASK (RMA or RMA-Collide) from the G2 winner (PLAN 8.3d S4 amendment). Resumable (ckpt.pt per arm; finished arms skipped). Then screen.
set -u
: "${IMIT:?}"; : "${LR:?}"; ITERS=${ITERS:-300}; EPS=${EPS:-0.03}
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
INIT=$A/t1s_s1/b_dsnn+nc_s0.pt
run() {  # name extra-args...
  local NAME=$1; shift
  local OUT=$A/t1s_roa/$NAME
  [ -f $OUT/actor_final.pt ] && { echo "skip $NAME"; return; }
  T1_LOG=/home/hapos/t1/t1s_s4.log bash $TH/scripts/t1_wsl.sh t1s_tgrl.py --init $INIT --teacher $A/teacher/teacher_final.pt \
    --out-dir $OUT --iters $ITERS --num-envs ${NENV:-2048} --imit $IMIT --imit-eps $EPS --lr $LR --seed 0 \
    --task ${TASK:-T1-Go2-Rough-RMA-v0} "$@"
  echo "$(date +%T) S4_ARM_DONE $NAME"
}
run b-rma-snn --rma rma-snn-z16
run b-rma-gru --rma rma-gru-z16
run b-plain
SPEC="s4_rma_snn=rma:$A/t1s_roa/b-rma-snn/actor_final.pt,s4_rma_gru=rma:$A/t1s_roa/b-rma-gru/actor_final.pt,s4_plain=b_dsnn+nc:$A/t1s_roa/b-plain/actor_final.pt,s1_b=b_dsnn+nc:$INIT"
bash $TH/scripts/t1s_screen.sh s4 "$SPEC"
echo "$(date +%T) T1S_S4_ALL_DONE"
