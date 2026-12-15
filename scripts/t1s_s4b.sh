#!/usr/bin/env bash
# T1-S S4 recovery: the b-rma-snn arm crashed (CUDA unknown error in the sequential BPTT backward at 2048 envs).
# Waits for t1s_s4.sh to finish the gru / plain arms, re-runs b-rma-snn with the split replay (adapter sequential,
# stateless base flat; exact, unit-tested), then the S4 screen. Same settings as t1s_s4.sh. Idempotent.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
while ! grep -q T1S_S4_ALL_DONE /home/hapos/t1/t1s_s4.out 2>/dev/null; do sleep 60; done
INIT=$A/t1s_s1/b_dsnn+nc_s0.pt
O=$A/t1s_roa/b-rma-snn
[ -f $O/actor_final.pt ] || T1_LOG=/home/hapos/t1/t1s_s4b.log bash $TH/scripts/t1_wsl.sh t1s_tgrl.py --init $INIT \
  --teacher $A/teacher/teacher_final.pt --out-dir $O --iters 300 --num-envs 2048 --imit none --imit-eps 0.03 --lr 1e-5 \
  --seed 0 --task T1-Go2-Rough-RMA-v0 --rma rma-snn-z16
echo "$(date +%T) S4B_SNN_DONE"
SPEC="s4_rma_snn=rma:$O/actor_final.pt,s4_rma_gru=rma:$A/t1s_roa/b-rma-gru/actor_final.pt,s4_plain=b_dsnn+nc:$A/t1s_roa/b-plain/actor_final.pt,s1_b=b_dsnn+nc:$INIT"
bash $TH/scripts/t1s_screen.sh s4 "$SPEC"
echo "$(date +%T) T1S_S4B_ALL_DONE"
