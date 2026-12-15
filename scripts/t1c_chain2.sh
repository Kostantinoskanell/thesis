#!/usr/bin/env bash
# T1C GPU chain part 2 (after PLAN amendment A1; idempotent): QAT self-distillation run 2 (lr 1e-5) -> C3 int8 eval.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
S=$A/t1s_final/S_star_g1none_it150.pt
O=$A/t1c
mkdir -p $O/c3 $O/qat
for try in 1 2 3 4; do
  [ -f $O/qat/qat_final.pt ] && break
  T1_LOG=/home/hapos/t1/t1c_qat2.log bash $TH/scripts/t1_wsl.sh t1c_qat_distill.py --init $S --out-dir $O/qat --iters 150 --lr 1e-5 --lr-final 1e-6
  sleep 20
done
echo "$(date +%T) QAT_DONE"
Q=$O/qat/qat_final.pt
R1=$O/qat_run1_lr1e-4/qat_it50.pt
for try in 1 2 3; do
  T1_LOG=/home/hapos/t1/t1c_c3.log bash $TH/scripts/t1_wsl.sh t1c_eval.py --tag c3_7102 \
    --cells flat,rough_04,slope_up_20,stairs_up_10,stairs_up_15 --cmds t1 --episodes 32 --num-rows 1 \
    --terrain-seed 7102 --spawn-seed 7202 --shadow $S \
    --arms "S_star=p_dsnn+scan64+nc:$S,ptq_int8=int8:$S,qat_int8=int8:$Q,qat_float=p_dsnn+scan64+nc:$Q,qat_run1_it50_int8=int8:$R1" \
    --out-csv $O/c3/c3.csv --rates-json $O/c3/rates.json && break
  sleep 20
done
echo "$(date +%T) T1C_CHAIN2_DONE"
