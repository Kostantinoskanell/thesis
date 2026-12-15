#!/usr/bin/env bash
# T1C GPU chain (one Isaac job at a time, idempotent): C1 command-tracking eval -> C3 QAT self-distillation -> C3 int8 eval.
# Each step skips work already done (CSV keys / qat_final.pt). Progress markers in ~/t1/t1c_chain.out.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
S=$A/t1s_final/S_star_g1none_it150.pt
O=$A/t1c
mkdir -p $O/c1 $O/c3 $O/qat
CMDS="fwd03:0.3:0:0,fwd06:0.6:0:0,fwd10:1.0:0:0,bwd03:-0.3:0:0,bwd06:-0.6:0:0,latp03:0:0.3:0,latm03:0:-0.3:0,yawp05:0:0:0.5,yawm05:0:0:-0.5,yawp10:0:0:1.0,yawm10:0:0:-1.0,fwdyawp:0.5:0:0.5,fwdyawm:0.5:0:-0.5"
for try in 1 2 3; do
  T1_LOG=/home/hapos/t1/t1c_c1.log bash $TH/scripts/t1_wsl.sh t1c_eval.py --tag c1_7101 \
    --cells flat,rough_04,slope_up_20,stairs_up_10,stairs_down_10 --cmds "$CMDS" --episodes 32 --num-rows 4 \
    --terrain-seed 7101 --spawn-seed 7201 \
    --arms "S_star=p_dsnn+scan64+nc:$S,teacher=teacher:$A/teacher/teacher_final.pt,p_mlp_ref=p_mlp:$A/t1s_final/p_mlp_ref.pt" \
    --out-csv $O/c1/c1.csv --rates-json $O/c1/rates.json --record 1 --rec-dir $O/c1/traj --export-terrain $O/c1/tiles_c1_7101.npz \
    && break
  sleep 20
done
echo "$(date +%T) C1_DONE"
for try in 1 2 3 4; do
  [ -f $O/qat/qat_final.pt ] && break
  T1_LOG=/home/hapos/t1/t1c_qat.log bash $TH/scripts/t1_wsl.sh t1c_qat_distill.py --init $S --out-dir $O/qat --iters 150
  sleep 20
done
echo "$(date +%T) QAT_DONE"
Q=$O/qat/qat_final.pt
for try in 1 2 3; do
  T1_LOG=/home/hapos/t1/t1c_c3.log bash $TH/scripts/t1_wsl.sh t1c_eval.py --tag c3_7102 \
    --cells flat,rough_04,slope_up_20,stairs_up_10,stairs_up_15 --cmds t1 --episodes 32 --num-rows 1 \
    --terrain-seed 7102 --spawn-seed 7202 --shadow $S \
    --arms "S_star=p_dsnn+scan64+nc:$S,ptq_int8=int8:$S,qat_int8=int8:$Q,qat_float=p_dsnn+scan64+nc:$Q" \
    --out-csv $O/c3/c3.csv --rates-json $O/c3/rates.json && break
  sleep 20
done
echo "$(date +%T) T1C_CHAIN_DONE"
