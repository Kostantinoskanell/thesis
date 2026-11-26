#!/usr/bin/env bash
# L-A no-CPG control: the unchanged L8 recipe (scripts/l8_distill_tshrink.py: PopSAN 48 -> 12 joint
# targets, carried state) retrained on the SAME teacher-labelled states as the CPG arms
# (la_direct_*.npz = obs + teacher action of la_bc + the five DAgger files), warm-started from the
# matching L8 walker. Isolates "CPG prior" from "training data". WSL isaac env, GPU.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/miniconda3/envs/isaac/bin/python
LOG=archive/LA_cpg_residual/train_direct.log
DATA=data/la_direct_bc.npz,data/la_direct_dagger_mlp_r1.npz,data/la_direct_dagger_mlp_r2.npz,data/la_direct_dagger_snn_t3c_r1.npz,data/la_direct_dagger_snn_t3c_r2.npz,data/la_direct_dagger_snnfb_r1.npz
for arm in ${ARMS:-3:0.015:l8_t3_carry 2:0.015:l8_t2_carry 2:0.1:l8_t2_carry 3:0.1:l8_t3_carry 1:0.1:l8_t1_carry_sp0.1}; do
  IFS=: read T L INIT <<< "$arm"
  ENC=0; awk "BEGIN{exit !($L >= 0.05)}" && ENC=$L
  echo "=== direct T=$T carry lambda=$L enc=$ENC init=$INIT ===" >> $LOG
  $PY scripts/l8_distill_tshrink.py --T $T --carry --init-weights data/$INIT.pt --data $DATA --epochs ${EPOCHS:-25} \
      --win-batch 64 --firing-penalty $L --enc-penalty $ENC --out data/la_direct_t${T}_l${L}.pt 2>&1 | grep --line-buffered -v -i warn >> $LOG
done
echo DIRECT_DONE >> $LOG
