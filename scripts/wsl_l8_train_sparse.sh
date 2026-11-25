#!/usr/bin/env bash
# L8 follow-up: sparser T=1 carried-state walkers (stronger hidden + encoder firing penalties),
# warm-started from the T=1 carry walker. WSL isaac env, GPU.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/miniconda3/envs/isaac/bin/python
LOG=archive/L8_temporal_shrink/train_sparse.log
for L in ${LAMS:-0.1 0.3}; do
  echo "=== T=1 carry lambda=$L enc=$L ===" >> $LOG
  $PY scripts/l8_distill_tshrink.py --T 1 --carry --init-weights data/l8_t1_carry.pt \
      --firing-penalty $L --enc-penalty $L --out data/l8_t1_carry_sp${L}.pt 2>&1 | grep -v -i warn >> $LOG
done
echo TRAIN_DONE >> $LOG
