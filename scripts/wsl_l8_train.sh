#!/usr/bin/env bash
# L8 temporal-shrinking sweep (WSL isaac env, GPU). Same recipe for every run; only T / carry change.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/miniconda3/envs/isaac/bin/python
LOG=archive/L8_temporal_shrink/train.log
for T in ${RESET_TS:-8 5 4 3 2 1}; do
  echo "=== T=$T reset ===" >> $LOG
  $PY scripts/l8_distill_tshrink.py --T $T --out data/l8_t${T}.pt 2>&1 | grep -v -i warn >> $LOG
done
for T in ${CARRY_TS:-1 2 3 5}; do
  echo "=== T=$T carry ===" >> $LOG
  $PY scripts/l8_distill_tshrink.py --T $T --carry --out data/l8_t${T}_carry.pt 2>&1 | grep -v -i warn >> $LOG
done
echo TRAIN_DONE >> $LOG
