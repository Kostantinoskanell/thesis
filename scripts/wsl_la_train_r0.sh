#!/usr/bin/env bash
# L-A round 0: BC on teacher rollouts only (WSL isaac env, GPU).
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/miniconda3/envs/isaac/bin/python
LOG=archive/LA_cpg_residual/train_r0.log
echo "=== mlp+cpg r0 ===" >> $LOG
$PY scripts/la_distill.py --kind mlp --epochs 60 --out data/la_mlp_r0.pt 2>&1 | grep -v -i warn >> $LOG
echo "=== snn T=3 carry r0 ===" >> $LOG
$PY scripts/la_distill.py --kind snn --T 3 --carry --epochs 60 --out data/la_snn_t3c_r0.pt 2>&1 | grep -v -i warn >> $LOG
echo TRAIN_DONE >> $LOG
