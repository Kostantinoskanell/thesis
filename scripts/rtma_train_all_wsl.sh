#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/nmc-snn/bin/python
DATA="data/rtma/train_r0.npz data/rtma/train_r1.npz data/rtma/train_r2.npz"

echo "=== STAGE 1: J-RTMA Latency Threshold-Gain Manifold (3 seeds) ==="
for n in 0 1 2; do
  $PY scripts/rtma_train_stage1.py \
    --data $DATA --net $n --mode film --latency-manifold \
    --epochs 20 --seed $n --out assets/rtma/s1_jrtma_net${n}.pt
done

echo "=== STAGE 2: Online Latent Estimators (4 kinds x 3 seeds = 12 models) ==="
for kind in cnn_rma res_rma re_sma raw_s_rma; do
  for n in 0 1 2; do
    echo "--- Training $kind net=$n ---"
    $PY scripts/rtma_train_stage2.py \
      --data $DATA --stage1 assets/rtma/s1_jrtma_net${n}.pt \
      --kind $kind --epochs 30 --steps-per-epoch 16 --batch 64 --seq-len 200 \
      --seed $n --out assets/rtma/s2_${kind}_jrtma_net${n}.pt
  done
done
echo "=== ALL 15 MODELS TRAINED ==="
