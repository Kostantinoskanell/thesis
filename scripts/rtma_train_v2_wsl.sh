#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/nmc-snn/bin/python
DATA="data/rtma/train_r0.npz data/rtma/train_r1.npz data/rtma/train_r2.npz"
LOGDIR=archive/RTMA_v2_heavy
mkdir -p "$LOGDIR"

echo "=== Phase 1: Training 3x ReS-RMA v2 (H=96 dual-bank bipolar ALIF) in parallel ==="
for n in 0 1 2; do
  $PY scripts/rtma_train_stage2_v2.py \
    --data $DATA --stage1 assets/rtma/s1_jrtma_net${n}.pt \
    --kind res_rma_v2 --hidden 96 --epochs 40 --steps-per-epoch 25 --batch 96 --seq-len 200 --lr 3.0e-3 \
    --seed $((200 + n)) --out assets/rtma/s2_res_rma_v2_net${n}.pt \
    > "$LOGDIR/train_res_rma_v2_net${n}.log" 2>&1 &
done
wait
echo "=== Phase 1 DONE ==="
for n in 0 1 2; do
  echo "--- ReS-RMA v2 net=$n ---"
  tail -n 12 "$LOGDIR/train_res_rma_v2_net${n}.log"
done

echo "=== Phase 2: Training 3x Re-SMA v2 (H=64 decoupled 704-synapse 3-factor SMA) in parallel ==="
for n in 0 1 2; do
  $PY scripts/rtma_train_stage2_v2.py \
    --data $DATA --stage1 assets/rtma/s1_jrtma_net${n}.pt \
    --kind re_sma_v2 --hidden 64 --epochs 40 --steps-per-epoch 25 --batch 96 --seq-len 200 --lr 3.5e-3 \
    --seed $((300 + n)) --out assets/rtma/s2_re_sma_v2_net${n}.pt \
    > "$LOGDIR/train_re_sma_v2_net${n}.log" 2>&1 &
done
wait
echo "=== Phase 2 DONE ==="
for n in 0 1 2; do
  echo "--- Re-SMA v2 net=$n ---"
  tail -n 12 "$LOGDIR/train_re_sma_v2_net${n}.log"
done
echo "ALL 6 V2 MODELS TRAINED SUCCESSFULLY."
