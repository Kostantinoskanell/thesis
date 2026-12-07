#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/nmc-snn/bin/python
DATA="data/lrtma/shift_r0.npz data/lrtma/shift_r1.npz data/lrtma/shift_r2_dag.npz"
LOGDIR=archive/LRTMA_locomotion/logs
mkdir -p "$LOGDIR" assets/lrtma

echo "=== Phase 2: Stage-2 L-ReS-RMA (H=96 dual-bank bipolar ALIF, 3 seeds parallel) ==="
for s in 0 1 2; do
  $PY scripts/lrtma_train_stage2.py \
    --data $DATA --stage1 assets/lrtma/s1_popsan_tm_s${s}.pt \
    --kind res_rma --hidden 96 --epochs 30 --steps-per-epoch 25 --batch 128 --seq-len 200 --lr 3.0e-3 \
    --seed $((200 + s)) --out assets/lrtma/s2_res_rma_s${s}.pt \
    > "$LOGDIR/s2_res_rma_s${s}.log" 2>&1 &
done
wait
for s in 0 1 2; do
  echo "--- L-ReS-RMA s$s ---"
  tail -n 4 "$LOGDIR/s2_res_rma_s${s}.log"
done

echo "=== Phase 3: Stage-2 L-Re-SMA (896 decoupled 3-factor plastic synapses, 3 seeds parallel) ==="
for s in 0 1 2; do
  $PY scripts/lrtma_train_stage2.py \
    --data $DATA --stage1 assets/lrtma/s1_popsan_tm_s${s}.pt \
    --kind re_sma --hidden 64 --epochs 30 --steps-per-epoch 25 --batch 128 --seq-len 200 --lr 3.5e-3 \
    --seed $((300 + s)) --out assets/lrtma/s2_re_sma_s${s}.pt \
    > "$LOGDIR/s2_re_sma_s${s}.log" 2>&1 &
done
wait
for s in 0 1 2; do
  echo "--- L-Re-SMA s$s ---"
  tail -n 4 "$LOGDIR/s2_re_sma_s${s}.log"
done

echo "=== Phase 4a: Stage-2 L-CNN-RMA (1D-CNN win=25, 3 seeds parallel) ==="
for s in 0 1 2; do
  $PY scripts/lrtma_train_stage2.py \
    --data $DATA --stage1 assets/lrtma/s1_popsan_tm_s${s}.pt \
    --kind cnn_rma --epochs 30 --steps-per-epoch 25 --batch 128 --seq-len 200 --lr 2.5e-3 \
    --seed $((400 + s)) --out assets/lrtma/s2_cnn_rma_s${s}.pt \
    > "$LOGDIR/s2_cnn_rma_s${s}.log" 2>&1 &
done
wait
for s in 0 1 2; do
  echo "--- L-CNN-RMA s$s ---"
  tail -n 4 "$LOGDIR/s2_cnn_rma_s${s}.log"
done

echo "=== Phase 4b: Stage-2 L-Raw-S-RMA (no-reafference ablation, 3 seeds parallel) ==="
for s in 0 1 2; do
  $PY scripts/lrtma_train_stage2.py \
    --data $DATA --stage1 assets/lrtma/s1_popsan_tm_s${s}.pt \
    --kind raw_s_rma --hidden 96 --epochs 30 --steps-per-epoch 25 --batch 128 --seq-len 200 --lr 3.0e-3 \
    --seed $((500 + s)) --out assets/lrtma/s2_raw_s_rma_s${s}.pt \
    > "$LOGDIR/s2_raw_s_rma_s${s}.log" 2>&1 &
done
wait
for s in 0 1 2; do
  echo "--- L-Raw-S-RMA s$s ---"
  tail -n 4 "$LOGDIR/s2_raw_s_rma_s${s}.log"
done

echo "ALL 12 L-RTMA STAGE-2 ADAPTERS TRAINED SUCCESSFULLY."
