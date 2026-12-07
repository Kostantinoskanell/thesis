#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/nmc-snn/bin/python
DATA="data/lrtma/teacher_0.npz,data/lrtma/teacher_1.npz"
mkdir -p assets/lrtma archive/LRTMA_locomotion/logs

echo "=== Stage A: Training 3x PopSAN t2c base walkers (parallel on RTX 4060) ==="
for s in 0 1 2; do
  $PY scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.015 --enc-lam 0.0 \
    --seed $s --data $DATA --epochs 15 --out assets/lrtma/t2c_sp_s${s}_A.pt \
    > archive/LRTMA_locomotion/logs/base_s${s}_A.log 2>&1 &
done
wait

echo "=== Stage B: Sparse t2c_sp fine-tune (lam=0.3, enc_lam=0.3, parallel) ==="
for s in 0 1 2; do
  $PY scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.3 --enc-lam 0.3 \
    --seed $s --init assets/lrtma/t2c_sp_s${s}_A.pt --data $DATA --epochs 15 \
    --lr-final 5e-5 --out assets/lrtma/t2c_sp_s${s}.pt \
    > archive/LRTMA_locomotion/logs/base_s${s}_B.log 2>&1 &
done
wait

for s in 0 1 2; do
  echo "--- t2c_sp_s${s} ---"
  tail -n 5 archive/LRTMA_locomotion/logs/base_s${s}_B.log
done
echo "ALL 3 BASE t2c_sp POP-SAN WALKERS READY."
