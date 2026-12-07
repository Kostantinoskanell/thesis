#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/nmc-snn/bin/python
BASE_DATA="data/lrtma/teacher_0.npz,data/lrtma/teacher_1.npz"
mkdir -p archive/LRTMA_locomotion/logs

echo "=== Stage C: On-policy DAgger fine-tune for 3x t2c_sp walkers (parallel on RTX 4060) ==="
for s in 0 1 2; do
  $PY scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.3 --enc-lam 0.3 \
    --seed $s --init assets/lrtma/t2c_sp_s${s}_B.pt \
    --data "${BASE_DATA},data/lrtma/own_s${s}.npz" --epochs 12 --lr-final 5e-5 \
    --out assets/lrtma/t2c_sp_s${s}.pt \
    > archive/LRTMA_locomotion/logs/base_s${s}_C.log 2>&1 &
done
wait
for s in 0 1 2; do
  echo "--- t2c_sp_s${s} Stage C ---"
  tail -n 4 archive/LRTMA_locomotion/logs/base_s${s}_C.log
done
