#!/usr/bin/env bash
# T2: train the spiking students (ALIF T=20) on all MPC-teacher DAgger rounds, GPU, two variants in parallel.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
R=${1:-0,1,2,3,4,5,6,7,8,9}
SEED=${2:-0}
$PY -W ignore scripts/t2_train_snn.py --rounds "$R" --labels soft --faults --motion --epochs 12 --seed "$SEED" \
    --out "assets/t2/snn_motion_seed${SEED}.pt" --device cuda > "archive/T2_student_v2/train_snn_motion_seed${SEED}.log" 2>&1 &
$PY -W ignore scripts/t2_train_snn.py --rounds "$R" --labels soft --faults --epochs 12 --seed "$SEED" \
    --out "assets/t2/snn_nomotion_seed${SEED}.pt" --device cuda > "archive/T2_student_v2/train_snn_nomotion_seed${SEED}.log" 2>&1 &
wait
echo "T2 SNN training done (seed ${SEED})"
