#!/usr/bin/env bash
# M11: train the four leave-one-family-out domain-randomised ALIF navigators on the GPU
# (WSL "isaac" env, torch+CUDA; snntorch installed with --no-deps). Two at a time.
# 9 epochs on the 3x-augmented data = ~27 passes-equivalent over the original 61k steps,
# comparable to M3's 25 epochs. Usage: bash scripts/wsl_m11_train.sh [seed]
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
SEED=${1:-0}
mkdir -p assets/snn_dr archive/M11_dr_alif
run() {
  local h=$1
  $PY -W ignore scripts/train_snn_go2.py --data "data/imitation_go2_dagger_dr_ho-${h}.npz" \
      --out "assets/snn_dr/snn_dr_ho-${h}_seed${SEED}.pt" --figdir "archive/M11_dr_alif/train_ho-${h}" \
      --epochs 9 --seed "${SEED}" --device cuda > "archive/M11_dr_alif/train_ho-${h}_seed${SEED}.log" 2>&1
}
run dropout & run sensor_bias & wait
run sensor_range & run goal_drift & wait
echo "M11 training done (seed ${SEED})"
