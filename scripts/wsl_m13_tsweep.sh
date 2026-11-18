#!/usr/bin/env bash
# M13: timestep-reduction sweep. E1 showed that T (=20) and per-tick neuron-state updates,
# not spikes, dominate the SNN's energy; this trains the same ALIF navigator (original M3
# data, 25 epochs, same recipe) at smaller T so the closed-loop cost of shrinking T can be
# measured instead of extrapolated. GPU (WSL "isaac" env). Two runs at a time.
# Usage: bash scripts/wsl_m13_tsweep.sh [seed]
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
SEED=${1:-0}
mkdir -p assets/snn_tsweep archive/M13_tsweep
run() {
  local t=$1
  $PY -W ignore scripts/train_snn_go2.py --tsteps "${t}" \
      --out "assets/snn_tsweep/snn_T${t}_seed${SEED}.pt" --figdir "archive/M13_tsweep/train_T${t}_seed${SEED}" \
      --epochs 25 --seed "${SEED}" --device cuda > "archive/M13_tsweep/train_T${t}_seed${SEED}.log" 2>&1
}
run 5 & run 10 & wait
echo "M13 T-sweep training done (seed ${SEED})"
