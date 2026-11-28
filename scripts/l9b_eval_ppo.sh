#!/usr/bin/env bash
# L9b follow-up 1: held-out evaluation of the PPO-fp final iterates (both sets) + analysis.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python; R=archive/L9b_walker_followups/results/heldout
SP=""; for s in 0 1 2; do SP="$SP --spec t2c_sp_s${s}_ppofp=data/l9b_ppo/t2c_sp_s${s}_ppofp.pt"; done
for S in heldout heldout_b; do
  $PY scripts/l9b_walktest.py --set $S $SP --workers 3 --out $R/ppofp_$S.json
  $PY scripts/l9b_analysis.py ppo $S
done
