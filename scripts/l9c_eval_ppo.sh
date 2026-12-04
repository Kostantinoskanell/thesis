#!/usr/bin/env bash
# L9c experiment 2 (prereg_l9c_ppo.json): heldout_c evaluation of dq16, cPPO16, dPPO16 (final iterates).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python; R=archive/L9c_device_walker/results/heldout_c; W=${W:-6}; SET=${SET:-heldout_c}
mkdir -p $R
V=(--variant "" --variant "dev:L16@0")
for i in 0 1 2 3 4; do V+=(--variant "dev:L16 s2 d5@$i" --variant "dev:L32 s2 d5@$i" --variant "devwv:L16 s2 d5 k3@$i"); done
SP=""
for s in 0 1 2; do
  SP="$SP --spec t2c_sp_s${s}_dq16=data/l9b_qat/t2c_sp_s${s}_dq16.pt"
  SP="$SP --spec t2c_sp_s${s}_cppo16=data/l9c_ppo/t2c_sp_s${s}_cppo16.pt"
  SP="$SP --spec t2c_sp_s${s}_dppo16=data/l9c_ppo/t2c_sp_s${s}_dppo16.pt"
done
$PY scripts/l9c_walktest.py --set $SET $SP "${V[@]}" --workers $W --out $R/ppo_$SET.json
echo done
