#!/usr/bin/env bash
# L9c experiment 1 (prereg_l9c_wv.json): heldout_c evaluation, write-verify k = 0/1/3 at L16/L32 s2 d5, chips 0-4.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python; R=archive/L9c_device_walker/results/heldout_c; W=${W:-3}; SET=${SET:-heldout_c}
mkdir -p $R
V=(--variant "" --variant "dev:L16@0" --variant "dev:L32@0")
for i in 0 1 2 3 4; do for k in 0 1 3; do V+=(--variant "devwv:L16 s2 d5 k$k@$i" --variant "devwv:L32 s2 d5 k$k@$i"); done; done
for A in ${ARMS:-base dq16 dq32 dq16r2}; do
  SP=""
  for s in 0 1 2; do
    if [ "$A" = base ]; then SP="$SP --spec t2c_sp_s${s}=data/l9_final/t2c_sp_s${s}.pt";
    else SP="$SP --spec t2c_sp_s${s}_$A=data/l9b_qat/t2c_sp_s${s}_$A.pt"; fi
  done
  $PY scripts/l9c_walktest.py --set $SET $SP "${V[@]}" --workers $W --out $R/wv_${A}_$SET.json
done
echo done
