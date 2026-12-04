#!/usr/bin/env bash
# L9c experiment 3 (EXPLORATORY): heldout_c evaluation of the on-chip-adapted chips (checkpoint = adapted conductances,
# evaluated with the empty variant, i.e. no re-programming). Comparator: dq16 under 'dev:L16 s2 d5@c' (wv_dq16 file, k0).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python; R=archive/L9c_device_walker/results/heldout_c; W=${W:-2}
SP=""; for k in 0 1 2; do for c in 0 1 2 3 4; do SP="$SP --spec t2c_sp_s${k}_onchip_c$c=data/l9c_onchip/t2c_sp_s${k}_onchip_c$c.pt"; done; done
$PY scripts/l9c_walktest.py --set heldout_c $SP --variant "" --workers $W --out $R/onchip_heldout_c.json
echo done
