#!/usr/bin/env bash
# L9b follow-up 2: held-out evaluation of the device-fine-tuned walkers (prereg_qat.json devices + extras).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python; R=archive/L9b_walker_followups/results/heldout; W=${W:-3}
DEV=(--variant "" --variant "dev:L16@0" --variant "dev:L32@0" --variant "dev:L8@0" --variant "dev:L64@0")
for i in 0 1 2 3 4; do DEV+=(--variant "dev:L16 s2 d5@$i" --variant "dev:L32 s2 d5@$i"); done
for A in ${ARMS:-dq16 dq32}; do
  SP=""; for s in 0 1 2; do SP="$SP --spec t2c_sp_s${s}_$A=data/l9b_qat/t2c_sp_s${s}_$A.pt"; done
  for S in heldout heldout_b; do
    $PY scripts/l9b_walktest.py --set $S $SP "${DEV[@]}" --workers $W --out $R/${A}_dev_$S.json
  done
done
echo done
