#!/usr/bin/env bash
# L9b: held-out evaluations of the UN-fine-tuned walker (base) + teacher, both sets (no dependency on L9b training).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python; R=archive/L9b_walker_followups/results/heldout; W=${W:-3}
SP=""; for s in 0 1 2; do SP="$SP --spec t2c_sp_s$s=data/l9_final/t2c_sp_s$s.pt"; done
DEV=(--variant "" --variant "dev:L16@0" --variant "dev:L32@0" --variant "dev:L8@0" --variant "dev:L64@0")
for i in 0 1 2 3 4; do DEV+=(--variant "dev:L16 s2 d5@$i" --variant "dev:L32 s2 d5@$i"); done
for S in heldout heldout_b; do
  $PY scripts/l9b_walktest.py --set $S $SP "${DEV[@]}" --workers $W --out $R/base_dev_$S.json
  [ $S = heldout_b ] && $PY scripts/l9b_walktest.py --set $S --spec teacher=teacher --workers 1 --out $R/teacher_$S.json
done
echo done
