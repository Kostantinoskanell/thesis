#!/usr/bin/env bash
# L9c experiment 3 (EXPLORATORY): on-chip adaptation of dq16_s{k} on L16 s2 d5 chips 0-4 (one process at a time).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python; D=data/l9c_onchip; LG=archive/L9c_device_walker/logs/onchip
mkdir -p $D $LG
for k in 0 1 2; do for c in 0 1 2 3 4; do
  R=$D/chipround_s${k}_c$c.npz; O=$D/t2c_sp_s${k}_onchip_c$c.pt
  [ -f $R ] || $PY scripts/l9b_collect_dev.py --variant "dev:L16 s2 d5@$c" --student data/l9b_qat/t2c_sp_s${k}_dq16.pt --beta 0 \
      --seed $((10400000 + 10 * k + c)) --n-envs 128 --out $R > $LG/collect_s${k}_c$c.log 2>&1
  [ -f $O ] || $PY scripts/l9c_onchip.py --init data/l9b_qat/t2c_sp_s${k}_dq16.pt --data $R --chip $c --seed $k --out $O > $LG/onchip_s${k}_c$c.log 2>&1
  echo "[$(date +%H:%M)] s$k c$c done" >> $LG/progress.log
done; done
echo done >> $LG/progress.log
