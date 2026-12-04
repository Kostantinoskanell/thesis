#!/usr/bin/env bash
# M12f stage B: 2 extra on-policy DAgger rounds (200 mover-world eps each, T1 labels) for recipe r* (choiceA.json)
# for BOTH inputs x 3 seeds: k=1 driven by the stage-A net -> fine-tune (same recipe) from it on A-data + round k=1
# -> B1; k=2 driven by B1 -> fine-tune from B1 on A-data + both rounds -> B (= assets/m12f/B/<inp>_<r*>_B_seed<s>.pt).
# rid = 1300 + 2 * (3 * inputidx + seed) + k. Then offline eval of the B nets and the final choice.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE NMC_T2_DATA=$PWD/data/m12p
L=archive/M12f_imitation_fidelity/logs
R=$(.venv/bin/python -c "import json;print(json.load(open('archive/M12f_imitation_fidelity/choiceA.json'))['r_star'])")
for ii in 0 1; do
  if [ $ii = 0 ]; then EV="sd:theta=0.01,nmax=3,leak=1.0"; inp=sd; kind=frozen; else EV="sdtrace:theta=0.01,nmax=3,leak=1.0,lam=0.9"; inp=trace; kind=motion; fi
  for s in 0 1 2; do
    drv=assets/m12f/A/${inp}_${R}_seed$s.pt; rounds=""
    for k in 1 2; do
      rid=$(( 1300 + 2 * (3 * ii + s) + k ))
      [ -f data/m12p/round$rid.npz ] || .venv/bin/python -u scripts/m12f_collect.py --rid $rid --beta 0 --episodes 200 \
          --workers 4 --student $kind:$drv > $L/collectB_round$rid.log 2>&1
      tail -n 1 $L/collectB_round$rid.log | cut -c1-200
      rounds=${rounds:+$rounds,}$rid
      if [ $k = 1 ]; then tag=_B1; od=assets/m12f/B1; else tag=_B; od=assets/m12f/B; fi
      out=$od/${inp}_${R}${tag}_seed$s.pt
      [ -f $out ] || .venv/bin/python -W ignore -u scripts/m12f_train.py --seed $s --events "$EV" --recipes $R \
          --extra-rounds $rounds --init $drv --tag $tag --out-dir $od > $L/trainB_${inp}_k${k}_seed$s.log 2>&1
      tail -n 1 $L/trainB_${inp}_k${k}_seed$s.log
      drv=$out
    done
  done
done
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12f_offline.py eval assets/m12f/B/*.pt assets/m12f/B1/*.pt > $L/offlineB.log 2>&1
.venv/bin/python scripts/m12f_choose.py final > $L/choose_final.log 2>&1
tail -n 5 $L/choose_final.log
echo "STAGE B DONE"
