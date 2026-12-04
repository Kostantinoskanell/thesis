#!/usr/bin/env bash
# M12f stage A: the 8 pre-registered recipes x 2 inputs x 3 seeds (one process per input+seed, 8 recipes each),
# two lanes in parallel (sd lane, trace lane) -> assets/m12f/A/; then offline eval of every net and choiceA.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE NMC_T2_DATA=$PWD/data/m12p
L=archive/M12f_imitation_fidelity/logs
lane() {  # events name
  for s in 0 1 2; do
    .venv/bin/python -W ignore -u scripts/m12f_train.py --seed $s --events "$1" --recipes all \
        --out-dir assets/m12f/A > $L/trainA_$2_seed$s.log 2>&1
    tail -n 1 $L/trainA_$2_seed$s.log
  done
}
lane "sd:theta=0.01,nmax=3,leak=1.0" sd & p1=$!
lane "sdtrace:theta=0.01,nmax=3,leak=1.0,lam=0.9" trace & p2=$!
wait $p1 $p2
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12f_offline.py eval assets/m12f/A/*.pt > $L/offlineA.log 2>&1
.venv/bin/python scripts/m12f_choose.py stageA > $L/chooseA.log 2>&1
tail -n 3 $L/chooseA.log
echo "STAGE A DONE"
