#!/bin/bash
# D-A2 amendment 3 chain (preregistration_amendment3.json): screening(k) -> gate -> A10 -> A11 -> GIFs.
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
A3=archive/DA2_accumulate_write/amend3
L16="e-prop dev L16 nl2 s2 d5 acc12"
.venv/bin/python scripts/powered_retest.py --shift sensor --severity 0.20 --nets 0,1,2 --seed0 6000 --seeds 2 --eps 10 \
  --workers 3 --weight-log --out $A3/screening/episodes_screen.csv \
  --controllers "$L16 SNN,$L16 cs1 SNN,$L16 cs2 SNN,$L16 cs5 SNN,$L16 cs10 SNN,$L16 cs20 SNN,$L16 cs50 SNN"
.venv/bin/python $A3/choose_k.py || { echo "K CHOICE FAILED"; exit 1; }
K=$(.venv/bin/python -c "import json;print(json.load(open('$A3/screening/k_choice.json'))['chosen_k'])")
echo "chosen k = $K"
mkdir -p $A3/bitcheck
.venv/bin/python scripts/da2_bitcheck.py --workers 3 --out $A3/bitcheck --name bitcheck_amend3 \
  --units "e-prop dev L16 nl2 s2 d5 SNN|0|7000;e-prop SNN|0|7000;$L16 SNN|1|7005;$L16 th1 SNN|2|7011"
.venv/bin/python $A3/check_bitid.py || { echo "BITCHECK FAILED -- chain stopped"; exit 1; }
COMMON="--shift sensor --severity 0.20 --nets 0,1,2 --seeds 40 --eps 30 --workers 3 --weight-log --out $A3/episodes_amend3.csv"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "$L16 cs$K SNN"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "$L16 th1 dith0.0035 SNN"
.venv/bin/python scripts/da2_replay_gifs.py --amend3 > $A3/replay_gifs.log 2>&1
echo CHAIN_DONE
