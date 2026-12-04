#!/bin/bash
# D-A2 amendment 2 chain (preregistration_amendment2.json): bit-identity gate -> A7+A8 -> A9 -> replay GIFs.
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
A2D=archive/DA2_accumulate_write/amend2
mkdir -p $A2D/bitcheck $A2D/a1_rerun
.venv/bin/python scripts/da2_bitcheck.py --workers 2 --out $A2D/bitcheck --name bitcheck_amend2 \
  --units "e-prop dev L16 nl2 s2 d5 SNN|0|7000;e-prop SNN|0|7000"
.venv/bin/python scripts/powered_retest.py --shift sensor --severity 0.20 --nets 0,1,2 --seeds 2 --eps 30 --workers 3 \
  --weight-log --out $A2D/a1_rerun/episodes_a1_rerun.csv --controllers "e-prop dev L16 nl2 s2 d5 acc12 SNN"
.venv/bin/python $A2D/check_bitid.py || { echo "BITCHECK FAILED -- chain stopped"; exit 1; }
COMMON="--shift sensor --severity 0.20 --nets 0,1,2 --seeds 40 --eps 30 --workers 3 --weight-log --out $A2D/episodes_amend2.csv"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "e-prop dev L16 nl2 s2 d5 acc12 th1 SNN,e-prop dev L8 nl3 s5 d5 acc12 th1 SNN"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN"
.venv/bin/python scripts/da2_replay_gifs.py --amend2 > $A2D/replay_gifs.log 2>&1
echo CHAIN_DONE
