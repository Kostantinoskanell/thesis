#!/bin/bash
# D-A2 evaluation (pre-registered order: A1+A2, then A3, then A4). Resumable: re-run to continue.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
OUT=archive/DA2_accumulate_write/episodes_da2.csv
COMMON="--shift sensor --severity 0.20 --nets 0,1,2 --seeds 40 --eps 30 --workers 4 --weight-log --out $OUT"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "e-prop dev L16 nl2 s2 d5 acc12 SNN,e-prop dev L8 nl3 s5 d5 acc12 SNN"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "e-prop dev L16 acc12 SNN"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "Anchor dev L16 nl2 s2 d5 acc12 SNN"
