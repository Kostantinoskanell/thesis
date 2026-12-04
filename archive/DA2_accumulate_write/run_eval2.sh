#!/bin/bash
# D-A2 amendment 1 (preregistration_amendment1.json): runs after run_eval.sh has finished.
cd "$(dirname "$0")/../.."
while kill -0 $(cat archive/DA2_accumulate_write/run_eval.pid) 2>/dev/null; do sleep 30; done
export OMP_NUM_THREADS=1
# episode replay GIFs (2 processes) in the gap between the runs (worker budget <= 4)
.venv/bin/python scripts/da2_replay_gifs.py --net 0 --seed 7002 --eps 21,22 > archive/DA2_accumulate_write/replay_gifs.log 2>&1
OUT=archive/DA2_accumulate_write/episodes_da2_amend1.csv
COMMON="--shift sensor --severity 0.20 --nets 0,1,2 --seeds 40 --eps 30 --workers 4 --weight-log --out $OUT"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "e-prop dev L16 nl2 s2 d5 acc12 gt SNN"
.venv/bin/python scripts/powered_retest.py $COMMON --controllers "e-prop dev L16 acc12 gt SNN"
