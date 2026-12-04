#!/bin/bash
# re-render the replay GIFs with a readable title after amendment 1 finishes (worker budget)
cd "$(dirname "$0")/../.."
while kill -0 $(cat archive/DA2_accumulate_write/run_eval2.pid) 2>/dev/null; do sleep 30; done
export OMP_NUM_THREADS=1
.venv/bin/python scripts/da2_replay_gifs.py --net 0 --seed 7002 --eps 21,22 > archive/DA2_accumulate_write/replay_gifs2.log 2>&1
echo RENDER_DONE >> archive/DA2_accumulate_write/replay_gifs2.log
