#!/bin/bash
# AV chain A: loom screening (2 workers) -> mechanical choice -> loom evaluation (2 workers)
cd /home/ricky-stanicky/Bobot_Kanellos/thesis
export OMP_NUM_THREADS=1
.venv/bin/python -u scripts/av_runner.py --exp screen --workers 2 > archive/AV_avoidability/logs/screen.log 2>&1 || exit 1
.venv/bin/python scripts/av_choose.py > archive/AV_avoidability/logs/choose.log 2>&1 || exit 1
.venv/bin/python -u scripts/av_runner.py --exp lm_none,lm_fast_movers,lm_pursuer,lm_crowd --workers 2 > archive/AV_avoidability/logs/lm.log 2>&1
