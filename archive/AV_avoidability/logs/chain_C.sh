#!/bin/bash
cd /home/ricky-stanicky/Bobot_Kanellos/thesis
export OMP_NUM_THREADS=1
while kill -0 818519 2>/dev/null; do sleep 30; done
.venv/bin/python -u scripts/av_runner.py --exp pv_none --workers 2 > archive/AV_avoidability/logs/pv_none.log 2>&1
