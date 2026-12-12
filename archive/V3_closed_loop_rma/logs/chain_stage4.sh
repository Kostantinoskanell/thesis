#!/bin/bash
# stage-4 evaluation (after the addendum): mon -> safe -> analyze (resumable)
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
L=archive/V3_closed_loop_rma/logs
$PY scripts/v3_safety.py eval --block mon  --workers 13 >> $L/safety_mon.log 2>&1 || exit 1
$PY scripts/v3_safety.py eval --block safe --workers 13 >> $L/safety_safe.log 2>&1 || exit 2
$PY scripts/v3_safety.py analyze > $L/safety_analysis.log 2>&1 || exit 3
echo CHAIN4 DONE
