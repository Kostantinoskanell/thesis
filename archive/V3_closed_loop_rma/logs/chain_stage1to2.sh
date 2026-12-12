#!/bin/bash
# waits for the screen, then: choose -> eval d42 -> oor -> dose -> stage-4 calibration (all resumable)
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
L=archive/V3_closed_loop_rma/logs
until grep -q "screen done" $L/screen.log; do sleep 20; done
[ -f archive/V3_closed_loop_rma/choice.json ] || $PY scripts/v3_choose.py > $L/choose.log 2>&1 || exit 1
$PY scripts/v3_runner.py eval --block d42  --workers 14 >> $L/eval_d42.log 2>&1 || exit 2
$PY scripts/v3_runner.py eval --block oor  --workers 14 >> $L/eval_oor.log 2>&1 || exit 3
$PY scripts/v3_runner.py eval --block dose --workers 14 >> $L/eval_dose.log 2>&1 || exit 4
$PY scripts/v3_safety.py calib --workers 14 >> $L/safety_calib.log 2>&1 || exit 5
echo CHAIN DONE
