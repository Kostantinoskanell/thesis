#!/bin/bash
# V3.1 unattended chain, stage 1: screen -> choose. Resumable: re-run this script after a sleep / crash.
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
L=archive/V3_1_gated_closed_loop/logs
echo "[chain1 $(date '+%F %T')] screen"
$PY scripts/v31_runner.py screen --workers 10 >> $L/screen.log 2>&1 || { echo "screen failed"; exit 1; }
if [ ! -f archive/V3_1_gated_closed_loop/choice.json ]; then
  echo "[chain1 $(date '+%F %T')] choose"
  $PY scripts/v31_choose.py > $L/choose.log 2>&1 || { echo "choose failed"; exit 1; }
fi
echo "[chain1 $(date '+%F %T')] done"
