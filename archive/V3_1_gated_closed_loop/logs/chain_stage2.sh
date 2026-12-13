#!/bin/bash
# V3.1 unattended chain, stage 2+: waits for choice.json, then calib -> addendum -> main eval (d42, oor) ->
# safety eval (mon, safe, safe_d42) -> analysis -> safety analysis -> GIFs. Every step is resumable / skips when done.
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
A=archive/V3_1_gated_closed_loop
L=$A/logs
while [ ! -f $A/choice.json ]; do sleep 60; done
step() { echo "[chain2 $(date '+%F %T')] $1"; }
step calib;    $PY scripts/v31_safety.py calib --workers 10 >> $L/safety_calib.log 2>&1 || [ -f $A/preregistration_stage2.json ] || { echo calib failed; exit 1; }
if [ ! -f $A/preregistration_stage2.json ]; then
  step addendum; $PY scripts/v31_safety.py addendum > $L/safety_addendum.log 2>&1 || { echo addendum failed; exit 1; }
fi
step "eval d42"; $PY scripts/v31_runner.py eval --block d42 --workers 10 >> $L/eval_d42.log 2>&1 || { echo d42 failed; exit 1; }
step "eval oor"; $PY scripts/v31_runner.py eval --block oor --workers 10 >> $L/eval_oor.log 2>&1 || { echo oor failed; exit 1; }
step "analysis"; $PY scripts/v31_analysis.py > $L/analysis.log 2>&1 || echo "analysis failed (continuing)"
for b in mon safe safe_d42; do
  step "safety $b"; $PY scripts/v31_safety.py eval --block $b --workers 10 >> $L/safety_$b.log 2>&1 || { echo safety $b failed; exit 1; }
done
step "safety analyze"; $PY scripts/v31_safety.py analyze > $L/safety_analysis.log 2>&1 || echo "safety analyze failed"
step gifs; $PY scripts/v31_gifs.py > $L/gifs.log 2>&1 || echo "gifs failed"
step done
