#!/bin/bash
# I11 job chains (<= 5 CPU processes in total). Usage: bash chains.sh A|B|C
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
L=archive/I11_spiking_range_forecaster/logs
case "$1" in
A) until grep -q episodes $L/features_val.log; do sleep 20; done
   for s in 0 1 2; do [ -f data/i11/models/snn_s$s.done ] || { $PY scripts/i11_train.py --kind snn --seed $s --epochs 40 > $L/train_snn_s$s.log 2>&1 && touch data/i11/models/snn_s$s.done; }; done ;;
B) until grep -q "\[240/240\]" $L/collect_test.log; do sleep 20; done
   for s in 0 1 2; do [ -f data/i11/models/mlp_s$s.done ] || { $PY scripts/i11_train.py --kind mlp --seed $s --epochs 40 > $L/train_mlp_s$s.log 2>&1 && touch data/i11/models/mlp_s$s.done; }; done ;;
C) until grep -q "\[240/240\]" $L/collect_test.log; do sleep 20; done
   [ -f archive/I11_spiking_range_forecaster/results/tune_kalman.json ] || $PY scripts/i11_tune.py --which kalman --workers 3 > $L/tune_kalman.log 2>&1
   [ -f archive/I11_spiking_range_forecaster/results/tune_blob.json ] || $PY scripts/i11_tune.py --which blob --workers 3 > $L/tune_blob.log 2>&1 ;;
esac
echo "chain $1 finished $(date)" >> $L/chains.log
