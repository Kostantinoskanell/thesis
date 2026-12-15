#!/bin/bash
# L-C5 bulk driver (resumable: re-run this script; finished units are skipped)
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
P=/c/Users/hapos/miniconda3/envs/nmc/python.exe
O=archive/LC5_terrain_walker_stack/results
$P scripts/lc5_run.py --arms a_kin,b_l9,c_sstar,t_teacher,c2_sstar_fl --nets 0,1,2 --blocks 0-39 --workers 6 --out $O
$P scripts/lc5_run.py --arms b_l9_ice,c_sstar_ice,b_l9_weak,c_sstar_weak --nets 0,1,2 --blocks 0-3 --workers 6 --out $O
echo "[run_all] DONE $(date)"
