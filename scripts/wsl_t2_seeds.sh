#!/usr/bin/env bash
# T2 seeds_energy: seed replication of the direct-input + membrane-readout reset students.
# Recipe identical to scripts/wsl_t2_dm.sh (12 epochs, Adam 5e-4 cosine, clip 1,
# --detach-reset, best-val epoch, --encoding direct --readout membrane, --no-carry).
# At most 3 jobs at a time (shared CPU). Seed-2 dataset cache is built by the first seed-2
# job alone, before the other seed-2 jobs start.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
       NMC_T2_DATA=$HOME/t2data NMC_T2_CACHE=$HOME/t2cache
L=archive/T2_student_v2/seeds_energy
R="--epochs 12 --lr 5e-4 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane --no-carry"
tr() { name=$1; seed=$2; shift 2; $PY -W ignore -u scripts/t2_train_snn_seq.py --seed $seed \
         --out "assets/t2/carry/${name}.pt" $R "$@" > "$L/train_${name}.log" 2>&1; }
tr seq_T20_reset_dm_seed2 2 --tsteps 20 &
tr seq_T10_reset_dm_seed1 1 --tsteps 10 &
tr seq_T5_reset_dm_seed1  1 --tsteps 5 &
wait
tr seq_T1_reset_dm_seed2  2 --tsteps 1 &
tr seq_T10_reset_dm_seed2 2 --tsteps 10 &
tr seq_T5_reset_dm_seed2  2 --tsteps 5 &
wait
echo "seed replication training done"
