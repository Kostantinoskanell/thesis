#!/usr/bin/env bash
# T2 readout/encoding study (lead request, Nov 25): direct analog input (--encoding direct)
# + leaky-integrator membrane readout (--readout membrane), same recipe as wsl_t2_carry.sh
# (12 epochs, Adam 5e-4 cosine, clip 1, --detach-reset, best-val epoch), no-motion input.
#   seq_T20_reset_dm           isolates the encoding/readout fix vs snn_nomotion_seed0
#   seq_T{20,10,5}_carry_dm    specified carry (membrane + adaptation + output membrane)
#   seq_T{10,5}_reset_dm       T-reduction controls without carry
#   seq_T20_reset_dmtet        + per-tick soft-label KL (TET, weight 1)
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
export OMP_NUM_THREADS=1 NMC_T2_DATA=$HOME/t2data NMC_T2_CACHE=$HOME/t2cache
L=archive/T2_student_v2/carry
R="--epochs 12 --lr 5e-4 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane"
tr() { name=$1; shift; $PY -W ignore -u scripts/t2_train_snn_seq.py --seed 0 \
         --out "assets/t2/carry/${name}.pt" "$@" > "$L/train_${name}.log" 2>&1; }
tr seq_T20_reset_dm $R --tsteps 20 --no-carry &
tr seq_T20_carry_dm $R --tsteps 20 --carry &
tr seq_T10_carry_dm $R --tsteps 10 --carry &
wait
tr seq_T5_carry_dm  $R --tsteps 5 --carry &
tr seq_T10_reset_dm $R --tsteps 10 --no-carry &
tr seq_T5_reset_dm  $R --tsteps 5 --no-carry &
tr seq_T20_reset_dmtet $R --tsteps 20 --no-carry --tet 1.0 &
wait
echo "T2 direct+membrane training done"
