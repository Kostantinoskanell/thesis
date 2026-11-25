#!/usr/bin/env bash
# R3 S1 last arm: MLP-feature distillation (BKDSNN-style) into the direct + membrane reset
# student. Same recipe as scripts/wsl_t2_dm.sh / wsl_t2_seeds.sh plus
#   --kd-teacher assets/t2/mlp_r9_motion.pt --kd-weight 1.0
# (MSE between the SNN hidden layers' time-averaged spike rates, through a learned 512x512
# projection, and the MLP r9 + motion post-ReLU hidden activations; the MLP gets its own
# motion input, the SNN its no-motion direct input). Seed 0, T = 20 and T = 5.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
       NMC_T2_DATA=$HOME/t2data NMC_T2_CACHE=$HOME/t2cache
L=archive/T2_student_v2/seeds_energy
R="--epochs 12 --lr 5e-4 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane --no-carry"
KD="--kd-teacher assets/t2/mlp_r9_motion.pt --kd-weight 1.0"
tr() { name=$1; shift; $PY -W ignore -u scripts/t2_train_snn_seq.py --seed 0 \
         --out "assets/t2/carry/${name}.pt" $R $KD "$@" > "$L/train_${name}.log" 2>&1; }
tr seq_T20_reset_dm_kd --tsteps 20
# sequential (CPU budget: shared host)
tr seq_T5_reset_dm_kd --tsteps 5
echo "KD training done"
