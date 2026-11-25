#!/usr/bin/env bash
# T2 carry study: sequence-trained spiking students (no-motion input, rounds 0..9, faults on,
# seed 0, scratch init, 12 epochs, Adam 5e-4 cosine, grad-clip 1, surrogate gradient not
# propagated through the reset/adaptation spike terms (--detach-reset), best-val epoch kept),
# T in {20, 10, 5} x
#   carry      membrane + ALIF adaptation carried across decisions (the specified carry)
#   carrymem   membrane carried, adaptation restarted each decision (ablation)
#   reset      every decision from rest (same trainer / windows / recipe = control)
# plus a longer-trained T = 20 reset baseline with the old trainer's sampling and gradient
# (K = 1 shuffled decisions, batch 256, 30 epochs, lr 1e-3 warm-up + cosine).
# GPU (WSL isaac env), Triton fused ALIF loop; waves of <= 4 jobs (8 GB GPU, busy CPU).
# Data are read from a local copy (~/t2data, NMC_T2_DATA) because /mnt/c is slow under load.
# (A first attempt with lr 2e-3 and no reset detach diverged; see carry/README.md.)
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
export OMP_NUM_THREADS=1 NMC_T2_DATA=$HOME/t2data NMC_T2_CACHE=$HOME/t2cache
mkdir -p "$NMC_T2_DATA" assets/t2/carry archive/T2_student_v2/carry
[ -f "$NMC_T2_DATA/round9.npz" ] || cp data/t2/round*.npz "$NMC_T2_DATA/"
L=archive/T2_student_v2/carry
R="--epochs 12 --lr 5e-4 --clip 1.0 --detach-reset --select best"
tr() { name=$1; shift; $PY -W ignore -u scripts/t2_train_snn_seq.py --seed 0 \
         --out "assets/t2/carry/${name}.pt" "$@" > "$L/train_${name}.log" 2>&1; }
tr seq_T20_carry $R --tsteps 20 --carry &
ls "$NMC_T2_CACHE"/*.npz > /dev/null 2>&1 || sleep 400     # first job builds the dataset cache
tr seq_T10_carry $R --tsteps 10 --carry &
tr seq_T5_carry  $R --tsteps 5  --carry &
tr seq_T20_carrymem $R --tsteps 20 --carry --no-carry-adapt &
wait
tr seq_T10_carrymem $R --tsteps 10 --carry --no-carry-adapt &
tr seq_T5_carrymem  $R --tsteps 5  --carry --no-carry-adapt &
tr seq_T20_reset $R --tsteps 20 --no-carry &
tr seq_T10_reset $R --tsteps 10 --no-carry &
wait
tr seq_T5_reset  $R --tsteps 5  --no-carry &
tr seq_T20_reset_long --epochs 30 --tsteps 20 --no-carry --K 1 --batch 256 --lr 1e-3 --lr-min 5e-6 \
   --warmup 1 --select best &
wait
echo "T2 carry training done"
