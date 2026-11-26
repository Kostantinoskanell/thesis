#!/usr/bin/env bash
# R3 S3 + S5 control for the sigma-delta-event students: the same fine-tuning as their S5 chain
# (scripts/t2_s5_chain.sh with S5_EXTRA="--events sd:theta=0.01", 2 x 4 epochs, Adam 2e-4 cosine,
# best-val epoch) but on rounds 0-9 only (no on-policy data). Seeds 0-2, T = 5.
# Usage (Git Bash): MSYS_NO_PATHCONV=1 wsl.exe bash scripts/wsl_t2_s3_s5control.sh
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
       NMC_T2_DATA=$HOME/t2data NMC_T2_CACHE=$HOME/t2cache
L=archive/T2_student_v2/s3_events/s5
A=assets/t2/s3/s5
mkdir -p $L $A
R="--epochs 4 --lr 2e-4 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane --no-carry --events sd:theta=0.01"
chain() { name=$1; seed=$2; drv=$3
  for k in 1 2; do
    out=$A/${name}_ctrl${k}.pt
    [ -f $out ] || $PY -W ignore -u scripts/t2_train_snn_seq.py --seed $seed --tsteps 5 --rounds 0,1,2,3,4,5,6,7,8,9 \
        --val-base-rounds 0,1,2,3,4,5,6,7,8,9 --init $drv $R --out $out > $L/train_${name}_ctrl${k}.log 2>&1
    drv=$out
  done; }
chain seq_T5_reset_dm_sd 0 assets/t2/s3/seq_T5_reset_dm_sd.pt &
chain seq_T5_reset_dm_sd_seed1 1 assets/t2/s3/seq_T5_reset_dm_sd_seed1.pt &
chain seq_T5_reset_dm_sd_seed2 2 assets/t2/s3/seq_T5_reset_dm_sd_seed2.pt &
wait
echo "S3+S5 no-new-data control done"
