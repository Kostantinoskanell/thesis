#!/usr/bin/env bash
# R3 S5 control: the same fine-tuning chain as scripts/t2_s5_chain.sh (3 x 4 epochs, Adam 2e-4
# cosine, best-val epoch) but WITHOUT the on-policy rounds (rounds 0-9 only). Separates
# "the SNN's own rollouts help" from "a few more low-lr epochs help". One chain per seed, T = 5.
# Usage: bash scripts/wsl_t2_s5_control.sh          # reset students, seeds 0-2
#        bash scripts/wsl_t2_s5_control.sh carry    # carry student (seed 0) only
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
       NMC_T2_DATA=$HOME/t2data NMC_T2_CACHE=$HOME/t2cache
L=archive/T2_student_v2/s5_dagger
A=assets/t2/s5
R="--epochs 4 --lr 2e-4 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane"
chain() { name=$1; seed=$2; drv=$3; mode=$4
  for k in 1 2 3; do
    out=$A/${name}_ctrl${k}.pt
    $PY -W ignore -u scripts/t2_train_snn_seq.py --seed $seed --tsteps 5 --rounds 0,1,2,3,4,5,6,7,8,9 \
        --val-base-rounds 0,1,2,3,4,5,6,7,8,9 --init $drv $R $mode --out $out > $L/train_${name}_ctrl${k}.log 2>&1
    drv=$out
  done; }
if [ "${1:-}" = carry ]; then
  chain seq_T5_carry_dm 0 assets/t2/carry/seq_T5_carry_dm.pt --carry
else
  chain seq_T5_reset_dm 0 assets/t2/carry/seq_T5_reset_dm.pt --no-carry &
  chain seq_T5_reset_dm_seed1 1 assets/t2/carry/seq_T5_reset_dm_seed1.pt --no-carry &
  chain seq_T5_reset_dm_seed2 2 assets/t2/carry/seq_T5_reset_dm_seed2.pt --no-carry &
  wait
fi
echo "S5 no-new-data control done"
