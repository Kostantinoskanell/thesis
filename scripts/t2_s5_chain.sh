#!/usr/bin/env bash
# R3 S5: on-policy DAgger with the SPIKING student driving (beta = 0), one chain per arm.
# Each round: the current SNN drives 100 faulted episodes (MPC labels the clean state,
# scripts/t2_collect.py), the round is copied to the WSL data dir, and the SNN is
# FINE-TUNED from its current checkpoint on rounds 0-9 + this chain's own S5 rounds (same
# loss / recipe as scripts/wsl_t2_dm.sh, shorter schedule: 4 epochs, Adam 2e-4 cosine;
# validation split of rounds 0-9 kept identical to the original run, + 10% of the new
# episodes; best-val epoch kept). The next round is driven by the updated SNN.
#
# Round ids: rid = base + k (k = 1..3), base = 100 + 10 * arm. Episode seeds are
# t2_collect's 20000 + 1000 * rid + i, i.e. 121000+ ... far from the paired eval seeds
# (30000-30149), which the naive ids 10..21 (seeds 30000-41099) would have hit.
#
# Usage (Git Bash, Windows):
#   bash scripts/t2_s5_chain.sh <name> <seed> <init ckpt> <rid base> <workers> <reset|carry>
#   e.g. bash scripts/t2_s5_chain.sh seq_T5_reset_dm 0 assets/t2/carry/seq_T5_reset_dm.pt 100 3 reset
# Resumable: a round whose data / checkpoint already exists is skipped.
# Optional environment overrides (R3 S3; defaults = the S5 behaviour above):
#   S5_EXTRA   extra trainer args, e.g. "--events sd:theta=0.01" (event-input students)
#   S5_LOG     log dir (default archive/T2_student_v2/s5_dagger)
#   S5_ASSETS  checkpoint dir (default assets/t2/s5)
#   S5_K       rounds to run (default "1 2 3")
set -eu
cd "$(dirname "$0")/.."
name=$1; seed=$2; init=$3; base=$4; workers=$5; mode=$6
PY=/c/Users/hapos/miniconda3/envs/nmc/python.exe
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE MSYS_NO_PATHCONV=1
L=${S5_LOG:-archive/T2_student_v2/s5_dagger}
A=${S5_ASSETS:-assets/t2/s5}
mkdir -p "$L" "$A"
WIN=/mnt/c/Users/hapos/Desktop/thesis
R="--epochs 4 --lr 2e-4 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane"
if [ "$mode" = carry ]; then R="$R --carry"; else R="$R --no-carry"; fi
R="$R ${S5_EXTRA:-}"
rounds=0,1,2,3,4,5,6,7,8,9
driver=$init
for k in ${S5_K:-1 2 3}; do
  rid=$(( base + k ))
  out=$A/${name}_s5r${k}.pt
  rounds="${rounds},${rid}"
  if [ ! -f data/t2/round${rid}.npz ]; then
    $PY scripts/t2_collect.py --round $rid --beta 0 --episodes 100 --workers "$workers" \
        --student "snn:$driver" > $L/collect_round${rid}.log 2>&1
  fi
  tail -1 $L/collect_round${rid}.log
  wsl.exe bash -c "cp $WIN/data/t2/round${rid}.npz ~/t2data/"
  if [ ! -f "$out" ]; then
    wsl.exe bash -c "cd $WIN && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
        NMC_T2_DATA=\$HOME/t2data NMC_T2_CACHE=\$HOME/t2cache \
        ~/miniconda3/envs/isaac/bin/python -W ignore -u scripts/t2_train_snn_seq.py --seed $seed \
        --tsteps 5 --rounds $rounds --val-base-rounds 0,1,2,3,4,5,6,7,8,9 --init $driver $R \
        --out $out" > $L/train_${name}_s5r${k}.log 2>&1
  fi
  tail -1 $L/train_${name}_s5r${k}.log
  driver=$out
done
echo "chain $name done"
