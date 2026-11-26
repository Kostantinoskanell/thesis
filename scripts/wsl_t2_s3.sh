#!/usr/bin/env bash
# R3 S3: motion-input arms for the spiking student, T = 5, reset, direct input + membrane
# readout, exactly the S1 recipe of scripts/wsl_t2_dm.sh (12 epochs, Adam 5e-4 cosine, clip 1,
# --detach-reset, best-val epoch), rounds 0-9. Only the extra input differs:
#   delta   plain ON/OFF Delta-LiDAR channels (the MLP r9's motion channels, gain 25, lag 4)
#           as direct analog input (--motion)
#   sd      sigma-delta / send-on-delta events of the raw nearness change
#   ego     ego-motion-cancelled (efference-copy) sigma-delta events
#   lgmd    ego + 8 LGMD looming sectors
# Control (no motion input) = assets/t2/carry/seq_T5_reset_dm{,_seed1,_seed2}.pt (S1).
# Usage (Git Bash):  MSYS_NO_PATHCONV=1 wsl.exe bash scripts/wsl_t2_s3.sh <seed> <arm> [<arm> ...]
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=~/miniconda3/envs/isaac/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE NMC_T2_DATA=$HOME/t2data NMC_T2_CACHE=$HOME/t2cache
L=archive/T2_student_v2/s3_events
A=assets/t2/s3
mkdir -p $L $A
# tuned on held-out episodes (scripts/s3_tune_events.py, README section 2)
SD="sd:theta=0.01"
EGO="ego:theta=0.005,edge_mode=interval,edge=0.05"
LGMD="ego_lgmd:theta=0.005,edge_mode=interval,edge=0.05,theta_l=0.5"
R="--epochs 12 --lr 5e-4 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane --tsteps 5 --no-carry"
seed=$1; shift
sfx=""; [ "$seed" != 0 ] && sfx="_seed$seed"
tr() { name=$1; shift; [ -f "$A/${name}.pt" ] && { echo "skip $name"; return; }
       $PY -W ignore -u scripts/t2_train_snn_seq.py --seed $seed --out "$A/${name}.pt" $R "$@" \
           > "$L/train_${name}.log" 2>&1; tail -n 1 "$L/train_${name}.log"; }
for arm in "$@"; do
  case $arm in
    delta) tr seq_T5_reset_dm_delta$sfx --motion & ;;
    sd)    tr seq_T5_reset_dm_sd$sfx --events "$SD" & ;;
    ego)   tr seq_T5_reset_dm_ego$sfx --events "$EGO" & ;;
    lgmd)  tr seq_T5_reset_dm_lgmd$sfx --events "$LGMD" & ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
done
wait
echo "S3 seed $seed arms $* done"
