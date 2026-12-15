#!/usr/bin/env bash
# Wait for S1b, compute the S2 lagrange budget eps = max(0.03, mean S1b MSE over it 550-599) (PLAN 8.3/8.3b), launch
# S2 (lr 1e-6 from the lr pilot, PLAN 8.3a). Idempotent: S2 itself skips finished arms.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
while [ ! -f "$A/t1s_s1b/p_dsnn+scan64+nc_s0.pt" ]; do sleep 60; done
EPS=$(awk -F, 'NR>1 && $1>=550 {m+=$7; n++} END {e=m/n; if (e<0.03) e=0.03; printf "%.4f", e}' $A/t1s_s1b/log.csv)
echo "$(date +%T) S1b done; EPS=$EPS LR=1e-6" | tee $A/t1s_s1b/s2_params.txt
LR=1e-6 EPS=$EPS bash $TH/scripts/t1s_s2.sh
