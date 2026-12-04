#!/usr/bin/env bash
# P4: closed-loop check of the label source. Teacher-driven (beta 1) episodes under each evaluation
# shift (R4_CHOSEN severity, onset 3 s) and on training trap layouts; shift-aware vs nominal T1 MPC.
# Round ids 980-987 (env seeds 9,980,000+), written to data/p4/teacher_check/ (not training data).
set -u
cd "$(dirname "$0")/.."
. .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
O=data/p4/teacher_check; L=archive/P4_dr_ceiling/logs; mkdir -p $O $L
W=${W:-2}; N=${N:-20}
run() { rid=$1; mode=$2; tag=$3; shift 3
  [ -f $O/round${rid}_$tag.npz ] || "$@" python scripts/p4_collect.py --rid $rid --mode $mode --episodes $N --workers $W \
      --out $O/round${rid}_$tag.npz > $L/teacher_check_${tag}.log 2>&1
  echo "$tag: $(tail -1 $L/teacher_check_${tag}.log)"; }
run 980 fixed:steer_bias steer_aware env
run 980 fixed:steer_bias steer_nominal env P4_NOMINAL_TEACHER=1
run 981 fixed:cmd_latency latency_aware env
run 981 fixed:cmd_latency latency_nominal env P4_NOMINAL_TEACHER=1
run 982 fixed:lidar_yaw yaw_aware env
run 983 trap trap_aware env
