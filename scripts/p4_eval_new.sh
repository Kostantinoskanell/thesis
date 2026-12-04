#!/usr/bin/env bash
# P4: evaluate the new arms on the identical phase-1 units (p3_runner p4_<exp> experiments).
#   stage dr    : Frozen SNNv2@DR on e1, steer_bias, cmd_latency, lidar_yaw, none;
#                 + ThreshAdapt SNNv2@DR (EXPLORATORY) on e1 and cmd_latency
#   stage ceil  : Frozen SNNv2@ceil on e1 (trap ceiling), steer_bias, cmd_latency, lidar_yaw
# Output: archive/P4_dr_ceiling/new/p4_<exp>/episodes_p4_<exp>.csv (one folder per experiment).
# Usage: W=2 bash scripts/p4_eval_new.sh dr|ceil   (resumable; waits for WAIT_FILE if set)
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
PY=$PWD/.venv/bin/python
[ -n "${WAIT_FILE:-}" ] && while [ ! -f "$WAIT_FILE" ]; do sleep 30; done
O="--out archive/P4_dr_ceiling/new --per-exp-dir --workers ${W:-2}"
if [ "$1" = dr ]; then
  $PY -u scripts/p3_runner.py --exp p4_e1,p4_cmd_latency --arms "Frozen SNNv2@DR,ThreshAdapt SNNv2@DR" $O
  $PY -u scripts/p3_runner.py --exp p4_steer_bias,p4_lidar_yaw,p4_none --arms "Frozen SNNv2@DR" $O
else
  for e in steer_bias cmd_latency lidar_yaw e1; do
    s=$e; [ $e = e1 ] && s=trap
    while [ ! -f assets/snn_v2_ceil/ceil_${s}_seed0.pt ] || [ ! -f assets/snn_v2_ceil/ceil_${s}_seed1.pt ] \
          || [ ! -f assets/snn_v2_ceil/ceil_${s}_seed2.pt ]; do sleep 30; done
    $PY -u scripts/p3_runner.py --exp p4_$e --arms "Frozen SNNv2@ceil" $O
  done
fi
echo "stage $1 done"
