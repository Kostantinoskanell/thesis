#!/usr/bin/env bash
# P4: run all training chains (dr_distribution.md): 3 DR chains first, then the 12 ceiling chains,
# P parallel streams (default 3), each chain collecting with W=1 worker. A chain waits for its shared
# teacher round (data/p4/round{400,500,600,700,800}.npz). Resumable (chains skip finished steps).
set -u
cd "$(dirname "$0")/.."
L=archive/P4_dr_ceiling/logs
jobs="dr:0 dr:1 dr:2 steer_bias:0 steer_bias:1 steer_bias:2 cmd_latency:0 cmd_latency:1 cmd_latency:2 lidar_yaw:0 lidar_yaw:1 lidar_yaw:2 trap:0 trap:1 trap:2"
run_one() {
  k=${1%%:*}; s=${1##*:}
  case $k in dr) r=400;; steer_bias) r=500;; cmd_latency) r=600;; lidar_yaw) r=700;; trap) r=800;; esac
  while [ ! -f data/p4/round$r.npz ]; do sleep 30; done
  echo "$(date +%H:%M) start $k $s"
  W=1 bash scripts/p4_train_chain.sh $k $s > $L/chain_${k}_seed$s.log 2>&1 && echo "$(date +%H:%M) done $k $s" \
      || echo "$(date +%H:%M) FAILED $k $s (see $L/chain_${k}_seed$s.log)"
}
export -f run_one; export L
echo $jobs | tr ' ' '\n' | xargs -P ${P:-3} -I{} bash -c 'run_one {}'
echo "$(date +%H:%M) all chains finished"
