#!/usr/bin/env bash
# M12p: every 60 s, log the summed RSS (MB) of all processes whose command line contains "m12f_" (+ children
# of the process pool, which inherit the command line), GPU memory, and system available memory.
out=${1:-archive/M12f_imitation_fidelity/logs/rss.log}
while true; do
  rss=$(ps -eo rss,args | awk '/m12f_/ && !/awk/ && !/rss_monitor/ {s+=$1} END {printf "%.0f", s/1024}')
  avail=$(free -m | awk '/Mem:/ {print $7}')
  gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  echo "$(date +%FT%T) m12f_rss_mb=$rss avail_mb=$avail gpu_mb_util=$gpu" >> "$out"
  sleep 60
done
