#!/bin/bash
# logs total RSS of the D-A2 eval process tree + system available memory every 120 s
while kill -0 $(cat run_eval2.pid) 2>/dev/null; do
  tot=0; for p in $(pgrep -f "out archive/DA2_accumulate_write/episodes_da2"); do r=$(ps -o rss= -p $p 2>/dev/null); tot=$((tot + ${r:-0})); done
  echo "$(date +%H:%M) rss_tree_MB=$((tot/1024)) avail_GB=$(free -g | awk 'NR==2{print $7}') done=$(cat run_eval.log run_eval2.log | grep -c '\[')"
  sleep 120
done
