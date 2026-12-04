#!/bin/bash
# AV: sample total RSS (MB) of all av_* python processes every 60 s; stop when none is left for 30 min.
idle=0
while true; do
  s=$(ps -eo rss,args | awk '/scripts\/av_/ && !/awk/ && !/rss_monitor/ {t+=$1} END {print int(t/1024)}')
  echo "$(date +%FT%T) $s" >> rss.log
  if [ "$s" -eq 0 ]; then idle=$((idle+1)); else idle=0; fi
  [ $idle -ge 30 ] && break
  sleep 60
done
