#!/usr/bin/env bash
# total RSS (MB) of this track's python processes (lc3_* scripts, l9_distill) every 10 s, until PID $1 exits
while kill -0 "$1" 2>/dev/null; do
  t=$(ps -u "$USER" -o rss=,cmd= | grep -E "scripts/(lc3_|l9_distill)" | grep -v grep | awk '{s+=$1} END {print int(s/1024)}')
  echo "$(date '+%F %T') ${t:-0} MB $(free -m | awk '/Mem:/ {print "avail", $7}')"
  sleep 10
done
