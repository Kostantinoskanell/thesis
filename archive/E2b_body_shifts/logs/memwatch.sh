#!/bin/bash
# logs RSS of the E2b run's process group every 60 s; kills ONLY that group if available RAM < 6 GB
PG=$1; LOG=/home/ricky-stanicky/Bobot_Kanellos/thesis/archive/E2b_body_shifts/logs/mem.log
while kill -0 -- -$PG 2>/dev/null; do
  AV=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  RSS=$(ps -eo pgid=,rss= | awk -v p=$PG '$1==p{s+=$2} END{print int(s/1024)}')
  echo "$(date +%H:%M:%S) avail_MB=$AV e2b_rss_MB=$RSS" >> $LOG
  if [ "$AV" -lt 6144 ]; then echo "$(date +%H:%M:%S) LOW MEMORY -> killing group $PG" >> $LOG; kill -- -$PG; fi
  sleep 60
done
echo "$(date +%H:%M:%S) run group $PG ended" >> $LOG
