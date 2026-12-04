#!/usr/bin/env bash
# Execution-only scheduler (L-C4 RSS budget): runs the given lc3_run.py command, but keeps it stopped while an
# l9_distill.py job (4.1 GB) is running. Kills only the runner's own PIDs (parent + direct children), by exact PID.
# usage: gate_run.sh <logfile> <lc3_run.py args...>
cd "$(dirname "$0")/../../.."
LOG=$1; shift
P=""
while true; do
  distill=$(ps -u "$USER" -o cmd= | grep -c "^.venv/bin/python scripts/l9_distill.py")
  if [ -n "$P" ] && ! kill -0 "$P" 2>/dev/null; then
    wait "$P"; rc=$?
    echo "[$(date '+%F %T')] runner $P exited rc=$rc" >> "$LOG"
    [ $rc -eq 0 ] && break
    P=""
  fi
  if [ "$distill" -gt 0 ] && [ -n "$P" ]; then
    C=$(ps -o pid= --ppid "$P" | tr '\n' ' ')
    kill "$P"; sleep 1; kill $C 2>/dev/null
    echo "[$(date '+%F %T')] paused runner $P (children $C) during distillation" >> "$LOG"
    wait "$P" 2>/dev/null; P=""
  fi
  if [ "$distill" -eq 0 ] && [ -z "$P" ]; then
    OMP_NUM_THREADS=1 .venv/bin/python scripts/lc4_run.py "$@" >> "$LOG" 2>&1 &
    P=$!
    echo "[$(date '+%F %T')] started runner $P" >> "$LOG"
  fi
  sleep 3
done
