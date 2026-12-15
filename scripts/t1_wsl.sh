#!/usr/bin/env bash
# T1 launcher (WSL2, isaac conda env): t1_wsl.sh <script.py> [args...]   log: $T1_LOG (appended)
# Same env plumbing as scripts/wsl_la.sh (debug-log 2026-07-21): isaacsim bin dirs + /usr/lib/wsl/lib
# on LD_LIBRARY_PATH, EULA env var, cwd = IsaacLab (train.py logs to ./logs/rsl_rl/...).
set -u
ISAAC_ENV=/home/hapos/miniconda3/envs/isaac
PYBIN="$ISAAC_ENV/bin/python"
ISAAC_PKG="$ISAAC_ENV/lib/python3.10/site-packages/isaacsim"
LAB=/home/hapos/IsaacLab
LOG="${T1_LOG:-/home/hapos/t1/run.log}"
mkdir -p "$(dirname "$LOG")"
LDADD=""
while IFS= read -r d; do LDADD="$LDADD$d:"; done < <(find "$ISAAC_PKG" -type d -name bin 2>/dev/null)
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LDADD}${LD_LIBRARY_PATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="/mnt/c/Users/hapos/Desktop/thesis/src:${PYTHONPATH:-}"
cd "$LAB"
SCRIPT="$1"; shift
echo "=== $(date '+%F %T') START $SCRIPT $*" >> "$LOG"
"$PYBIN" "/mnt/c/Users/hapos/Desktop/thesis/scripts/$SCRIPT" "$@" >> "$LOG" 2>&1
RC=$?
echo "=== $(date '+%F %T') EXIT=$RC $SCRIPT" >> "$LOG"
exit $RC
