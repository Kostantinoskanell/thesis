#!/usr/bin/env bash
# L-A launcher (WSL2, isaac conda env): wsl_la.sh <script.py> [args...]
# Isaac scripts (la_collect.py, la_walktest.py) need the isaacsim libs on LD_LIBRARY_PATH;
# plain torch scripts (la_distill.py) run fine through it too. Log: $LA_LOG.
set -u
ISAAC_ENV=/home/hapos/miniconda3/envs/isaac
PYBIN="$ISAAC_ENV/bin/python"
ISAAC_PKG="$ISAAC_ENV/lib/python3.10/site-packages/isaacsim"
LAB=/home/hapos/IsaacLab
LOG="${LA_LOG:-/home/hapos/la/run.log}"
mkdir -p "$(dirname "$LOG")"
: > "$LOG"
LDADD=""
while IFS= read -r d; do LDADD="$LDADD$d:"; done < <(find "$ISAAC_PKG" -type d -name bin 2>/dev/null)
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LDADD}${LD_LIBRARY_PATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES
cd "$LAB"
SCRIPT="$1"; shift
"$PYBIN" "/mnt/c/Users/hapos/Desktop/thesis/scripts/$SCRIPT" "$@" >> "$LOG" 2>&1
echo "LA_EXIT=$?" >> "$LOG"
