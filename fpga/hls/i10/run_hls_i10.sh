#!/bin/bash
# Git Bash launcher: ./run_hls_i10.sh <top> <mode> <steps> [part] [clk] [prj]  -> project + log in $I10_BUILD/hls
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
B=${I10_BUILD:-/c/Users/hapos/i10_build}
mkdir -p "$B/hls" "$B/logs"
export I10_TOP=$1 I10_MODE=$2 I10_STEPS=$3 I10_PART=${4:-xc7z020clg400-1} I10_CLK_NS=${5:-10}
export I10_PRJ=${6:-prj_${1}_m${2}}
log="$B/logs/hls_${I10_PRJ}_${3//,/-}.log"
echo "start $(date)" > "$log"
WD=$(cygpath -w "$B/hls"); TCL=$(cygpath -w "$HERE/run_hls_i10.tcl")
MSYS2_ARG_CONV_EXCL="*" cmd.exe /c "cd /d $WD && C:\\AMDDesignTools\\2026.1\\Vitis\\bin\\vitis-run.bat --mode hls --tcl $TCL" >> "$log" 2>&1
echo "exit $? $(date)" >> "$log"
