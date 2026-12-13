#!/bin/bash
# F4 launcher (Git Bash on Windows): one Vitis HLS project per call, log in logs/run_<prj>_<steps>.log
#   ./run_f4.sh <top> <part> <clk_ns> <steps> [tag] [defs] [tv] [max_frames]
# e.g. ./run_f4.sh snn_system xck26-sfvc784-2LV-c 5 csim,csynth _f4uram -DSNN_W1T_URAM
# F4_WORKDIR=C:\f4 puts the project there (short path: Vivado export -flow impl hits the Windows 260-byte limit,
# Common 17-680, inside the repo); sources and vectors are still read from this directory.
set -u
cd "$(dirname "$0")"
export HLS_TOP=$1 HLS_PART=$2 HLS_CLK_NS=$3 HLS_STEPS=$4 HLS_TAG=${5:-} HLS_DEFS=${6:-} HLS_TV=${7:-}
[ -n "${8:-}" ] && export TB_MAX_FRAMES=$8
mkdir -p logs
log="logs/run_${HLS_TOP}_${HLS_PART}_${HLS_CLK_NS}ns${HLS_TAG}_${HLS_STEPS//,/-}.log"
echo "start $(date)" > "$log"
WD=${F4_WORKDIR:-$(cygpath -w "$PWD")}
TCL=$(cygpath -w "$PWD/run_hls.tcl")
MSYS2_ARG_CONV_EXCL="*" cmd.exe /c "cd /d $WD && C:\\AMDDesignTools\\2026.1\\Vitis\\bin\\vitis-run.bat --mode hls --tcl $TCL" >> "$log" 2>&1
echo "exit $? $(date)" >> "$log"
