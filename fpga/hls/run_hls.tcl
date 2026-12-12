# Vitis HLS flow for the SNN v2 forward core (F1) and the forward core + plasticity engine (F2).
#
# Run from fpga/hls/ with the classic Tcl front-end shipped in Vitis 2026.1:
#   vitis-run --mode hls --tcl run_hls.tcl            (defaults below)
# Parameters come from environment variables so one script covers every target:
#   HLS_TOP    snn_core | snn_system                  (default snn_core)
#   HLS_PART   xc7z020clg400-1 (PYNQ-Z2, Zynq-7020)
#              xczu3eg-sbva484-1-i (Ultra96-V2, ZU3EG)
#              xck26-sfvc784-2LV-c (Kria KV260)          (default xc7z020clg400-1)
#   HLS_CLK_NS clock period in ns                     (default 10 = 100 MHz; use 5 for ZU3EG 200 MHz)
#   HLS_STEPS  comma list of csim,csynth,cosim,export (default csim,csynth)
#   HLS_TV     test-vector directory/directories, relative to fpga/hls (default tv / tv_f2/*)
#
# Test vectors are git-ignored (they contain trained weights); regenerate with
#   python scripts/f1_export_vectors.py   and   python scripts/f2_export_vectors.py
# Results land in fpga/hls/prj_<top>_<part>_<clk>/ (git-ignored); copy the reports you keep to the
# archive (archive/F3_hls_synthesis/).

proc envor {name def} { if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) } { return $def } }

set top   [envor HLS_TOP snn_core]
set part  [envor HLS_PART xc7z020clg400-1]
set clk   [envor HLS_CLK_NS 10]
set steps [split [envor HLS_STEPS csim,csynth] ","]
set here  [file normalize [file dirname [info script]]]

if {$top eq "snn_core"} {
    set srcs {snn_core.cpp}
    set tb   {tb_snn_core.cpp}
    set tv   [envor HLS_TV tv]
} elseif {$top eq "snn_system"} {
    # snn_system.cpp #includes snn_core.cpp (shared-BRAM model), so snn_core.cpp is not added again.
    set srcs {snn_system.cpp plast_engine.cpp}
    set tb   {tb_plast_engine.cpp}
    set tv   [envor HLS_TV [join [lsort [glob -nocomplain -directory $here -type d tv_f2/*]] " "]]
} else {
    error "unknown HLS_TOP $top"
}

set prj "prj_${top}_${part}_${clk}ns"
open_project -reset $prj
set_top $top
foreach f $srcs { add_files $here/$f -cflags "-std=c++14 -I$here -DSNN_USE_VITIS_HEADERS" }
foreach f $tb   { add_files -tb $here/$f -cflags "-std=c++14 -I$here -DSNN_USE_VITIS_HEADERS -Wno-unknown-pragmas" }
open_solution -reset sol -flow_target vivado
set_part $part
create_clock -period $clk -name default

set argv_tv [join [lmap d $tv { file normalize [file join $here $d] }] " "]
if {"csim"   in $steps} { csim_design -argv $argv_tv }
if {"csynth" in $steps} { csynth_design }
if {"cosim"  in $steps} { cosim_design -argv $argv_tv -rtl verilog -trace_level none }
if {"export" in $steps} { export_design -format ip_catalog -flow impl }
exit
