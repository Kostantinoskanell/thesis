# I10 Vitis HLS flow (archive/I10_activity_power/PLAN.md). Run from the build directory (outside the repo):
#   vitis-run --mode hls --tcl <repo>/fpga/hls/i10/run_hls_i10.tcl
# Environment:
#   I10_TOP    sstar_core | dense_core
#   I10_MODE   0 (D1 CLK) | 1 (D2 EVT) | 2 (D2b CG)      (sstar_core only)
#   I10_PART   default xc7z020clg400-1;  I10_CLK_NS default 10
#   I10_STEPS  comma list of csim,csynth,cosim           (default csim,csynth)
#   I10_TV     vector directories (space separated)      (default C:/Users/hapos/i10_build/tv/<net>/csim + window)
#   I10_PRJ    project directory name
proc envor {name def} { if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) } { return $def } }
set here  [file normalize [file dirname [info script]]]
set top   [envor I10_TOP sstar_core]
set mode  [envor I10_MODE 0]
set part  [envor I10_PART xc7z020clg400-1]
set clk   [envor I10_CLK_NS 10]
set steps [split [envor I10_STEPS csim,csynth] ","]
if {$top eq "sstar_core"} {
    set src sstar_core.cpp; set net sstar; set defs "-DI10_MODE=$mode"
} else {
    set src dense_core.cpp; set net dense; set defs "-DI10_DENSE"
}
set tvd "C:/Users/hapos/i10_build/tv/$net"
set tv  [envor I10_TV "$tvd/csim $tvd/window"]
set prj [envor I10_PRJ "prj_${top}_m${mode}_${part}_${clk}ns"]
open_project -reset $prj
set_top $top
add_files $here/$src -cflags "-std=c++14 -I$here -I$here/.. -DSNN_USE_VITIS_HEADERS $defs"
add_files -tb $here/tb_i10.cpp -cflags "-std=c++14 -I$here -I$here/.. -DSNN_USE_VITIS_HEADERS -Wno-unknown-pragmas $defs"
open_solution -reset sol -flow_target vivado
set_part $part
create_clock -period $clk -name default
if {"csim"   in $steps} { csim_design -O -argv $tv }
if {"csynth" in $steps} { csynth_design }
if {"cosim"  in $steps} { cosim_design -argv $tv -rtl verilog -trace_level none }
exit
