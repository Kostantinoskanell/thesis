# P5-FPGA-int4 Vitis HLS flow: csim (bit-exact) + csynth for 4-bit Prodromakis S_star
proc envor {name def} { if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) } { return $def } }
set here  [file normalize [file dirname [info script]]]
set part  [envor P5_PART xc7z020clg400-1]
set clk   [envor P5_CLK_NS 10]
set tv    [envor P5_TV "C:/Users/hapos/p5_int4_build/tv"]
set prj   [envor P5_PRJ "prj_p5_int4_${part}_${clk}ns"]
open_project -reset $prj
set_top sstar_int4_core
add_files $here/sstar_int4_core.cpp -cflags "-std=c++14 -I$here -I$here/.. -DSNN_USE_VITIS_HEADERS"
add_files -tb $here/tb_p5_int4.cpp -cflags "-std=c++14 -I$here -I$here/.. -DSNN_USE_VITIS_HEADERS -Wno-unknown-pragmas"
open_solution -reset sol -flow_target vivado
set_part $part
create_clock -period $clk -name default
csim_design -O -argv $tv
csynth_design
exit
