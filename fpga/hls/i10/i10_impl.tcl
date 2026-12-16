# I10 Vivado 2026.1 out-of-context implementation of an HLS IP's Verilog (archive/I10_activity_power/PLAN.md).
#   vivado -mode batch -source i10_impl.tcl -tclargs <verilog_dir> <top> <part> <clk_ns> <out_dir>
# Writes <out_dir>/: routed.dcp, netlist_funcsim.v (post-route functional netlist for xsim), util.rpt,
# util_hier.rpt, timing.rpt, power_vectorless.rpt.
lassign $argv vdir top part clk out
file mkdir $out
set out [file normalize $out]
cd $vdir
read_verilog [glob -nocomplain *.v]
set xdc [file join $out clk.xdc]
set f [open $xdc w]
puts $f "create_clock -period $clk -name ap_clk \[get_ports ap_clk\]"
close $f
read_xdc -mode out_of_context $xdc
synth_design -top $top -part $part -mode out_of_context
opt_design
place_design
route_design
report_utilization -file $out/util.rpt
report_utilization -hierarchical -file $out/util_hier.rpt
report_timing_summary -max_paths 5 -file $out/timing.rpt
report_power -file $out/power_vectorless.rpt
write_checkpoint -force $out/routed.dcp
write_verilog -mode funcsim -force $out/netlist_funcsim.v
puts "I10IMPL DONE"
