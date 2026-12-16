# I10: activity-annotated power on a routed checkpoint, reported in mW (3 decimals = uW resolution).
#   vivado -mode batch -source i10_power.tcl -tclargs <routed.dcp> <strip_path> <out_prefix> <name>@<saif> ...
# For every <name>@<saif> (not "=": cmd.exe splits batch arguments at "="): reset activity, read_saif, report_power -> <out_prefix>_<name>.rpt (+ _hier.rpt).
# Also <out_prefix>_vectorless.rpt (default activity, same units).
set dcp [lindex $argv 0]
set strip [lindex $argv 1]
set prefix [lindex $argv 2]
open_checkpoint $dcp
set_units -power mW
report_power -file ${prefix}_vectorless.rpt
foreach spec [lrange $argv 3 end] {
    lassign [split $spec "@"] name saif
    reset_switching_activity -all
    read_saif -strip_path $strip $saif
    report_power -file ${prefix}_${name}.rpt
    report_power -hierarchical_depth 3 -file ${prefix}_${name}_hier.rpt
}
puts "I10POWER DONE"
