# F4 progress (resume notes)

Baseline: commit 0910bff (F3). Copy of the F3 sources (for diffing only): git show 0910bff:fpga/hls/<file>.

## Status: COMPLETE (2026-12-13). Results in README.md.

| step | status |
|---|---|
| narrow types (snn_types.h) + g++ bit-exact | done; final `csim_gpp.log` PASS, 0 mismatching words |
| range proof (`make range`) | done: 0 overflows; `range/*.txt`, `widths.csv` |
| WIDE / DIAG builds | PASS (`logs/csim_gpp_wide_diag.log`) |
| Vitis C-sim (clang, -O) | snn_infer, snn_core, snn_system PASS (`logs/csim_vitis_*`); snn_system re-run on final sources `_f4final` PASS |
| csynth 3 tops x 3 parts (+ URAM variants) | done (`_f4`, `_f4uram`) |
| impl snn_infer 7020 | met, WNS +0.109, 7,148 LUT / 25 DSP / 94 BRAM36 |
| impl snn_system 7020 | FITS, met, WNS +0.320, 25,466 LUT / 132 DSP / 129 BRAM36 |
| impl snn_system K26 URAM | first run WNS -0.633 (MAC path); with -DSNN_BRAM_OREG met, WNS +0.049 |
| cosim | snn_infer 150+150 frames; snn_system cl 4 + ol 3 (7020), ol 3 (K26 URAM+OREG): all PASS |
| archive | README, CSVs, reports/, logs/, fig_utilisation.png done |

## Open items for the user
* `C:\f4` (1.24 GiB, implementation scratch) still exists: the agent's deletion was refused by a tool safety check.
  Delete by hand: `rmdir /s /q C:\f4`. All reports used are already in `reports/`.
* Nothing committed (per instructions).

## Resume / reproduce commands
* WSL: `cd /mnt/c/Users/hapos/Desktop/thesis/fpga/hls && make -s clean && make -s csim && make -s csim_f2 && make -s csim_infer`
* range proof: `make -s range` (writes build/range/*.txt; copy to archive/F4_narrow_types/range/)
* Vitis (Git Bash, fpga/hls): `./run_f4.sh <top> <part> <clk_ns> <steps> [tag] [defs] [tv] [tb_max_frames]`
  (launch in the background; log in fpga/hls/logs/run_*.log; do NOT edit run_f4.sh while a run is active)
* implementation: `mkdir -p /c/f4 && F4_WORKDIR='C:\f4' ./run_f4.sh ... csynth,export <tag> [defs]`
* collect: `python scripts/f4_hls_report.py --extra C:/f4/prj_a C:/f4/prj_b ...` then `python scripts/f4_hls_report.py --figure`
  (without --extra the impl rows are dropped from hls_results.csv; the copied reports in reports/ stay)
* project dirs (git-ignored): `fpga/hls/prj_<top>_<part>_<clk>ns_f4*`
  (`_f4` csynth, `_f4uram`, `_f4cos150`, `_f4cos4`, `_f4cosol3`, `_f4uramoregcosol3`, `_f4final` = last Vitis csim of snn_system)

## Notes
* WIDE build: int64 everywhere (int32 storage overflowed products in an earlier attempt).
* run_hls.tcl uses `csim_design -O` (ap_int C-sim at -O0 is very slow; even at -O the clang snn_system C-sim takes ~28 min).
* At most 2 HLS/Vivado jobs at once (another agent runs MuJoCo).
* The cosim post-check does not execute the C model; `snn_system_diag_checksums()` returns false there and the TB
  skips only the two diagnostic words (the RTL is still checked to return 0 in them).
