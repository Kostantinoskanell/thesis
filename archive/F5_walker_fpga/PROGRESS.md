# F5 progress / resume notes

Python: `C:/Users/hapos/miniconda3/envs/nmc/python.exe`, env `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src`, cwd = repo root.

| time (EET) | milestone |
|---|---|
| 2026-12-13 19:53 | started; read F4/F3/L9/LRTMA READMEs. L9's own `data/l9_final/t2c_sp_s*.pt` are NOT on this PC; using `assets/lrtma/t2c_sp_s{0,1,2}.pt` (same L9 recipe: PopSAN T2 carry lambda 0.3). |
| 20:20 | `src/nmc/fpga/walker_int.py` (integer golden model) written; quick check: 0/10 falls on s0. |
| 20:25 | validation launched: `python scripts/f5_validate.py --workers 2` -> `results/validate_*.json`, log `logs/validate.log` |

## Resume commands
1. validation (re-run if `results/validate_*.json` are missing 12 files): `python scripts/f5_validate.py --workers 2`
| 20:27 | validation done (12 jobs): int 3/216 falls vs float 4/216, q8+s16 6/216; all paired diffs TOST-equivalent (`results/validation_table.md`, `scripts/f5_analysis.py`). |
| 20:30 | vectors exported (`python scripts/f5_export_vectors.py --stress` -> fpga/hls/tv_walker/{s0,s1,s2,stress}, 15,400 frames). Found + fixed: the float encoder IF state drifts without bound (ae = 1 > 0.99); V saturated at VENC_BITS = 20 (never reached in the 1000-step validation, max 344,220). |
| 20:35 | `make csim_walker` PASS 0 mismatching words; `make range_walker` 0 overflows; existing csim / csim_f2 / csim_infer PASS. HLS 7020 timing closed after restructuring (II = 1, 2 DSP, 31 BRAM36). |
| 20:40 | one-step teacher-forced agreement `scripts/f5_onestep.py` -> results/onestep_agreement.json |

## Resume commands (cont.)
2. vectors: `python scripts/f5_export_vectors.py --stress` (deterministic; regenerates identical files)
3. g++: `wsl.exe -e bash -c "cd /mnt/c/Users/hapos/Desktop/thesis/fpga/hls && make -s clean && make -s csim && make -s csim_f2 && make -s csim_infer && make -s csim_walker && make -s range_walker"`
4. Vitis (Git Bash, fpga/hls, at most 2 at once): `./run_f4.sh walker_infer xc7z020clg400-1 10 csim,csynth _f5`; `./run_f4.sh walker_infer xczu3eg-sbva484-1-i 5 csynth _f5`; `./run_f4.sh walker_infer xck26-sfvc784-2LV-c 5 csynth _f5`; `./run_f4.sh walker_infer xck26-sfvc784-2LV-c 5 csynth _f5uram -DWALKER_URAM`
5. impl: `mkdir -p /c/f5 && F4_WORKDIR='C:\f5' ./run_f4.sh walker_infer xc7z020clg400-1 10 csynth,export _f5impl`
6. cosim: `./run_f4.sh walker_infer xc7z020clg400-1 10 csynth,cosim _f5cos "" tv_walker/s0 60`
| 20:38-20:42 | walker csynth final (`_f5`): 7020 7.297 ns 31 BRAM36 / 2 DSP; ZU3EG 3.596 ns; K26 3.564 ns 30 BRAM36; K26 URAM (`_f5uram`, -DWALKER_URAM) 3 BRAM36 + 7 URAM. Vitis C-sim PASS 15,400 frames. |
| 20:48 | walker cosim (`_f5cos`, tv_walker/s0 first 60 frames): PASS; STEP 2,886-4,846 cycles (mean 4,211) |
| 20:47-20:58 | adapter: `src/nmc/fpga/loco_adapter_int.py`, `scripts/f5_adapter.py` validate (48 jobs, results/adapter_*.json, logs/adapter_validate.log); `fpga/hls/loco_adapter.{h,cpp}`, `tb_adapter.cpp`, make csim_adapter PASS 15,400 frames (tv_adapter/w*), range_adapter 0 overflows |
| 21:00 | running: walker 7020 impl (C:\f5), adapter csynth 7020, GIF render, adapter closed-loop vectors |

## Resume commands (adapter)
7. adapter validation: `python scripts/f5_adapter.py --mode validate --workers 2` (48 json in results/)
8. adapter vectors: `python scripts/f5_adapter.py --mode tv_walker` (tv_adapter/w*) and `--mode export --walkers 0,1,2 --steps 400` (tv_adapter/s*, MuJoCo, + results/adapter_agreement.json)
9. adapter g++: `make -s csim_adapter && make -s range_adapter`; Vitis: `./run_f4.sh loco_adapter <part> <clk> csim,csynth _f5` (3 parts), fabric variant `./run_f4.sh loco_adapter xc7z020clg400-1 10 csynth _f5fab -DLAD_FABRIC`
10. GIF: `python scripts/f5_render.py` and `--adapter`
| 21:04 | walker 7020 post-route (C:\f5\prj_walker_infer_..._f5impl): 4,965 LUT / 4,690 FF / 2 DSP / 34.5 BRAM36, WNS +1.552, 0.096 W dyn (vectorless); reports copied to reports/ |
| 21:10 | GIFs: f5_walk_fwd06_s0_seed95000.gif, f5_walk_switch_s0_seed95150.gif, f5_adapter_weakRL_fwd06_s0_seed95400.gif |
| 21:20 | adapter v2 (shared multiplier shmul): HLS 7020 3 DSP / 8 BRAM36 / 14.4k LUT; ZU3EG, K26 csynth; fabric (-DLAD_FABRIC) 0 DSP, 16.0k LUT, est 12.8 ns |
| 21:45 | adapter 7020 post-route v2: 6,173 LUT / 7,145 FF / 3 DSP / 10.5 BRAM36, WNS -0.617 (FAILS 10 ns; FSM->mux->DSP cascade); cosim PASS 40 frames, STEP 12,768-12,864 cycles. Reports kept as reports/v1_*. |
| 21:50 | fix: shmul BIND_OP dsp latency 4; full g++ chain PASS (csim_gpp.log); re-running adapter csim/csynth/impl/cosim (chain C) and ZU3EG/K26 csynth (chain D) |
| 22:20 | adapter final (latency-4 shared multiplier): Vitis C-sim PASS 29,759; HLS 7020 3 DSP / 8 BRAM36 / 14.4k LUT, ZU3EG, K26; post-route 7020 6,449 LUT / 6,633 FF / 3 DSP / 10.5 BRAM36, WNS +0.635, 0.071 W dyn; cosim PASS 40 frames, STEP 14,117-14,213 cycles. fabric (-DLAD_FABRIC) 0 DSP. f5_tables.py -> fullstack.*, fig_utilisation.png. README written. C:\f5 = 241 MB (left in place). |
| DONE | all tasks 1-6 complete; final g++ chain re-run after the last source edit -> csim_gpp.log |
