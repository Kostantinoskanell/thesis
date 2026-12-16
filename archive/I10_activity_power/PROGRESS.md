# I10 progress and resume guide

Deadline: first activity-annotated (1) vs (3) numbers by Wed 16 Dec 16:00. Nothing committed.
Rules: no GPU; at most 3 concurrent Vivado/HLS jobs; builds in `C:\Users\hapos\i10_build` (scratch, outside the repo).
Python: `C:/Users/hapos/miniconda3/envs/nmc/python.exe`, `PYTHONPATH=src`, cwd = repo root.

## Resume commands
1. Vectors (CPU, seconds): `python scripts/i10_vectors.py collect --set test`; `... collect --set train`;
   `... sstar`; `... dense` -> `C:\Users\hapos\i10_build\tv\{sstar,dense}\{csim,window}`, data in `i10_build\data`.
2. g++ C-sim: `wsl.exe -e bash -c "cd /mnt/c/Users/hapos/Desktop/thesis/fpga/hls/i10 && make -s csim"`.
3. HLS (Git Bash): `fpga/hls/i10/run_hls_i10.sh <sstar_core|dense_core> <mode 0|1|2> csim,csynth` -> `i10_build\hls\prj_<top>_m<mode>`, log `i10_build\logs`.
4. Impl + SAIF + power: `bash scripts/i10_flow.sh <design>` (see that script; detached, logs in `i10_build\logs`).

## Log
| time (EET) | event |
|---|---|
| 12-15 19:38 | Read IDEA_BUCKET I1/I2/I10, leads L4 + FeNN-DMA note, F3/F4/F5 READMEs, T1C README (C4), dsnn_int.py, F5 walker HLS. |
| 19:40 | **PLAN.md locked**, sha256 4295dfc6...727b (`PLAN.sha256`); `.gitattributes` `-text`. (The PLAN text says "~20:00"; the actual lock time was 19:40.) |
| 19:45 | `src/nmc/fpga/i10_int.py` (packing, S_star reference with checksums, dense-twin int model), `scripts/i10_vectors.py`. |
| 19:50 | Test vectors: 8 closed-loop MuJoCo episodes of integer S_star (seeds 101000-101031), 0 falls; 2,400 frames; window 64 frames. ACT == DSNNInt.step_np on every frame. Window rates enc/h0/h1/h2 = 0.457 / 0.058 / 0.087 / 0.095 (T1: 0.453 / 0.054 / 0.084 / 0.095). Train data 36 episodes (seeds 102000-102083), 0 falls. |
| 19:52 | HLS sources `fpga/hls/i10/{i10_common.h, sstar_core.cpp, dense_core.cpp, tb_i10.cpp, tb_i10.sv, Makefile, run_hls_i10.tcl, run_hls_i10.sh, i10_impl.tcl, i10_power.tcl}`. g++ C-sim S_star D1/D2/D2b: **PASS, 0 mismatching words, 2,464 frames each.** |
| 19:53 | HLS csim+csynth launched for S_star m0/m1/m2 (3 jobs); dense twin training running (CPU). |
| 19:56-19:58 | Vitis C-sim PASS (2,464 frames, 0 mismatching words) for S_star m0 / m1 / m2. csynth 7020 @ 10 ns: every loop II = 1; m0 (D1) fixed latency 84,108 cycles, 132 BRAM18 / 20 DSP / 13.1k LUT (HLS est.); m1 (D2) 8,827-108,699 cycles; est. clock 7.1 ns. |
| 19:57-19:59 | Vivado impl launched for D2 (full flow: impl, netlist sim + SAIF, power), D2b (impl only), D1 (full flow). |
| 20:00 | Dense twin, first training: test MSE rose after ~2k iterations (overfit, 20k iterations) and the int conversion failed (bias / a_out x 2^S > 2^31). Fixed before any dense HLS / power run: 3,000 iterations + weight decay 1e-4, and the requantisation shift is now chosen so that every scaled bias < 2^30 (`i10_int.DenseInt.shift_for`). Recipe detail only; the PLAN's design D3 is unchanged. |
| 20:05 | Dense twin final: action MAE vs integer S_star 0.172 (float 0.172; int vs float 0.0096); ReLU nonzero fraction on the window 0.44 / 0.60 / 0.73 / 0.67 (h1..h4). g++ C-sim dense_core: PASS, 2,464 frames, 0 mismatching words. |
| 20:07 | Dense HLS csim+csynth launched; impl D1 / D2 / D2b done 20:10 (post-route 7020 @ 10 ns: timing met, WNS +1.06 / +1.02 / +0.89 ns; 4.6-4.7k LUT, 67-68.5 BRAM36 tiles, 20 DSP). |
| 20:13 | First netlist sim attempt: SAIF refused ("compiled without trace information"); flow killed by me, `-debug typical` added to xelab, the stage now fails loudly when a SAIF / bit-exact check is missing. Relaunched D1, D2 sims 20:14. |
| 20:17 | Dense twin Vitis C-sim PASS (2,464 frames) + csynth done. |
| 20:39 / 21:30 | Netlist sims D2 / D1 finished: **0 mismatching words over the 64 window frames (post-route netlist = Python model)**; D2 mean STEP 17,442.5 cycles (15,920-21,141); D1 84,048 (fixed). SAIF windows written. The flow marked them failed because the TB's `$display(cond ? "PASS" : "FAIL")` printed a number (string-ternary width issue); the real check (mismatching_words 0) passed. TB fixed (if/else), flow now checks the WINDOW line. Debug-log `2026-12-16_i10-xsim-saif.md`. |
| 12-16 00:00 | Resumed after an API pause (~2.5 h idle, nothing ran). Launched: power + parse for D1, D2; full flow for D3 (3 Vivado jobs). |
| 00:02-00:16 | Power stage fixes: report in mW (`set_units -power mW`, uW resolution instead of 1 mW); one Vivado session per design reads both SAIFs (`reset_switching_activity -all` between); argument separator `@` (cmd.exe splits batch arguments at `=`). **D1: P_dyn 61.9 mW (BRAM 35.8, clocks 16.7, signals 5.8, logic 3.1, DSP 0.4) x 84,048 cycles = 52.0 uJ/step. D2: 51.3 mW (BRAM 23.1, clocks 17.4, signals 5.7, logic 3.1, DSP 2.0) x 17,442.5 cycles = 8.94 uJ/step.** Idle (clock running): 16.5 / 16.7 mW. Vectorless: 148 / 173 mW. Nets matched 85 % / 84 %, confidence High. |
| 00:17 | D2b full flow launched (impl exists -> sim, power). D3 impl in route. |
| 00:20 | **PLAN amendment A1** (`PLAN_A1.md`, sha256 3dfa1905...03f8, `-text`; its header says "00:30", the actual lock time was ~00:20): optional navigator item not run (AXI-Lite IP + F1-format fault vectors, too costly now); replaced by a descriptive walker-fault run (D2 on ice / weakRL / flat-healthy traces); mW power units. Written after D1/D2 numbers, before D3 / D2b numbers and before any fault run. |
| 00:22 | Fault traces (`i10_vectors.py fault`, seeds 103000-103027): ice 2/8 falls, weakRL 0/8, flat 0/8. Window spike rates enc/h0/h1/h2: ice 0.461/0.049/0.078/0.089, weakRL 0.454/0.049/0.073/0.077, flat 0.459/0.045/0.072/0.075. Fault chain launched (`i10_build/run_faults.sh`: D2_flat, D2_ice, D2_weakRL, sequential). Running now: D2b sim, D3 sim, fault chain (3 jobs). |
| 00:26 | Regression (WSL g++): existing targets `make csim csim_f2 csim_infer csim_walker csim_adapter` all PASS, 0 mismatching words (F1 core 709 frames frozen/ta/eprop; F2 2 sets; snn_infer frozen/ta; walker 15,400; adapter 29,759). F3-F5 sources untouched. |
| 01:15 | D2_flat (D2 netlist on flat-healthy window): 0 mismatching words, mean latency 16,516.6 cycles, P_dyn 50.3 mW, E_step 8.31 uJ. D3 19/64 window frames, D2b 14/64 (xsim at ~250 cycles/s with other agents' CPU jobs running). |
| 02:54 | **D3 done** (power stage rerun: the D3 process had started with the pre-fix flow code). Netlist sim 0 mismatching words, 44,958 cycles/step; P_dyn 89.5 mW (BRAM 43.4, clocks 16.7, signals 12.3, DSP 9.8, logic 7.1); **E_step 40.22 uJ**. D2_ice 8.54 uJ, D2_weakRL 8.44 uJ (vs D2_flat 8.31). |
| 02:58 | **Primary result: R_gated = E(D3)/E(D2) = 40.22 / 8.94 = 4.50x -> SURVIVES (>= 2.0).** R_clk = E(D3)/E(D1) = 0.77x; E(D1)/E(D2) = 5.82x. Analytic (E1-v2, window rates) A = 1,015 / 334 = 3.04x; R_gated / A = 1.48 -> "agrees" by the [0.67, 1.5] rule, at the upper edge. 50 Hz period with the clock running between steps: 361 / 368 / 341 uJ (D3 / D1 / D2) -> ratio 1.06x; the saving needs the clock gated between steps. Figures made (`power_breakdown.png`, `energy_vs_analytic.png`, `activity_step.png/.gif`). Remaining: D2b sim (53/64 frames), reports copy, README, debug-log, IDEA_BUCKET. |
| 03:18 | **D2b done** (bit-exact, 0 mismatching words over 64 frames, 84,048 cycles, P_dyn 60.9 mW, E_step 51.20 uJ, E(D3)/E(D2b) = 0.79x, nets matched 85%, High confidence). Shows predicated gating without latency skip saves only 1.6% vs D1. |
| 03:23 | Final `i10_analyze.py` (all 4 designs + 3 fault traces), `i10_collect_reports.py` (82 text reports copied to `reports/`), figures visually verified, `README.md` written, `IDEA_BUCKET.md` updated. **I10 COMPLETE** (uncommitted per PLAN). |
| 05:10 | Resumed after API pause: verified all deliverables; added plain summary, OOC/net-match/dense-twin/activity-figure caveats, PLAN deviations and the scratch-dir-deletable note to README; I1/I2 notes in IDEA_BUCKET; debug-log items 5-6. PLAN.sha256 and PLAN_A1.sha256 verify OK. No jobs running. |
