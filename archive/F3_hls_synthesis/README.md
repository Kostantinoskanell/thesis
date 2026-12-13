# F3 — first Vitis HLS synthesis campaign: real synthesis numbers replace the F1/F2 hand estimates

**Date:** 2026-12-12/13 (Windows 11 PC, AMD Vitis HLS + Vivado **2026.1**, free licence: Vivado Basic
Tier + Vitis HLS; g++ C-sim in WSL2) · **Track:** F3 (Phase D / D2 of R1 §5; follows
[F1](../F1_fixed_point/README.md) and [F2](../F2_plasticity_engine/README.md)) · **Status:** three HLS tops
synthesised on three parts, timing closed in HLS on every top × part, C/RTL co-simulation bit-exact on
the subsets listed in §5, two Vivado place-and-route runs (§6). No board. Every number below is tool
output unless it is labelled *hand estimate* (F1/F2) or *estimate* (HLS / vectorless power).

## TL;DR

1. **What was synthesised.**
   * `snn_infer` (new, `fpga/hls/snn_infer.cpp`): the F1 forward core with only CMD_LOAD / CMD_STEP
     (+ ThreshAdapt flag) / CMD_TA_RESET. Inference and inference + ThreshAdapt.
   * `snn_system` (F2): `snn_infer` + `plast_engine` in one IP (ThreshAdapt + rank-1 e-prop with
     stochastic rounding, no shadow weights; D29).
   * `snn_core` (legacy F1, reference): forward core + in-core e-prop with int32 shadow + anchor weights.
   * Parts: `xc7z020clg400-1` @ 10 ns (PYNQ-Z2 / Zynq-7020), `xczu3eg-sbva484-1-i` @ 5 ns (Ultra96-V2),
     `xck26-sfvc784-2LV-c` @ 5 ns (Kria KV260).
2. **SNN v2 inference fits a Zynq-7020 with room to spare.** Vivado post-route (out of context):
   **95.5 BRAM36 (68 %), 60 DSP (27 %), 18.9k LUT (35 %), 16.3k FF (15 %), timing met at 100 MHz**
   (WNS +0.13 ns, routing-dominated path); HLS estimated 93 BRAM36 / 60 DSP / 36.4k LUT. Vectorless
   power estimate 0.21 W dynamic + 0.11 W static (PL only). It also fits the ZU3EG and the KV260 at
   200 MHz in HLS (KV260 with W1T in URAM: 29 BRAM36 + 8 URAM).
3. **The F2 system does not fit a Zynq-7020, and not a ZU3EG either** (HLS). After the F3 fixes it
   needs 139.5 BRAM36 (99.6 % of 140 — BRAM alone would just fit), **371 DSP (169 %)** and **118k LUT
   (222 %)**. ZU3EG: BRAM 64 %, DSP 103 %, LUT 167 %. Only the **KV260** comes close: 138.5 BRAM36
   (96 %; with W1T in URAM 74.5 BRAM36 + 8 URAM), 399 DSP (32 %), 112k LUT (96 %, HLS) — and
   **post-route on the KV260 it fits**: 72.8k LUT (62 %), 399 DSP, 76.5 BRAM36 + 8 URAM, but closes at
   **186 MHz instead of 200** (WNS −0.38 ns in the SR write-back multiplier). A learning decision
   (STEP + PE_LEARN) takes 183k cycles = 1.83 ms at 100 MHz (cosim), ≈ 1.0 ms at 186 MHz.
4. **Where the hand estimates were wrong.** BRAM was close for inference (93 vs 84 BRAM36, +11 %) and
   off for F2 (139.5 vs 117, +19 %) and the legacy core (254.5 vs 143, +78 %). **DSP and LUT were
   badly underestimated:** forward 60 vs 22 DSP (2.7×); F2 371 vs 126 DSP (2.9×); the 16-lane SR
   write-back alone is 196 DSP / 46.7k LUT vs the yosys hand number 32 DSP / 4.9k LUT (≈6–10×).
   The cause is the same everywhere: the HLS C++ still computes in `int64_t`/`int32_t`; the narrow
   `ap_int<N>` widths of the F1/F2 width tables (which the hand estimates assumed) were never applied.
   Latency was underestimated: a frozen STEP takes **17.3k cycles (median of 150 co-simulated frames)
   = 173 µs at 100 MHz** vs the 14.3k hand estimate (+21 %); a full learning decision (STEP + PE_LEARN,
   TA + e-prop) takes **≈ 183k cycles = 1.83 ms** vs 1.18 ms (+55 %, mostly a diagnostic checksum pass).
   Both are still ≤ 5 % of the 40 ms decision period (§5).
5. **Timing.** The first synthesis failed timing (slack −1.46 ns in `step`, −31.8 ns in the F2
   write-back). Bit-exact restructuring (§4) closed it on every top × part (HLS slack +0.01…+0.04 ns
   after the 27 % default clock uncertainty). All g++ C-sims, all Vitis C-sims and the co-simulations
   stay bit-exact.
6. **The ≈148 BRAM36 full-stack estimate** (`archive/LRTMA_locomotion`, nav ≈91 + loco ≈52 + adapters):
   its navigation part is now a measured 93 BRAM36 in HLS / 95.5 post-route (inference + TA, no
   ReS-RMA adapter), so the nav share was slightly low and the stack is ≥ ≈150–155 BRAM36: it does
   **not** fit a Zynq-7020 (140) on BRAM alone; it fits a ZU3EG, and a KV260 with W1T in URAM. See §7.

![utilisation per board](fig_utilisation.png)

## 1. Tops and flow

| top | sources | content | testbench / vectors |
|---|---|---|---|
| `snn_infer` (new) | `snn_infer.cpp` (#includes `snn_core.cpp`) | forward core: LOAD, STEP (flags bit 0 = ThreshAdapt), TA_RESET; same AXI4-Stream / AXI4-Lite interface as `snn_core` | `tb_snn_core.cpp -DTB_INFER`, `tv/` (net 0, int8, 709 frames, frozen + TA) |
| `snn_system` (F2) | `snn_system.cpp` (#includes `snn_infer.cpp`) + `plast_engine.cpp` | forward (TA off, `SNN_FWD_NO_TA`) + plasticity engine (PE_LOAD / PE_TA_RESET / PE_LEARN, TA + e-prop SR) on shared memories, one IP | `tb_plast_engine.cpp`, `tv_f2/cl` (1,861 closed-loop decisions) + `tv_f2/ol` (709 stress decisions), flags TA + e-prop |
| `snn_core` (legacy F1) | `snn_core.cpp` | forward + CMD_EP_LOAD / CMD_LEARN with int32 shadow + anchor copies | `tb_snn_core.cpp`, `tv/` (frozen, TA, e-prop) |

Flow: `fpga/hls/run_hls.tcl` (Vitis 2026.1 classic Tcl front-end, `vitis-run --mode hls --tcl`),
parameters by environment (`HLS_TOP`, `HLS_PART`, `HLS_CLK_NS`, `HLS_STEPS`, `HLS_TAG`, `HLS_DEFS`,
`HLS_TV`; testbench subset `TB_MAX_FRAMES`). Default clock uncertainty (27 % = 2.7 ns @ 10 ns,
1.35 ns @ 5 ns). Collection: `scripts/f3_hls_report.py` → `hls_results.csv`, `hls_modules.csv`,
`reports/`, `fig_utilisation.png`.

## 2. Results per top × part (Vitis HLS 2026.1 csynth, final sources)

BRAM36 = BRAM_18K / 2. "est. clock" is HLS's estimated clock period; slack = target − uncertainty − est.

| top | part @ clock | BRAM36 | URAM | DSP | LUT | FF | est. clock (Fmax est.) | HLS slack |
|---|---|---|---|---|---|---|---|---|
| **snn_infer** | 7020 @ 10 ns | **93 (66 %)** | – | **60 (27 %)** | **36,360 (68 %)** | 28,475 (27 %) | 7.261 ns (138 MHz) | +0.04 |
| snn_infer | ZU3EG @ 5 ns | 93 (43 %) | – | 60 (17 %) | 36,234 (51 %) | 26,103 (18 %) | 3.623 ns (276 MHz) | +0.03 |
| snn_infer | K26 @ 5 ns | 93 (65 %) | 0 | 80 (6 %) | 34,971 (30 %) | 20,346 (9 %) | 3.641 ns (275 MHz) | +0.01 |
| snn_infer, W1T in URAM | K26 @ 5 ns | 29 (20 %) | 8 (13 %) | 80 (6 %) | 34,754 (30 %) | 20,346 (9 %) | 3.641 ns | +0.01 |
| **snn_system** (F2) | 7020 @ 10 ns | **139.5 (99.6 %)** | – | **371 (169 %)** | **118,340 (222 %)** | 98,922 (93 %) | 7.261 ns | +0.04 |
| snn_system | ZU3EG @ 5 ns | 138.5 (64 %) | – | 371 (103 %) | 117,597 (167 %) | 89,312 (63 %) | 3.623 ns | +0.03 |
| snn_system | K26 @ 5 ns | 138.5 (96 %) | 0 | 399 (32 %) | 112,609 (96 %) | 73,968 (32 %) | 3.641 ns (275 MHz) | +0.01 |
| snn_system, W1T in URAM | K26 @ 5 ns | 74.5 (52 %) | 8 (13 %) | 399 (32 %) | 112,107 (96 %) | 73,986 (32 %) | 3.641 ns | +0.01 |
| snn_core (legacy, shadow) | 7020 @ 10 ns | 254.5 (182 %) | – | 137 (62 %) | 59,445 (112 %) | 49,335 (46 %) | 7.261 ns | +0.04 |
| snn_core | ZU3EG @ 5 ns | 226.5 (105 %) | – | 137 (38 %) | 59,250 (84 %) | 45,406 (32 %) | 3.623 ns | +0.03 |
| snn_core | K26 @ 5 ns | 226.5 (157 %) | 0 | 165 (13 %) | 57,133 (49 %) | 36,864 (16 %) | 3.641 ns | +0.01 |

Before the F3 changes (7020 @ 10 ns, same tops): `snn_core` as received 286.5 BRAM36 / 137 DSP /
60.9k LUT / slack −1.46 ns; `snn_infer` 125 BRAM36 / 60 DSP / 37.8k LUT / −1.46 ns; `snn_system`
206.5 BRAM36 / 515 DSP / 191.8k LUT / **−31.78 ns** (est. clock 39.1 ns). All in `hls_results.csv`
(tags `_base`, `_v2`, `_v3`, `_v4`; the final state is `_v2` for `snn_infer`, `_v4`/`_v4uram` for
`snn_system`, `_v3` for `snn_core`; the tags are the source revisions of §4).

### 2.1 Where the memory goes (7020, BRAM_18K)

| array | `snn_infer` | `snn_system` | hand estimate (BRAM36) | note |
|---|---|---|---|---|
| W1T int8 512×512, 16 banks × 16384×8 | 128 | 128 | 60 | 8 BRAM_18K per bank (2K×9 aspect) → 64 BRAM36 |
| W0 int8 512×105, 16 banks × 3584×8 | 32 | 32 | 14 | 2 BRAM_18K per bank |
| W0_anc (engine anchor), 16 banks | – | 32 | 14 | |
| W2T / W2_anc | 1 | 4 + 1 | 1 + 1 | W2T in 4 banks in the system (engine access pattern) |
| per-neuron int32 × 1024 (TH0, KA, DTH, M, A; TA: R, D, RSTAR, INV) | 18 | 21 (core + engine) | 2 + 2 + 5 | every array 32 bit wide, 2 BRAM_18K each; TH0 exists in both units |
| REC_V int64 [2][8][512] | – (dropped by HLS: write-only) | **32** | 8 | stored as int64 (C type); the estimate assumed int33 |
| e-prop traces L1, P, h, zbar, ebar (int64 × 512; q in LUTRAM) | – | 14 | 3 | |
| misc (hdr, I0, cnt, spk, sd_acc; engine: REC_Z1, psi LUT, VQ, S1M, K0M) | 7 | 15 | ~5 | |
| **total** | **186 = 93 BRAM36** | **279 = 139.5 BRAM36** | 84 / 117 | |

## 3. HLS vs hand estimate

| quantity | hand estimate (source) | HLS / cosim (this archive) | verdict |
|---|---|---|---|
| inference + TA, BRAM36 | 84 (F1 `memory_budget.md`, int8, A+B) | 93 (7020/ZU3EG/K26) | +11 %, close |
| frozen inference BRAM36 | 81 (F1) | (same core: 93; TA memories ≈4 BRAM36) | ≈ +10 % |
| forward core DSP | ≈22 (F2 `dsp_estimate.csv`: 16 MAC + 6) | 60 (7020/ZU3EG), 80 (K26) | **2.7–3.6×**: 16 MAC lanes are int8 × int32 → 2 DSP each (32), the int64 leak / adaptation / readout products take the rest |
| forward LUT / FF | not estimated | 36.4k / 28.5k (7020) | – |
| F2 system BRAM36 (SR) | 117 (F2 `resource_estimate.md`) | 139.5 (7020) | +19 % (REC_V int64, 32-bit per-neuron arrays, duplicated TA constants) |
| F2 system DSP | 126 | 371 (7020/ZU3EG), 399 (K26) | **2.9×** |
| F2 SR write-back, 16 lanes | 32 DSP / 4,912 LUT (yosys, narrow widths) | 196 DSP / 46,690 LUT | **6× DSP, 9.5× LUT** (int64 products post·pre and (a<<G − t)·ANC) |
| legacy core with shadow BRAM36 | 143 (F1, A+B+C, int8 + 16-guard-bit shadow) | 254.5 | +78 % (shadow and anchor are int32 in C, not int24 / int8) |
| forward latency / decision | 14.3k median, 17.1k max (F2 `cycle_budget.csv`) | **cosim: 17.26k median, 18.64k max (150 frames)** | +21 % (state init 1.0k + diagnostic checksums 1.0k + per-tick loop overheads) |
| ThreshAdapt update | 2.1k (in PE_LEARN) | +2.0k median on STEP (cosim, TA in the core) | matches |
| PE_LEARN TA + e-prop | 100.7k (16-lane backprop) | **cosim: 164.3k** (4 decisions, data-independent) | +63 %: W0 checksum at 1 synapse/cycle (53.8k) and an unpipelined spike-count pass (≈16k) |
| clock | 100 MHz (7020) / 200 MHz (ZU3EG/K26) assumed | HLS est. 138 / 276 MHz; post-route: `snn_infer` 7020 **101 MHz** (met), `snn_system` K26 **186 MHz** (200 missed by 0.38 ns) | 100 MHz held; 200 MHz for F2 needs a pipeline stage |

## 4. Source changes (all bit-exact; every change re-verified)

Verification after every change: g++ `make csim` (709 frames × frozen/TA/e-prop), `make csim_f2`
(1,861 + 709 decisions, 38 words each), `make csim_infer` (709 × frozen/TA) all PASS with 0
mismatching words; Vitis C-sim (clang-16) PASS for `snn_infer`, `snn_system` and `snn_core` on the
same vectors; C/RTL cosim §5. Numerics are unchanged: no type, width, rounding or saturation changed;
the only arithmetic reorderings are integer additions (associative modulo 2^64).

| file | change | why |
|---|---|---|
| `snn_infer.{h,cpp}` (new) | inference-only top; same interface pragmas; `SNN_W1T_URAM` option (W1T reshaped 16-wide into URAM); `SNN_FWD_NO_TA` option (STEP never adapts) | drop the dead legacy e-prop state (int32 W0_sh/W0_anc/W2_sh/W2_anc = 132 BRAM36, int64 REC_V); URAM variant for K26 |
| `snn_system.{h,cpp}` | forward unit = `snn_infer` (was `snn_core`), with `SNN_FWD_NO_TA`; top-level AXI pragmas; REC_X cyclic-16 partition | F2 = forward + engine without the legacy shadow path; the F2 protocol already ran the forward core with TA off, so the core's TA memories + datapath were dead weight |
| `snn_core.cpp` `step()` | (a) layer-0 MAC: 16 products summed per cycle into `part`, then `acc += part` (the loop-carried path is one add); (b) the `<< F0` / `<< F1` current shift applied inside `alif_tick` (`cur[j] << sh`) instead of separate in-place passes over I0 / I1; (c) readout-update and argmax loops (4 iterations) `PIPELINE off`; (d) I1 (16 × 32 × int64) in LUTRAM, its zeroing unrolled ×16; (e) `LOOP_TRIPCOUNT` on the spike loops (report only) | (a) −1.08 ns slack (64-bit accumulate + select + shift + store in one cycle); (b) removes a 64-bit barrel shift from the MAC path and 5 × 512 cycles per decision; (c) −1.46 ns: two `n_sat` saturation-counter increments per iteration formed a 1-cycle recurrence; −0.33 ns argmax chain; (d) I1 used 64 BRAM_18K for 32 Kbit; (e) latency reporting |
| `snn_core.cpp` `load()` (before F3, by the parent session) | per-neuron constants read with explicit loops instead of an array of pointers | Vitis rejects pointer-to-pointer (HLS 214-134); same stream order |
| `plast_engine.cpp` | (a) W1T·q backprop: per-cycle `part`, accumulators split into low/high 32-bit halves (`acc = (hi << 32) + lo`, exact mod 2^64); (b) `REC_Z1 << Fs` → `REC_Z1 ? 1 << Fs : 0` (hoisted); (c) W0 SR write-back with explicit lanes `u = i % 16` (ib multiple of 16) and a per-cycle change count; (d) readout SR write-back one synapse per cycle (lane `j % 16` unchanged, so every RNG draw is identical); (e) `q` in LUTRAM | (a) −1.08 ns (64-bit loop-carried add); (b) −0.37 ns (load + 64-bit shift); (c) **−31.8 ns**: the partial unroll made the 16 lane RNG / change-counter updates a serial chain (est. clock 39 ns); (d) −140 DSP for a 2,048-synapse pass (+1.9k cycles per LEARN, ~2 %); (e) −16 BRAM36 |
| `tb_snn_core.cpp`, `tb_plast_engine.cpp` | `-DTB_INFER` path (drives `snn_infer`, skips e-prop); `TB_MAX_FRAMES` env limit (prints the count) | snn_infer verification; co-simulation subsets |
| `Makefile` | `make csim_infer` | |
| `run_hls.tcl` | `snn_infer` top, `HLS_TAG`, `HLS_DEFS` | |

Not changed (would change numerics, left for F4): narrowing the C types to the F1/F2 width tables
(`ap_int<N>`; e.g. REC_V int64 → int33/int40, traces int64 → int32, per-neuron arrays to 17–24 bit,
SR-lane products to 32 × 24). This is the lever for DSP/LUT (§3, §8).

## 5. C/RTL co-simulation (Vivado xsim, Verilog, 7020 @ 10 ns)

All runs: Verilog RTL from the final sources, `cosim_design -rtl verilog -trace_level none`, the same
testbenches as C-sim (every output word compared with the golden-model expectation; the testbench
returns non-zero on any mismatch, and HLS checks the RTL against the C run). Latencies are the
per-transaction numbers of `sim/verilog/<top>.performance.result.transaction.xml`
(`reports/*_cosim_latency.txt`), one transaction per top-level call (command), in call order.

| top (part @ clock) | vectors co-simulated | transactions | result |
|---|---|---|---|
| `snn_infer` (7020 @ 10 ns) | `tv/`: **150 of 709 frames frozen + the same 150 frames with ThreshAdapt** (LOAD, TA_RESET, 150 STEP, TA_RESET, 150 STEP) | 303 | **Pass, 0 mismatching words** (31 words / frame) |
| `snn_infer` (7020 @ 10 ns), earlier smoke run | 30 + 30 frames | 63 | Pass |
| `snn_system` (7020 @ 10 ns) | `tv_f2/cl`: **first 4 of 1,861 closed-loop decisions**, flags TA + e-prop (LOAD, PE_LOAD, 4 × (STEP + PE_LEARN)) | 10 | **Pass, 0 mismatching words** (38 words / decision; no weight crossed an LSB in these 4 decisions) |
| `snn_system` (7020 @ 10 ns) | `tv_f2/ol` (open-loop stress, matched η): **first 3 of 709 decisions**, flags TA + e-prop | 8 | **Pass, 0 mismatching words**; the RTL changed **4,976 W0 and 13 W2 int8 weights** by SR write-back identically to the golden model (checksums, change counts and the XOR of the 16 lane RNGs all match) |

A full 709-frame `snn_infer` cosim was started and stopped after 246 of 1,421 transactions (≈45 min,
xsim ≈ 1.8k cycles/s with 4 parallel jobs); a 20-decision `snn_system` run was stopped after 3 of 84
transactions (the 120k-LUT RTL simulates at ≈ 16k cycles/min). Neither had reported a mismatch; they are
not counted above.

**Latency per decision (cycles at the core clock, measured in RTL):**

| command | n | min | median | mean | p95 | max | µs @ 100 MHz (median / max) | hand estimate |
|---|---|---|---|---|---|---|---|---|
| STEP frozen (`snn_infer`) | 150 | 16,226 | **17,261** | 17,317 | 18,336 | 18,636 | **173 / 186 µs** | 14.3k median, 17.1k max |
| STEP + ThreshAdapt (`snn_infer`) | 150 | 18,090 | **19,280** | 19,353 | 20,398 | 20,706 | **193 / 207 µs** | + 2.1k |
| STEP in the F2 system (TA in the engine) | 7 | 16,882 | 18,458 | – | – | 18,947 | 169–189 µs | 14.3k / 17.1k |
| PE_LEARN, TA + e-prop (`snn_system`) | 7 | 164,316 | 164,316 | 164,316 | – | 164,316 | **1,643 µs** (data-independent) | 100.7k (1.0 ms) |
| **decision = STEP + PE_LEARN** | 7 | 181,198 | – | – | – | 183,263 | **≈ 1.83 ms = 4.6 % of the 40 ms period** | 117.8k max (1.18 ms) |
| LOAD (weights + constants, once) | 1 | 322,113 | | | | | 3.2 ms | – |
| PE_LOAD (once) | 1 | 59,977 | | | | | 0.6 ms | – |

At 200 MHz (ZU3EG / K26, timing met in HLS) the same cycle counts give ≈ 87 µs per frozen STEP and
≈ 0.9 ms per learning decision (the 5 ns schedules differ by a few cycles per loop; not co-simulated).

Why the measured latencies exceed the hand estimates:
* **STEP (+21 % median):** state initialisation of M, A and the spike counters (1,027 cycles, one
  neuron per cycle), the diagnostic per-neuron checksums at the end (1,031 cycles), and per-tick loop
  entry/exit overheads; the event-driven layer-1 pass costs 32 cycles per layer-0 spike as estimated.
* **PE_LEARN (+63 %):** the diagnostic W0 weight checksum runs one synapse per cycle (53,768 cycles;
  the estimate assumed 16 lanes, 4.7k), and the spike-count pass over the recordings is not pipelined
  (its inner loop has the run-time trip count T: ≈ 16k cycles instead of 1k). Without the diagnostic
  checksums and with a pipelined count pass, PE_LEARN would be ≈ 95k cycles — the estimate's 96k.
  The W1T·q backprop is 5 × 16,414 cycles, as estimated (87k).

## 6. Vivado implementation (out-of-context place & route of the IP) and power estimate

`HLS_STEPS=csynth,export` = `export_design -format ip_catalog -flow impl`: Vivado 2026.1 synthesis and
place & route of the IP alone (out of context, `bd_0_wrapper`, one clock at the HLS target, no PS /
AXI interconnect / DMA). Reports: `reports/prj_snn_infer_xc7z020clg400-1_10ns_impl_*` and
`reports/prj_snn_system_xck26-sfvc784-2LV-c_5ns_v4uram_impl_*` (the latter ran outside `fpga/hls`, so
its implementation numbers are in this README and those reports, not in `hls_results.csv`).

**`snn_infer` on the Zynq-7020 @ 10 ns (final sources):**

| resource | HLS estimate | Vivado post-route | of a 7020 |
|---|---|---|---|
| LUT | 36,360 | **18,853** (17,516 logic + 1,232 distributed RAM + 105 SRL) | **35.4 %** |
| FF | 28,475 | **16,342** | 15.4 % |
| DSP48E1 | 60 | **60** | 27.3 % |
| BRAM | 93 BRAM36 (186 × 18K) | **95.5 BRAM36 tiles** (91 RAMB36 + 9 RAMB18) | **68.2 %** |
| slices | – | 6,006 | 45 % |
| timing @ 10 ns | est. 7.26 ns (+0.04 ns after uncertainty) | **met: WNS +0.132 ns** (9.868 ns achieved; post-synthesis 8.18 ns) | Fmax ≈ 101 MHz |

* HLS over-estimated LUT by 1.9× and FF by 1.7×; BRAM and DSP were exact (±3 %).
* The critical path is **routing-dominated** (9.22 ns data path, 73 % route): the spike-list RAM
  (`spk`) read drives the address of the 16 W1T banks (64 RAMB36 spread over the die) in the
  event-driven layer-1 loop. 100 MHz closes with 1.3 % margin; a register stage on the W1T address
  (or W1T in fewer, wider BRAMs) would be the first fix if a block design adds congestion.
* **Power (vectorless ESTIMATE, `report_power` on the routed design, default activity, confidence
  "Medium", 25 °C, no simulation activity file):** 0.320 W on-chip = **0.208 W dynamic** (clocks
  0.070, signals 0.069, logic 0.052, BRAM 0.010, DSP 0.007) + 0.111 W device static. Only the PL IP;
  the PS (≈1.5 W on a Zynq-7020 board) and board are not included. If the core were active for a
  whole STEP at this dynamic power, one frozen decision would cost ≈ 0.208 W × 173 µs ≈ **36 µJ**
  (upper bound: vectorless activity, no clock gating between decisions). This is not a measurement
  (H3a/H3b need the INA228 rig); a SAIF from cosim would refine it.

**`snn_system` (F2) on the KV260 @ 5 ns, W1T in URAM (`HLS_DEFS=-DSNN_W1T_URAM`):**

| resource | HLS estimate | Vivado post-synthesis | Vivado post-route | of a K26 |
|---|---|---|---|---|
| LUT | 112,107 (96 %) | **74,487** (69,133 logic + 5,354 memory) | **72,848** (68,987 logic + 3,861 memory) | **62.2 %** |
| FF | 73,986 | 36,653 | 38,861 | 16.6 % |
| DSP48E2 | 399 | 399 | 399 | 32 % |
| BRAM | 74.5 BRAM36 | 76.5 BRAM36 tiles (69 RAMB36 + 15 RAMB18) | 76.5 BRAM36 tiles | 53.1 % (+ 12.5 % URAM) |
| URAM | 8 | 8 | 8 | 12.5 % |
| timing @ 5 ns | est. 3.64 ns | post-synthesis 4.93 ns | **not met: WNS −0.383 ns** (5.383 ns achieved, 978 failing endpoints) → Fmax ≈ **186 MHz** | |

* HLS over-estimated LUT by 1.5× — post-route the F2 system **fits a KV260** with 38 % of the LUTs,
  68 % of the DSPs and 47 % of the BRAM tiles (+ 56 URAM) free.
* **Timing at 200 MHz is missed by 0.38 ns post-route** (HLS estimated 3.64 ns; HLS does not model
  routing). Critical path: `W0_anc` BRAM read → the 64 × 32-bit multiplier of the W0 SR write-back
  (`(a << G − t) · ANC`, loop 188/192), 9 logic levels, 49 % logic / 51 % route. Either run the
  engine at ≈ 180 MHz (the cycle counts of §5 then give ≈ 1.0 ms per learning decision), or register
  the anchor read / give that multiplier one more pipeline stage (`BIND_OP … latency`), or narrow the
  product to the 32 × 24 bit of the F2 width table (F4). Not re-run here (one implementation = 70 min).
* Power (vectorless ESTIMATE, routed, default activity, confidence as reported): 2.29 W on-chip =
  **1.99 W dynamic** (signals 0.84, logic 0.65, DSP 0.26, clocks 0.16, BRAM 0.07, URAM 0.01) + 0.30 W
  static, PL only, at 200 MHz with the default 12.5 % toggle rate on every net — an upper bound
  for a design that idles > 95 % of each 40 ms period. On a Zynq-7020 the same ratio gives
  ≈ 78k LUT (147 % of 53.2k) and DSP is unchanged (371 = 169 %), so the "does not fit a 7020" verdict
  stands without type narrowing.
* This run was made from `C:\Users\hapos\f3` (outside the repo): the first attempt inside
  `fpga/hls` failed because Vivado's generated file names (`snn_system_p_anonymous_namespace_learn_…`)
  exceeded the 260-byte Windows path limit (`ERROR: [Common 17-680]`). Use a short working directory
  (or enable long paths) for `export -flow impl` of `snn_system` on Windows.

## 7. What fits where

| board (part, clock) | `snn_infer` (inference + TA) | `snn_system` (F2: + TA/e-prop engine, SR) | `snn_core` (legacy, shadow) |
|---|---|---|---|
| **PYNQ-Z2 / Arty Z7-20** (xc7z020, 100 MHz) | **fits** — HLS 66 % BRAM / 27 % DSP / 68 % LUT; **post-route 68 % BRAM / 27 % DSP / 35 % LUT, timing met** | **does not fit**: BRAM 99.6 % (would just fit), DSP 169 %, LUT 222 % | no (BRAM 182 %, LUT 112 %) |
| **Ultra96-V2** (xczu3eg, 200 MHz) | fits (43 % / 17 % / 51 %) | **does not fit**: BRAM 64 %, DSP 103 %, LUT 167 % | no (BRAM 105 %) |
| **Kria KV260** (xck26, 200 MHz) | fits (65 % / 6 % / 30 %); with W1T in URAM 20 % BRAM + 8 of 64 URAM | **fits (post-route, W1T in URAM)**: 72.8k LUT (62 %), 399 DSP (32 %), 76.5 BRAM36 (53 %) + 8 URAM; HLS had said LUT 96 %. **Timing: 186 MHz, not 200** (WNS −0.38 ns, SR multiplier path) | no on BRAM (157 %) unless the shadow arrays move to URAM |

**Answers to the F3 questions.**
* *Does SNN v2 inference fit a Zynq-7020?* **Yes**, comfortably and at 100 MHz: 95.5 of 140 BRAM36,
  60 of 220 DSP, 18.9k of 53.2k LUT post-route. About 45 BRAM36, 160 DSP and 34k LUT remain for the PS
  interface (AXI-DMA etc.) and an adapter (ReS-RMA) — enough for small adapters, not for a second
  network of the same size.
* *Does F2 fit a Zynq-7020?* **No, as written.** BRAM is no longer the problem (139.5 BRAM36 after the
  F3 storage fixes, at the 140 limit), but the engine's int64 datapath costs 371 DSP and 118k LUT
  (HLS; post-route LUT would be lower — HLS over-estimated `snn_infer` LUT 1.9× — but even 118k/1.9 =
  62k > 53.2k, and DSP is not over-estimated). The F2 hand estimate (117 BRAM36 / 126 DSP, "fits a
  7020") assumed narrow `ap_int` widths that the C++ never used. Making F2 fit a 7020 needs (i) the
  width tables applied to the C types (F4; changes numerics only where values would overflow the
  documented widths, which the golden-model peak check says never happens), (ii) fewer SR lanes
  (4 lanes ≈ ¼ of the 196 DSP / 47k LUT write-back for +10k cycles per LEARN), and (iii) dropping the
  diagnostic checksums.
* *Where does the ≈148 BRAM36 full-stack estimate stand?* (`archive/LRTMA_locomotion/README.md`:
  nav ≈91 incl. ReS-RMA adapter + loco base ≈52 + adapters ≈5.) The navigation core alone measures
  **93 BRAM36 in HLS and 95.5 post-route** without any adapter, so the nav share is ≥ 95.5 and the
  stack is ≥ ≈150–155 BRAM36: it does **not** fit a Zynq-7020 (140) or a KV260 without URAM (144);
  it fits a ZU3EG (216) on BRAM, and a KV260 with W1T in URAM (the nav core drops to 29 BRAM36 + 8
  URAM, leaving 115 BRAM36 + 56 URAM for the rest). LUT/DSP were never part of that estimate: the
  nav core already uses 35 % LUT / 27 % DSP of a 7020 post-route.

## 8. Caveats

* HLS utilisation and timing are **estimates** of the HLS scheduler (LUT/FF typically shrink in
  Vivado synthesis; routing delay is not modelled — hence the 27 % default uncertainty). Only §6 is
  post-route (two top × part runs). HLS LUT was 1.9× (`snn_infer`) and 1.5× (`snn_system`) too high;
  HLS timing was optimistic by 0.4–1.7 ns (the K26 F2 run misses 200 MHz post-route).
* The IP is implemented out of context: no Zynq PS, AXI interconnect, DMA, or board I/O. A block
  design adds roughly 2–6k LUT and a few BRAM (AXI-DMA, SmartConnect).
* `snn_system` is one IP with internal shared memories (the C-sim model of F2). The planned
  two-IP block design (core + engine on true-dual-port BRAM ports) has the same memories; port
  wiring may add a little logic.
* Co-simulation covers subsets (§5), not the full vector sets; the full sets pass in C-sim.
* Vector sets present on this PC: `tv/` (net 0, int8, 709 frames) and `tv_f2/{cl,ol}` (2,570
  decisions); F2's other 7 sets (nets 1/2, int6/int4) were not regenerated here.

## 9. Reproduce

```
cd fpga/hls
make csim && make csim_f2 && make csim_infer          # g++ (WSL), all PASS
# Vitis (Windows), one project per top x part; 4 jobs in parallel are fine on a 20-core PC
set HLS_TOP=snn_infer& set HLS_PART=xc7z020clg400-1& set HLS_CLK_NS=10& set HLS_STEPS=csim,csynth
C:\AMDDesignTools\2026.1\Vitis\bin\vitis-run.bat --mode hls --tcl run_hls.tcl
#   parts: xczu3eg-sbva484-1-i / xck26-sfvc784-2LV-c with HLS_CLK_NS=5; K26 URAM: HLS_DEFS=-DSNN_W1T_URAM
#   cosim subset: HLS_STEPS=csynth,cosim and TB_MAX_FRAMES=N (snn_system: HLS_TV=tv_f2/cl)
#   implementation: HLS_STEPS=csynth,export (snn_system: run from a short directory, Windows 260-byte path limit)
python scripts/f3_hls_report.py && python scripts/f3_hls_report.py --figure
```

## 10. Files

| file | content |
|---|---|
| `hls_results.csv` | one row per HLS project (resources, availability, est. clock, slack, cosim, impl) |
| `hls_modules.csv` | every module / loop row of every csynth report (latency, II, slack, resources) |
| `reports/<project>_csynth.rpt` | copied csynth reports (text) |
| `reports/<project>_cosim.rpt`, `_cosim_latency.txt` | cosim reports and per-transaction latencies |
| `reports/*impl*`, `*power*` | Vivado post-route utilisation / timing / vectorless power (§6) |
| `fig_utilisation.png` | utilisation per board, HLS csynth, with the hand estimates |
| `cosim_*.log`, `csim_*.log` | test-bench outputs of the runs quoted here |

Cross-references (not edited): F1 `archive/F1_fixed_point/README.md` + `memory_budget.md` (BRAM model),
F2 `archive/F2_plasticity_engine/README.md`, `resource_estimate.md`, `cycle_budget.csv`,
`dsp_estimate.csv` (hand estimates compared in §3), `archive/RTMA_v2_heavy/README.md` §4 (hard-coded
SNN v2 base 84 BRAM / 32 DSP and "91 BRAM36 / 38 DSP with ReS-RMA-v2": measured base without adapter
93 BRAM36 HLS / 95.5 post-route, 60 DSP — with that archive's hard-coded adapter increments (+7 BRAM,
+6 DSP) the ReS-RMA-v2 total is ≈ 100–103 BRAM36 / ≈ 66 DSP on a 7020, still fits; the "F2 e-prop reference 117 / 126" row is 139.5 / 371 in HLS),
`archive/LRTMA_locomotion/README.md` (≈148 BRAM36 full-stack estimate, §7).
