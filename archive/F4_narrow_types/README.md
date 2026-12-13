# F4: narrow `ap_int` datapath types. The F2 learning system now fits a Zynq-7020, bit-exact

**Date:** 2026-12-13 (Windows 11 PC, AMD Vitis HLS + Vivado **2026.1**, free licence; g++ C-sim in WSL2)
**Track:** F4 (follows [F3](../F3_hls_synthesis/README.md); baseline commit `0910bff`).
**Status:** narrow-type sources bit-exact (g++ + Vitis C-sim, all vectors; cosim on subsets). Three tops × three parts synthesised. Four Vivado post-route runs. **F2 fits a Zynq-7020 at 100 MHz and a KV260 at 200 MHz post-route.**

Every number below is tool output. Each is labelled **HLS** (csynth estimate), **post-route** (Vivado
out-of-context place & route), **cosim** (RTL simulation) or **vectorless power** (`report_power`
estimate, no activity file).

## TL;DR

1. **Narrow types, bit-exact.**
   * Every datapath signal of the forward core and the plasticity engine now has an `ap_int<W>` width
     (§2): forward MAC int20, ALIF membranes int32 (saturating), thresholds int25, ThreshAdapt
     uint20/int24/int21, REC_V int24 (saturating, exact for its consumers), traces int24–int32,
     backprop accumulator int42, post₀ int33 / post₂ int40, SR difference 26 bit × ANC 17 bit.
   * A range-checking build ran over all test vectors with **0 overflowing assignments**.
   * Every narrowed type has a structural bound or ≥ 3 bits of margin over its measured peak.
   * g++ C-sim (`csim`, `csim_f2`, `csim_infer`; 709 frames × 3 modes, 2,570 F2 decisions) and Vitis
     C-sim: **PASS, 0 mismatching words**.
   * The int64 build (`SNN_WIDE`) and the diagnostic build (`SNN_DIAG`) are still available and pass.
2. **Diagnostic passes removed from the IP.**
   * The PE_LEARN W0/W2 weight checksums now need `-DSNN_DIAG`. The default IP returns 0 in those two
     words; the testbench recomputes them from the memories and matches all 5,140.
   * The STEP state-init, checksum and `ta_apply` passes are fused.
   * The spike-count pass is pipelined.
   * Cosim (§5): **PE_LEARN 164,316 → 93,952 cycles (−43 %)**; STEP −2,152 cycles per frame (−12.5 %
     median, 17,261 → 15,109). A learning decision now takes **≈ 1.1 ms at 100 MHz**, down from 1.83 ms.
3. **HLS on 3 parts (§4):**
   * `snn_infer`: DSP 60 → 22, LUT 36.4k → 20.3k on the 7020.
   * `snn_system` (F2): DSP 371 → 142, LUT 118k → 61k, BRAM36 139.5 → 126 on the 7020.
   * `snn_system` on the ZU3EG fits in HLS: BRAM 58 %, DSP 35 %, LUT 86 %.
   * HLS timing is closed on every top × part.
4. **F2 fits a Zynq-7020 (post-route, §6.2).**
   * 25.5k LUT (48 %), 132 DSP (60 %), 129 BRAM36 (92 %), **timing met at 100 MHz** (WNS +0.320 ns).
   * Vectorless estimate: 0.70 W dynamic.
   * HLS alone said LUT 115 %. HLS over-estimates LUT ≈ 2.4× for this code.
   * BRAM is now the scarce resource on the 7020: 11 BRAM36 left.
5. **KV260 closes 200 MHz (post-route, §6.3).** With W1T in URAM and the new `SNN_BRAM_OREG` option:
   * **WNS +0.049 ns at 5 ns** (F3: −0.383 ns, 186 MHz);
   * 25.0k LUT (21 %), 138 DSP, 63 BRAM36 + 8 URAM;
   * 0.67 W dynamic (vectorless; F3: 1.99 W).

   The F3 failing path (W0_anc → 64 × 32 SR multiplier) is gone. The first F4 run then failed at −0.633 ns
   on a newly exposed BRAM → DSP path in the forward MAC. `SNN_BRAM_OREG` (W0 read through the BRAM
   output register, scheduling only) fixed it, and its cosim is bit-exact.
6. **`snn_infer` on the 7020 (post-route, §6.1):** 7.1k LUT (F3: 18.9k), 25 DSP (F3: 60), 94 BRAM36,
   timing met (WNS +0.109 ns). The narrowing did not hurt timing.
7. **Remaining blockers / caveats (§8):**
   * The 7020 BRAM margin is thin (92 %) for a block design with AXI-DMA.
   * The KV260 200 MHz margin is +0.049 ns.
   * The ZU3EG is not implemented.
   * The empirical widths (E) rest on the net 0 int8 vector families only.
   * The scratch directory `C:\f4` (1.24 GiB) could not be deleted by the agent; see §9.

![utilisation F3 vs F4 per board](fig_utilisation.png)

## 1. What changed (sources in `fpga/hls/`)

**One rule throughout: no output word changes.** Every change below was re-verified with the full g++
check before it was kept:

* `make csim`: 709 frames × frozen / TA / legacy e-prop;
* `make csim_f2`: 1,861 closed-loop + 709 open-loop decisions × 38 words;
* `make csim_infer`: 709 × frozen / TA.

All three PASS with 0 mismatching words (§3).

| file | change |
|---|---|
| `snn_types.h` (new) | One source, three builds. **Default:** narrow `ap_int<W>` widths (§2). **`-DSNN_WIDE`:** every signal `int64_t`, i.e. the F3 arithmetic, kept for comparison. **`-DSNN_RANGE`:** a range-checking integer class `snnt::rint<W,S,Tag>` that records min/max/overflows per named signal (and per width for anonymous intermediates `sw<W>`/`uw<W>`); `range_report()` returns non-zero on any overflow. Also: helpers `rsr<WO>` (round-shift-right, overflow-free form `((x >> (k−1)) + 1) >> 1`, an exact identity of `floor((x + 2^(k−1)) / 2^k)`), `rsr_s` (signed shift), `shl<W>` (widen first, then shift: `ap_int<W> << k` keeps W bits), `clip<W>`, and `SNN_DOMAIN()`. `SNN_DOMAIN()` is a C-sim-only check that aborts if a header field or loaded constant is outside the domain the widths were derived for (e.g. T ≤ 8, FS 12..16, VQ ≥ 2047, every constant < 2^17/2^18/2^20). |
| `snn_core.cpp` / `.h` | Forward datapath (MAC, ALIF update, readout, ThreshAdapt) in the narrow types. The per-neuron arrays shrink: TH0/KA uint20, R/RSTAR uint20, D int24, DTH int21, INV uint17. **REC_V int64 → saturated int24** (§2.2). Bit-exact restructurings: (a) the per-STEP state-initialisation pass (M, A, spike counters, 1,027 cycles) is folded into tick 0 of `alif_tick`; (b) the output checksums are accumulated where the values are produced. That means the spike total, Σ(j+1)·cnt_j as Σ over spikes of (j+1) (exact mod 2^32), and Σ(j+1)·D_j inside `ta_update`; the 1,031-cycle checksum pass is removed. (c) `ta_apply` (DTH = rsr(D·TH0, FD)) is fused into `ta_update`, and `ta_reset` writes DTH = 0 directly. The legacy in-core e-prop of the `snn_core` top (CMD_EP_LOAD / CMD_LEARN) keeps the F3 int64 code (reference only). |
| `plast_engine.cpp` / `.h` | Engine datapath in the narrow types (L1, q, backprop, L0, e/h/P, z̄/ē, post₀/post₂, ΔW, SR). **Diagnostic W0/W2 weight checksums (PE_LEARN words chk_W0 / chk_W2) are compiled only with `-DSNN_DIAG`**; the synthesised IP returns 0 in those two words. The spike-count pass is pipelined: the tick loop is unrolled over T_MAX with a `t < T` mask, II = 1 over 1,024 neurons; it was a run-time-T inner loop of about 16k cycles. The ThreshAdapt offset checksums are fused into `ta_update`. The backprop accumulator is a single int42 instead of F3's lo/hi int32 split (bound 2^40, §2). **SR write-back:** d = t′ − (w≪G) is computed directly as `dW + rsr((((anc − w)≪G) − dW)·ANC, ANCF)`. It is the same integer without the two `(·)≪G` terms, so the multiplier is 26 × 17 bit instead of 64 × 32. **`W0_anc` is read through the BRAM output register:** `BIND_STORAGE … impl=bram latency=2`, the F3 KV260 critical path. |
| `snn_system.cpp` / `.h` | `REC_V` partitioned completely over layer and tick (16 × 512 × int24, one BRAM18 each) so that the unrolled count pass reads all ticks per cycle. Adds a C-sim-only accessor `snn_system_diag_checksums()`, which recomputes chk_W0 / chk_W2 from the DUT memories for the testbench. It returns `false` when the C model has not run, which is the case in the co-simulation post-check (a C-sim-only call counter). |
| `snn_infer.cpp` | New per-target option **`-DSNN_BRAM_OREG`**: W0 is bound with `latency = 2`, i.e. read through the BRAM output register. This is for the 200 MHz parts (§6.3); it is scheduling only. |
| `tb_plast_engine.cpp` | Without `SNN_DIAG`: checks that the IP returns 0 in the two diagnostic words. In C-sim it compares the testbench recomputation against the golden words (3,722 cl + 1,418 ol words compared, all equal). In the co-simulation post-check (C model not executed, accessor returns `false`) they are skipped and counted; all other 36 words are compared. `SNN_RANGE` → range report. |
| `tb_snn_core.cpp` | `SNN_RANGE` range report. |
| `Makefile` | Uses the Vitis header-only `ap_int.h` (`VITIS_INC`, no install). `WIDE=1` / `DIAG=1` variants. `make range` builds the `SNN_RANGE` testbenches in `build/range/`. |
| `run_hls.tcl` | `csim_design -O` (the ap_int C-sim at -O0 is about 20× slower); comments. |
| `run_f4.sh` (new) | Git-Bash launcher, one Vitis run per call (`top part clk steps [tag] [defs] [tv] [tb_max_frames]`), log in `logs/`. `F4_WORKDIR=C:\f4` puts the project in a short directory for `export -flow impl` (Windows 260-byte path limit). |

Not changed: `snn_infer.h`, `hls_shim.h`, the interface pragmas, the AXI protocol and the golden model.

## 2. Width table and range evidence

Classes of evidence:

* **S** (structural): the bound follows from the documented formats, the clipping/saturation in the
  code, and the header domain.
* **S/dom**: as S, but the bound is a loaded constant or header field. `load()` checks it in C-sim
  (`SNN_DOMAIN`); the width is the documented F1/F2 width.
* **E** (empirical): the bound is the measured peak plus a margin.

The `SNN_RANGE` build ran over **all** vectors (`tv/` frozen + TA + e-prop, 709 frames each; `tv_f2/cl`
1,861 and `tv_f2/ol` 709 decisions). It records every assignment to every narrowed signal: **0
overflowing assignments** across 40 (core, infer) and 81 (F2) signal/width classes (`range/*.txt`,
merged in `widths.csv`). Margins below are against the F4 measured peaks. The F2 column gives the
width F2's `plast_engine.h` assumed and the bits F2 measured on 400 + 400 decisions
(`archive/F2_plasticity_engine/widths.csv`).

| type | width | kind | bound / derivation | F1 / F2 width table (F2: assumed (measured)) | measured min … max, F4 (all vectors) | bits needed | margin (bits) |
|---|---|---|---|---|---|---|---|
| `xq_t` | uint8 | S | direct input uint8; events n·EV_UNIT ≤ NMAX·EV_UNIT ≤ 255 (LOAD-checked) | F1 uint8 | 0 … 255 | 8 | 0 |
| `near_t` | uint16 | S | nearness word (16-bit input) | F1 uint16 | 0 … 24,985 | 15 | 1 |
| `sdacc_t` | int18 | S | \|sd_acc\| < 2^SD_K ≤ 2^16 | F1 int18 | -255 … 255 | 9 | 9 |
| `mac_t` | int20 | S | 16 products int8 × uint8 per cycle: 16·128·255 < 2^19 | – | -37,605 … 55,885 | 17 | 3 |
| `i0_t` | int23 | S | 105 inputs: 105·128·255 < 2^22 | F1 int24 | -78,406 … 110,596 | 18 | 5 |
| `i1_t` | int18 | S | ≤ 512 spikes × 128 | – | -1,811 … 1,386 | 12 | 6 |
| `mem_t` | int32 | S | membranes M / readout O saturated to MEM_BITS ≤ 32 | F1 int32 | -1,010,688 … 482,574 | 21 | 11 |
| `vpre_t` | int33 | S | M − THR, int32 − int25 | F2 33 (22 needed) | -1,132,017 … 238,277 | 22 | 11 |
| `recv_t` | int24, saturating | S* | REC_V saturated to ±(2^23−1); exact, see §2.2 | F2 33 (22 needed) | -1,132,017 … 238,277 | 22 | 2 |
| `thr_t` | int25 | S | TH0 (< 2^20) + DTH (\|·\| ≤ 2^19) + rsr(KA·A, FA) (< 2^20 · T = 2^23) < 2^24 | F1 int32 | 29,195 … 498,820 | 20 | 5 |
| `adapt_t` | uint16 | S | A grows by ≤ 2^FA per tick and decays (RQ < 2^LB): A ≤ T·2^FA ≤ 8·2^12 = 2^15 | F1 uint15 | 0 … 15,663 | 14 | 2 |
| `cnt_t` | uint4 | S | spike count ≤ T ≤ 8 | – | 0 … 4 | 3 | 1 |
| `co_t` | int18 | S | readout current ≤ 512·128 | – | -812 … 1,030 | 12 | 6 |
| `sum_t` | int40 | S | readout sum saturated to OUT_BITS ≤ 40 | F1 int40 | -1,026,628 … 1,298,059 | 22 | 18 |
| `th_t` | uint20 | S/dom | TH0, KA: LOAD rejects ≥ 2^20 (measured 17 / 18 b) | F2 32 (17 / 18 needed) | 38,926 … 181,994 | 18 | 2 |
| `rate_t` | uint20 | S | rbar, r* ≤ T·2^FR ≤ 2^19 | F1 uint20 | 0 … 196,221 | 18 | 2 |
| `inv_t` | uint17 | S/dom | 1/(Tσ*) < 2^17 (LOAD-checked) | F1 uint17 | 65,536 … 65,536 | 17 | 0 |
| `dstate_t` | int24 | S | D clipped to ±DMAX ≤ 2^23 | F1 int24 | -4,194,304 … 4,194,304 | 24 | 0 |
| `zq_t` | int16 | S | clipped to ±ZMAX < 2^15 | – | -6,985 … 12,288 | 15 | 1 |
| `dth_t` | int21 | S | \|DTH\| = \|D·TH0\|/2^FD ≤ 2^(FD−1)·2^20/2^FD = 2^19 (\|D\| ≤ DMAX ≤ 2^(FD−1), domain) | F1 int24, F2 32 (16 needed) | -30,332 … 30,332 | 16 | 5 |
| `lout_t` | int32 | S | ARM input word (int32) | F2 32 (17 needed) | -58,818 … 21,082 | 17 | 15 |
| `l1_t` | int24 | E | rsr(W2·Lout·S2M, S2SH); measured 16 b | F2 32 (15 needed) | -15,953 … 19,451 | 16 | 8 |
| `q_t` | int25 | E | rsr(psi·L1·S1M, ·); measured 20 b | F2 32 (20 needed) | -436,821 … 363,119 | 20 | 5 |
| `bacc_t` | int42 | S | \|Σ W1T·q\| ≤ 512·128·2^24 = 2^40 | F2 48 (28 needed) | -92,240,355 … 76,387,174 | 28 | 14 |
| `l0_t` | int26 | S | rsr(bacc, 16) | F2 32 (12 needed) | -1,407 … 1,161 | 12 | 14 |
| `l0c_t` | int24 | E | rsr(L0·CQ, FS); measured 11 b | – | -904 … 797 | 11 | 13 |
| `psi_t` | uint17 | S/dom | LUT entry < 2^17 (LOAD-checked) | F2 17 (16 needed) | 6 … 59,576 | 16 | 1 |
| `lidx_t` | uint10 | S | LUT index ≤ LUTN − 1 ≤ 1023 | – | 0 … 1,023 | 10 | 0 |
| `trace_t` | int32 | E | e, h; measured 20 b | F2 32 (20 needed) | -1,197 … 269,054 | 20 | 12 |
| `p_t` | int24 | E | P; measured 11 b | F2 32 (10 needed) | -502 … 577 | 11 | 13 |
| `zbar_t` | uint20 | S | z̄ ≤ T·2^FS ≤ 2^19 | F2 32 (18 needed) | 0 … 127,795 | 17 | 3 |
| `ebar_t` | uint23 | S | Σ_t z̄ ≤ T·2^19 = 2^22 | F2 32 (20 needed) | 0 … 370,925 | 19 | 4 |
| `post0_t` | int33 | E | rsr_s(P·K0M, ·); measured 30 b | F2 32 (30 needed) | -362,375,728 … 290,911,192 | 30 | 3 |
| `dw0_t` | int25 | S | rsr(post0·x, FP ≥ 16): \|·\| < 2^32·2^8/2^16 = 2^24 | F2 32 (22 needed) | -1,410,001 … 1,038,715 | 22 | 3 |
| `post2_t` | int40 | E | rsr_s(Lout·K2M, ·); measured 33 b | – | -4,131,876,273 … 1,450,631,525 | 33 | 7 |
| `dw2_t` | int32 | E | rsr(post2·ē, FS+FP); measured 17 b | F2 32 (17 needed) | -46,779 … 20,140 | 17 | 15 |
| `cq_t` | uint20 | S/dom | GQ (g_t, Q.16) < 2^20 (LOAD-checked) | – | 0 … 296,510 | 19 | 1 |
| `cqs_t` | int20 | S/dom | CQ (c_t, Q.16), \|CQ\| < 2^19 (LOAD-checked) | – | 0 … 59,302 | 17 | 3 |
| `k18_t` | uint18 | S/dom | VQ, S1M, K0M < 2^18 (LOAD-checked) | F2 18 (17–18 needed) | 35,399 … 193,811 | 18 | 0 |
| `anc_t` | uint17 | S/dom | ANC ≤ 2^ANCF, < 2^17 (LOAD-checked) | – | 328 … 328 | 9 | 8 |
| `wbound_t` | int10 | S/dom | WB ≤ 511, QMAX ≤ 127 | – | 127 … 254 | 9 | 1 |
| `idx_t` | uint9 | S | neuron index 0..511 | – | 0 … 511 | 9 | 0 |

Anonymous intermediates (`sw<W>` / `uw<W>`: widened sums and products before a shift or clip, 41 width
classes) are in `widths.csv` as `(anon) intW`. All have ≥ 0 spare bits; 0 overflows. The int33/int35/int41
classes with 0 margin are the saturation comparisons `x > 2^(bits−1) − 1` of `sat_bits`: they hold the
constants ±2^31 and ±2^40 exactly by construction.

**Where the DSPs and LUTs went** (HLS, `snn_system`, 7020; `hls_modules.csv`, F3 → F4):

| module | F3 LUT / DSP | F4 LUT / DSP |
|---|---|---|
| `learn` (engine, total) | 79,562 / 317 | **36,947 / 124** |
|   W0 SR write-back, 16 lanes | 46,690 / 196 | **21,656 / 65** (≈ 4 DSP per lane; both lane products, post₀ (33 b) × x and diff (26 b) × ANC, have an operand wider than a DSP48E1 port, so two DSPs each is the likely mapping) |
|   W1T·q backprop (per tick) | (inside `learn`) | 3,697 / 33 |
|   W2 SR write-back | 3,958 / 0 | 2,741 / 6 |
|   `ta_update` | 5,878 / 4 | 2,392 / 4 |
| `step` (forward core) | 23,665 / 39 | **13,955 / 18** |

### 2.1 Wraparound

* **No narrowed signal wraps.** Every one is structurally bounded, saturated by the code (sat_bits,
  clip), or empirically bounded with ≥ 3 bits of margin. Types listed with margin 0 sit exactly at
  their documented width and are bounded by a clip or a LOAD domain check.
* The intermediates are widened explicitly (`sw<W>` = W+1 bits for sums, Wa+Wb for products) before
  any shift or rounding. The narrowed C therefore computes the same integers as F3's int64 code.
* The output checksums stay `uint32_t` with the F3 mod-2^32 wrap.
* The F3 mod-2^64 backprop accumulator split (`(hi << 32) + lo`) is replaced by an int42. This is exact
  because |Σ W1T·q| ≤ 512 · 128 · 2^24 = 2^40 with q int25.

### 2.2 REC_V saturated to int24

* REC_V (`v = M − THR` before the reset, per tick) is needed only by the engine, in two places:
  * `sign(v)`, as the spike indicator;
  * the pseudo-derivative index `idx = min(|v|·VQ ≫ 24, LUTN − 1)`.
* With VQ ≥ 2047 (domain-checked) and LUTN ≤ 1024, every |v| ≥ 2^23 − 1 already maps to the last LUT
  entry. Saturating v to ±(2^23 − 1) therefore changes neither consumer.
* Measured peak: |v| ≤ 1,132,017 (22 bits). Saturation never triggered on the vectors.
* Measured VQ minimum: 35,399.

### 2.3 Builds compared

| build | g++ csim | csim_f2 (cl + ol) | csim_infer |
|---|---|---|---|
| default (narrow) | PASS, 0 mismatching words | PASS, 0 | PASS, 0 |
| `WIDE=1` (int64 everywhere = F3 arithmetic) | PASS | PASS | PASS |
| `DIAG=1` (IP computes chk_W0/chk_W2, as F3) | PASS | PASS (all 38 words from the IP) | PASS |
| `make range` (`SNN_RANGE`) | PASS, 0 overflows | PASS, 0 overflows | PASS, 0 overflows |

## 3. Bit-exact verification

| check | vectors | result |
|---|---|---|
| g++ `make -s clean && make -s csim && make -s csim_f2 && make -s csim_infer` (final sources; `csim_gpp.log`) | tv frozen / TA / e-prop 709 each; tv_f2 cl 1,861 + ol 709; infer frozen / TA 709 each | **PASS, 0 mismatching words**. W0 changes 956 (cl) / 675,385 (ol) and W2 changes 1,564 / 2,773, identical to F3. Diagnostic words 3,722 + 1,418 compared via the testbench recomputation. |
| Vitis C-sim (clang, `csim_design -O`), `snn_infer` 7020 (`logs/csim_vitis_snn_infer_*`) | tv frozen + TA, 709 each | **PASS, 0 mismatching words** |
| Vitis C-sim `snn_system` 7020 (`logs/csim_vitis_snn_system_*`) | tv_f2 cl 1,861 + ol 709 | **PASS, 0 mismatching words**, chk_W0/chk_W2 3,722 + 1,418 compared via the testbench recomputation. Re-run on the final sources (`_f4final`, after the accessor/OREG changes): PASS again, 1 h 32 min on the shared CPU (first run ≈ 28 min). |
| Vitis C-sim `snn_core` 7020 (`logs/csim_vitis_snn_core_*`) | tv frozen / TA / e-prop | **PASS** |
| C/RTL cosim | §5 | **Pass, 0 mismatching words** on every co-simulated slice: `snn_infer` 150 + 150 frames; `snn_system` cl 4 + ol 3 decisions (7020) and ol 3 decisions (K26 build) |

## 4. Results per top × part (HLS csynth, F3 final vs F4)

Vitis HLS 2026.1 csynth, final F4 sources, same flow and clock uncertainty as F3 (27 %). BRAM36 =
BRAM_18K / 2. Each cell reads F3 → **F4** (F4 % of the part) (Δ, Δ %). F3 = the final F3 projects
(`_v2` infer, `_v4` system, `_v3` core). The `snn_system` URAM row is the HLS step of the first KV260
implementation run (`_f4uramimpl`). `f3_vs_f4.csv` has the same data unformatted.

| top | part @ clock | BRAM36 F3 → F4 (% of part) | URAM | DSP F3 → F4 | LUT F3 → F4 | FF F3 → F4 | est. clock F4 (F3) | HLS slack F4 |
|---|---|---|---|---|---|---|---|---|
| `snn_infer` | 7020 @ 10 ns | 93.0 → **91.5** (65 %) (-1.5, -2 %) | 0 | 60 → **22** (10 %) (-38, -63 %) | 36,360 → **20,330** (38 %) (-16,030, -44 %) | 28,475 → **13,223** (12 %) (-15,252, -54 %) | 7.256 ns (7.261) | +0.04 |
| `snn_infer` | ZU3EG @ 5 ns | 93.0 → **91.5** (42 %) (-1.5, -2 %) | 0 | 60 → **22** (6 %) (-38, -63 %) | 36,234 → **20,271** (29 %) (-15,963, -44 %) | 26,103 → **10,936** (8 %) (-15,167, -58 %) | 3.646 ns (3.623) | +0.00 |
| `snn_infer` | K26 @ 5 ns | 93.0 → **91.5** (64 %) (-1.5, -2 %) | 0 | 80 → **26** (2 %) (-54, -68 %) | 34,971 → **19,991** (17 %) (-14,980, -43 %) | 20,346 → **10,083** (4 %) (-10,263, -50 %) | 3.611 ns (3.641) | +0.04 |
| `snn_infer`, W1T in URAM | K26 @ 5 ns | 29.0 → **27.5** (19 %) (-1.5, -5 %) | 8 | 80 → **26** (2 %) (-54, -68 %) | 34,754 → **19,774** (17 %) (-14,980, -43 %) | 20,346 → **10,083** (4 %) (-10,263, -50 %) | 3.611 ns (3.641) | +0.04 |
| `snn_system` | 7020 @ 10 ns | 139.5 → **126.0** (90 %) (-13.5, -10 %) | 0 | 371 → **142** (64 %) (-229, -62 %) | 118,340 → **61,286** (115 %) (-57,054, -48 %) | 98,922 → **40,775** (38 %) (-58,147, -59 %) | 7.293 ns (7.261) | +0.01 |
| `snn_system` | ZU3EG @ 5 ns | 138.5 → **126.0** (58 %) (-12.5, -9 %) | 0 | 371 → **126** (35 %) (-245, -66 %) | 117,597 → **60,514** (86 %) (-57,083, -49 %) | 89,312 → **34,947** (25 %) (-54,365, -61 %) | 3.641 ns (3.623) | +0.01 |
| `snn_system` | K26 @ 5 ns | 138.5 → **126.0** (88 %) (-12.5, -9 %) | 0 | 399 → **132** (11 %) (-267, -67 %) | 112,609 → **58,762** (50 %) (-53,847, -48 %) | 73,968 → **28,035** (12 %) (-45,933, -62 %) | 3.639 ns (3.641) | +0.01 |
| `snn_system`, W1T in URAM | K26 @ 5 ns | 74.5 → **62.0** (43 %) (-12.5, -17 %) | 8 | 399 → **132** (11 %) (-267, -67 %) | 112,107 → **58,260** (50 %) (-53,847, -48 %) | 73,986 → **28,035** (12 %) (-45,951, -62 %) | 3.639 ns (3.641) | +0.01 |
| `snn_core` | 7020 @ 10 ns | 254.5 → **242.5** (173 %) (-12.0, -5 %) | 0 | 137 → **109** (50 %) (-28, -20 %) | 59,445 → **43,556** (82 %) (-15,889, -27 %) | 49,335 → **34,361** (32 %) (-14,974, -30 %) | 7.256 ns (7.261) | +0.04 |
| `snn_core` | ZU3EG @ 5 ns | 226.5 → **214.5** (99 %) (-12.0, -5 %) | 0 | 137 → **109** (30 %) (-28, -20 %) | 59,250 → **43,414** (62 %) (-15,836, -27 %) | 45,406 → **30,710** (22 %) (-14,696, -32 %) | 3.646 ns (3.623) | +0.00 |
| `snn_core` | K26 @ 5 ns | 226.5 → **214.5** (149 %) (-12.0, -5 %) | 0 | 165 → **115** (9 %) (-50, -30 %) | 57,133 → **42,230** (36 %) (-14,903, -26 %) | 36,864 → **26,649** (11 %) (-10,215, -28 %) | 3.611 ns (3.641) | +0.04 |

* **`snn_infer`:** DSP −63…−68 %, LUT −43 %, FF −50…−58 %. BRAM barely moves: the weight memories
  were already int8, and the per-neuron arrays shrank from 32 bit to 17–24 bit but still occupy one
  BRAM_18K each.
* **`snn_system` (F2):** DSP −62…−67 %, LUT −48 %, FF −59…−62 %, BRAM −9…−17 %. The BRAM saving is REC_V:
  int64 → int24, 32 → 16 BRAM_18K.
* HLS timing is closed on every top × part, with slack +0.00…+0.04 ns after the uncertainty (est. Fmax
  137 MHz @ 10 ns, 274–277 MHz @ 5 ns).
* The legacy `snn_core` improves only by its forward path (DSP −20…−30 %, LUT −27 %). Its int64 in-core
  e-prop and int32 shadow/anchor arrays were deliberately left untouched (reference only). On BRAM it
  still does not fit the 7020 (173 %) or the K26 without URAM (149 %), and it is borderline on the ZU3EG
  (99 %).

**F2 against the 7020 in HLS.** Not every resource fits in the HLS estimate:
* BRAM 90 % and DSP 64.5 % fit;
* **LUT is 61,286 = 115.2 % of 53,200**, i.e. 8,086 LUT (15 %) over.

The dominant consumer (`hls_modules.csv`) is the engine `learn`: 36,947 LUT (69 % of the part) and 124
DSP. Within it, the **W0 SR write-back loop (`learn_Pipeline_VITIS_LOOP_296_12`, 16 lanes) uses 21,656
LUT and 65 DSP**. Next come the forward `step` (13,955 LUT, mostly the ALIF tick outline, 8.7k) and the
W1T·q backprop (3.7k LUT / 33 DSP).

**HLS's LUT estimate is not the deciding number.** Vivado post-route puts the same RTL at 25,466 LUT
(48 %), so F2 fits the 7020 (§6.2).


## 5. C/RTL co-simulation and latency

All runs use Vivado xsim on Verilog RTL from the final sources: `cosim_design -rtl verilog -trace_level none`,
with the same testbenches as C-sim. Every output word is compared against the golden expectation.

How the two diagnostic words are handled (they are not computed by the IP):
* The testbench checks that the RTL returns 0 in chk_W0 / chk_W2.
* It does not compare their golden values, because the testbench's recomputation needs the C model's
  memories. The co-simulation post-check replays the RTL outputs and never runs the C model; the
  accessor detects this and the words are counted as "not compared".
* The C pre-run of the same cosim compares them via recomputation (8 / 6 words, all equal).
* The full sets are covered in C-sim (§3).

Latencies are per transaction, from `sim/verilog/*.performance.result.transaction.xml`
(`reports/*_cosim_latency.txt`), at the core clock.

| top (part @ clock) | vectors co-simulated | transactions | result |
|---|---|---|---|
| `snn_infer` (7020 @ 10 ns) | `tv/`: first 150 of 709 frames frozen + the same 150 with ThreshAdapt | 303 | **Pass, 0 mismatching words** (31 words / frame) |
| `snn_system` (7020 @ 10 ns) | `tv_f2/cl`: first 4 of 1,861 closed-loop decisions, flags TA + e-prop | 10 | **Pass, 0 mismatching words** (36 compared words / decision + 2 diagnostic = 0) |
| `snn_system` (7020 @ 10 ns) | `tv_f2/ol`: first 3 of 709 stress decisions | 8 | **Pass, 0 mismatching words**. The RTL SR write-back changed **4,976 W0 and 13 W2** int8 weights, identically to the golden model (change counts and the XOR of the 16 lane RNGs match; the same counts as F3). |
| `snn_system` URAM + `SNN_BRAM_OREG` (K26 @ 5 ns) | `tv_f2/ol` first 3 | 8 | **Pass, 0 mismatching words**; W0 / W2 changes 4,976 / 13 as on the 7020. The 5 ns schedule: STEP 15,403 / 15,745 / 16,329, PE_LEARN **93,904** cycles. That is **≈ 0.55 ms per learning decision at 200 MHz**. |

**Latency (cycles at the core clock, measured in RTL), F3 → F4:**

| command | n | F3 median (min … max) | **F4 median (min … max)** | Δ | µs @ 100 MHz (F4) |
|---|---|---|---|---|---|
| STEP frozen (`snn_infer`) | 150 | 17,261 (16,226 … 18,636) | **15,109 (14,074 … 16,484)** | **−2,152 on every frame** (−12.5 % median) | 151 / 165 |
| STEP + ThreshAdapt (`snn_infer`) | 150 | 19,280 (18,090 … 20,706) | **16,088 (14,898 … 17,514)** | **−3,192 on every frame** (−16.6 %) | 161 / 175 |
| STEP in the F2 system (TA in the engine) | 7 | 16,882 … 18,947 | **14,728 … 16,793** | −2,154 each | 147–168 |
| **PE_LEARN, TA + e-prop** | 7 | 164,316 (data-independent) | **93,952** (data-independent) | **−70,364 (−42.8 %)** | **940** |
| **decision = STEP + PE_LEARN** | 7 | 181,198 … 183,263 | **108,680 … 110,745** | −72.5k (−40 %) | **≈ 1.09–1.11 ms = 2.8 % of the 40 ms period** |
| LOAD (once) | 1 | 322,113 / 323,109 | 322,113 / 323,104 | – | 3.2 ms |
| PE_LOAD (once) | 1 | 59,977 | 59,969 | −8 | 0.6 ms |
| TA_RESET (`snn_infer`) | 1 | 2,063 | 1,030 | −1,033 (ta_apply pass) | |

Where the cycles went:
* **STEP, −2,152:**
  * state-initialisation pass folded into tick 0: −1,027;
  * output-checksum pass fused: −1,031;
  * loop entry/exit overheads: the rest.
* **STEP with TA:** additionally −1,024 for the fused `ta_apply` pass and −16 elsewhere.
* **PE_LEARN, −70.4k:**
  * diagnostic W0 checksum removed: −53.8k;
  * spike-count pass pipelined (1,030 cycles instead of ≈ 16k);
  * DTH and dchk passes fused.
* PE_LEARN is now below F2's hand estimate (100.7k). Most of it is the W1T·q backprop, 5 ticks × 16,397 = 82k.

At 200 MHz the K26 cosim row gives ≈ 77–82 µs per system STEP and ≈ 0.55 ms per learning decision.
That 5 ns RTL with `SNN_BRAM_OREG` has 48 fewer PE_LEARN cycles and 86 fewer STEP cycles than the
10 ns one.


## 6. Vivado implementation (post-route, out of context) and vectorless power

`HLS_STEPS=csynth,export` runs `export_design -flow impl`: Vivado 2026.1 synthesis plus place & route of
the IP alone. It is out of context (`bd_0_wrapper`, one clock at the HLS target, no PS / AXI interconnect
/ DMA), as in F3.

All runs were made from the short directory `C:\f4` because of the Windows 260-byte path limit
(`Common 17-680`, see F3). The reports were copied to `reports/<project>_*`.

**Power is a vectorless ESTIMATE**: `report_power` on the routed design, default activity, no
simulation activity file, confidence "Medium", PL only.

### 6.1 `snn_infer` on the Zynq-7020 @ 10 ns (inference + TA)

| resource | F3 post-route | F4 HLS | F4 post-synth | **F4 post-route** | of a 7020 | Δ vs F3 post-route |
|---|---|---|---|---|---|---|
| LUT | 18,853 | 20,330 | 7,553 | **7,148** (6,746 logic + 402 memory) | **13.4 %** | −11,705 (−62 %) |
| FF | 16,342 | 13,223 | 7,257 | **7,257** | 6.8 % | −9,085 (−56 %) |
| DSP48E1 | 60 | 22 | 25 | **25** | 11.4 % | −35 (−58 %) |
| BRAM36 tiles | 95.5 | 91.5 | 94 | **94** (88 RAMB36 + 12 RAMB18) | 67.1 % | −1.5 |
| slices | 6,006 | – | – | 2,809 | 21.1 % | −53 % |
| timing @ 10 ns | met, WNS +0.132 | est. 7.26 ns | WNS +1.448 | **met, WNS +0.109 ns** (9.891 ns) | | ≈ unchanged |
| power (vectorless) | 0.208 W dyn + 0.111 W static | | | **0.074 W dynamic** + 0.109 W static = 0.183 W | | −64 % dynamic |

* The narrowing did not hurt `snn_infer`: timing is still met at 100 MHz.
* The critical path is the same routing-dominated one as in F3. The spike-list RAM (`spk`) read drives
  the W1T bank address: 9.24 ns, 73 % route, 0 logic levels.
* LUT and FF more than halved; the DSPs went from 60 to 25.
* Vectorless energy bound for one frozen STEP: 0.074 W × 151 µs ≈ **11 µJ** (F3: ≈ 36 µJ).

### 6.2 `snn_system` (F2) on the Zynq-7020 @ 10 ns: **fits, timing met**

| resource | F3 HLS (no impl in F3) | F4 HLS | F4 post-synth | **F4 post-route** | of a 7020 |
|---|---|---|---|---|---|
| LUT | 118,340 (222 %) | 61,286 (115 %) | 26,679 | **25,466** (24,083 logic + 1,383 memory) | **47.9 %** |
| FF | 98,922 | 40,775 | 19,110 | **19,113** | 18.0 % |
| DSP48E1 | 371 (169 %) | 142 | 132 | **132** | **60.0 %** |
| BRAM36 tiles | 139.5 | 126 | 129 | **129** (109 RAMB36 + 40 RAMB18) | **92.1 %** |
| slices | – | – | – | 8,218 | 61.8 % |
| timing @ 10 ns | est. 7.26 | est. 7.29 | WNS +0.837 | **met, WNS +0.320 ns** (9.680 ns) | Fmax ≈ 103 MHz |
| power (vectorless) | | | | **0.704 W dynamic** (signals 0.27, logic 0.17, DSP 0.12, clocks 0.08, BRAM 0.06) + 0.124 W static | |

* HLS over-estimated LUT by 2.4× here; it predicted 115 %, post-route is 48 %.
* Post-route hierarchy (`reports/*_f4impl_utilization_hierarchical_routed.rpt`):
  * engine `learn`: 17.5k LUT / 110 DSP, of which the W0 SR write-back is 10.2k LUT / 49 DSP and the
    W1T·q backprop 1.3k / 33;
  * forward `step`: 4.9k LUT / 22 DSP.
* The critical path is a route from the AXI-Stream input register slice to an RNG seed register in
  `load`: 95 % route, 0 logic levels.
* Remaining head-room on the 7020: 27.7k LUT, 88 DSP, **11 BRAM36**. BRAM is now the scarce resource.
* Vectorless energy bound per learning decision: 0.704 W × 1.1 ms ≈ **0.77 mJ**. This is an upper bound
  (default 12.5 % toggle rate on every net, no clock gating between decisions).

### 6.3 `snn_system` on the KV260 (xck26) @ 5 ns, W1T in URAM

| resource | F3 post-route (`_v4uram`) | F4 post-route (`_f4uramimpl`) | **F4 + `SNN_BRAM_OREG` post-route (`_f4uramoreg`)** | of a K26 |
|---|---|---|---|---|
| LUT | 72,848 | 25,016 | **24,975** (23,677 logic + 1,298 memory) | 21.3 % |
| FF | 38,861 | 14,734 | **14,609** | |
| DSP48E2 | 399 | 138 | **138** | |
| BRAM36 tiles | 76.5 | 63 | **63** (43 RAMB36 + 40 RAMB18) | |
| URAM | 8 | 8 | **8** | |
| post-synth CP | 4.93 ns | 5.108 ns (WNS −0.108) | WNS +0.677 | |
| **post-route timing @ 5 ns** | WNS **−0.383** (186 MHz) | WNS **−0.633** (5.633 ns, 178 MHz) | **met: WNS +0.049 ns** (4.951 ns, 0 failing endpoints) → **200 MHz** | |
| power (vectorless) | 1.99 W dyn + 0.30 W static | 0.660 W dyn + 0.292 W static | **0.672 W dynamic** (signals 0.25, logic 0.21, DSP 0.09, clocks 0.06, BRAM 0.06, URAM 0.01) + 0.292 W static | |

How the KV260 timing developed:

1. **F3's failing path is gone.** F3 failed on the `W0_anc` BRAM read → 64 × 32-bit SR multiplier. The
   SR product is now 26 × 17 bit (the d-identity in §1) and `W0_anc` is read through its BRAM output
   register (`latency = 2`). It no longer appears among the worst paths.
2. **The first F4 implementation still missed 200 MHz, by more than F3.** Every failing endpoint (184)
   was in the layer-0 forward MAC: W0 BRAM read → `mac_muladd_8ns_8s_16s` DSP48E2 → P register, with 8
   logic levels inside the DSP (4.34 ns logic). HLS's MAC macro has A/B/M/P registers. Vivado
   synthesis moved the B register into the BRAM and left the multiplier stage combinational. In F3
   this path was not among the worst ones; F3's worst path was the SR multiplier.
3. **Fix: `-DSNN_BRAM_OREG`** (`snn_infer.cpp`). W0 is bound with `latency = 2`, so its read goes
   through the BRAM's own output register and HLS schedules one more cycle. This is scheduling only:
   bit-exact, g++ / cosim verified.
   * It is a per-target option like `SNN_W1T_URAM`. The 7020 builds above do not use it; they meet
     100 MHz without it.
   * Post-synthesis WNS went from −0.108 to **+0.677 ns**. The next path is W2_anc read → W2 SR datapath
     (12 logic levels).
4. **Result: timing met at 200 MHz post-route, WNS +0.049 ns.**
   * The last routed path is the W0 SR write-back → W0 BRAM write data: 8 logic levels, 64 % route.
   * The margin is thin (1 % of the period). Expect run-to-run and block-design variation of the same
     order. If a block design loses it, the next lever is one more pipeline stage on the write-back's
     final clip / write (`BIND_OP` latency on the lane adder, or `latency = 2` on the W0 write port).
     That is not needed for the out-of-context IP.
   * Cosim of this build (ol 3 decisions): Pass, 0 mismatching words (§5).
   * Compared with F3 on the same part: LUT −66 %, FF −62 %, DSP −65 %, BRAM tiles −13.5, and vectorless
     dynamic power −66 %, **and 200 MHz instead of 186 MHz.**


## 7. What fits where

| board (part, clock) | `snn_infer` (inference + TA) | `snn_system` (F2: + TA / e-prop engine, SR) | `snn_core` (legacy, shadow) |
|---|---|---|---|
| **PYNQ-Z2 / Arty Z7-20** (xc7z020, 100 MHz) | **fits**. Post-route: 94 BRAM36 (67 %), 25 DSP (11 %), **7.1k LUT (13 %)**, timing met (WNS +0.109). F3: 35 % LUT, 60 DSP. | **fits (new)**. Post-route: 129 BRAM36 (**92 %**), 132 DSP (60 %), 25.5k LUT (48 %), 19.1k FF (18 %), **timing met at 100 MHz** (WNS +0.320). HLS said LUT 115 %. F3: does not fit (HLS DSP 169 %, LUT 222 %). | no (BRAM 173 %) |
| **Ultra96-V2** (xczu3eg, 200 MHz) | fits (HLS 42 % BRAM / 6 % DSP / 29 % LUT) | **fits in HLS (new)**: BRAM 58 %, DSP 35 %, LUT 86 %. Not implemented; the 7020 and K26 HLS/post-route LUT ratios (2.3–2.4×) suggest ≈ 26k LUT (37 %) post-route. 200 MHz would need `SNN_BRAM_OREG`, as on the K26 (the ZU3EG has no URAM). | borderline: BRAM 99 % in HLS |
| **Kria KV260** (xck26, 200 MHz) | fits (HLS 64 % BRAM; with W1T in URAM 19 % + 8 URAM) | **fits and meets 200 MHz post-route (new)** with W1T in URAM + `SNN_BRAM_OREG`: 25.0k LUT (21 %), 138 DSP (11 %), 63 BRAM36 (44 %) + 8 URAM, **WNS +0.049 ns**. F3: 186 MHz. | no on BRAM (149 %) unless the shadow arrays move to URAM |

**Answers to the F4 questions.**
* *Does F2 now fit the 7020?* **Yes, post-route, at 100 MHz.** HLS alone says no: LUT 115 %, 8.1k over,
  dominated by the 16-lane W0 SR write-back (21.7k HLS LUT). The binding resource is BRAM at 92 %
  (129 of 140), which leaves 11 BRAM36 for the block design.
* *Does F2 fit the ZU3EG?* **Yes in HLS**: BRAM 58 %, DSP 35 %, LUT 86 %, and the HLS LUT number is known
  to be ≈ 2.4× pessimistic. It was not implemented.
* *KV260 timing at 200 MHz?* **Met post-route (WNS +0.049 ns)**. Two steps were needed:
  * fixing F3's SR path (narrow product, anchor read through the BRAM register);
  * then fixing the forward MAC path that this exposed (`SNN_BRAM_OREG`).

  The margin is thin; see §6.3.
* *Latency.* A learning decision now takes ≈ 109–111k cycles: 1.1 ms at 100 MHz (7020) and ≈ 0.55 ms at
  200 MHz (K26). F3 took 181–183k. A frozen STEP takes 15.1k cycles median (F3: 17.3k).

## 8. Caveats

* **Label discipline.** §4 is HLS csynth estimates. §6 is Vivado post-route for four runs: `snn_infer`
  7020, `snn_system` 7020, and `snn_system` K26 (two variants). Power is a vectorless `report_power`
  estimate (default activity, PL only, no PS / board), not a measurement. Latency is RTL cosim cycles.
* **HLS LUT estimates are very pessimistic for the narrow code.** HLS / post-route LUT ratios:
  * `snn_infer` 7020: 2.8× (F3: 1.9×);
  * `snn_system` 7020: 2.4×;
  * `snn_system` K26: 2.3×.

  Fit decisions should rest on post-route numbers. The ZU3EG was not implemented; it fits in HLS.
* **Range evidence is part empirical.** Types marked **E** (L1, q, l0c, e/h, P, post₀, post₂, ΔW2) are
  bounded by the measured peaks on the two available vector families. These are net 0, int8, closed-loop +
  open-loop stress at matched η, 2,570 decisions, plus 709 frames × 3 modes for the core. Each has
  ≥ 3 bits of margin. F2's other vector sets (nets 1/2, int6/int4) are not present on this PC and were
  not checked. The structural (**S**) and domain-checked (**S/dom**) types hold for any input in the
  header domain, which `SNN_DOMAIN` enforces in C-sim at LOAD. The hardware does not check the domain:
  a host must not load constants outside it.
* **REC_V saturation (int24)** is exact only for its two consumers in the engine (sign, psi index with
  VQ ≥ 2047). A future consumer that needs the raw value would need the 33-bit form back.
* **Diagnostic words.** The default IP returns 0 in PE_LEARN words chk_W0 / chk_W2. The bit-exactness
  claim for those two words is "equal after testbench recomputation from the memories" (C-sim, all
  vectors). In cosim the RTL is checked to return 0. `-DSNN_DIAG` restores the F3 behaviour, verified
  in g++ (`make DIAG=1`).
* **`SNN_BRAM_OREG`** is used only for the 200 MHz K26 implementation and its cosim. The 7020 numbers are
  without it, and the ZU3EG / K26 HLS rows of §4 are without it as well.
* Out-of-context implementation: there is no Zynq PS, AXI interconnect, DMA or board I/O. A block design
  adds roughly 2–6k LUT and a few BRAM. On the 7020 the IP leaves 11 BRAM36, which is the tightest
  resource for a block design with an AXI-DMA.
* The legacy `snn_core` top keeps its int64 in-core e-prop (shadow weights), so its numbers improve only
  through the forward path. It is a reference, not a deployment target.
* Co-simulation covers subsets: 150 + 150 frames, 4 + 3 decisions, and 3 decisions on K26. The full sets
  pass in C-sim (g++ and Vitis clang).

## 9. Reproduce

```
cd fpga/hls
# g++ (WSL), all must PASS with 0 mismatching words
make -s clean && make -s csim && make -s csim_f2 && make -s csim_infer
make -s range                     # SNN_RANGE build: range proof -> build/range/*.txt (copy to archive/F4_narrow_types/range/)
make -s clean && make -s WIDE=1 csim csim_f2 csim_infer   # int64 (F3 arithmetic) build, for comparison
make -s clean && make -s DIAG=1 csim_f2                   # IP computes chk_W0 / chk_W2 (F3 behaviour)
# Vitis HLS (Git Bash, fpga/hls): ./run_f4.sh <top> <part> <clk_ns> <steps> [tag] [defs] [tv] [tb_max_frames]
./run_f4.sh snn_system xc7z020clg400-1 10 csim,csynth _f4
./run_f4.sh snn_system xck26-sfvc784-2LV-c 5 csynth _f4uram -DSNN_W1T_URAM
./run_f4.sh snn_infer  xc7z020clg400-1 10 csynth,cosim _f4cos150 "" "" 150
./run_f4.sh snn_system xc7z020clg400-1 10 csynth,cosim _f4cos4 "" tv_f2/cl 4
./run_f4.sh snn_system xc7z020clg400-1 10 csynth,cosim _f4cosol3 "" tv_f2/ol 3
# implementation from a short directory (Windows MAX_PATH, Common 17-680)
mkdir -p /c/f4 && F4_WORKDIR='C:\f4' ./run_f4.sh snn_system xc7z020clg400-1 10 csynth,export _f4impl
F4_WORKDIR='C:\f4' ./run_f4.sh snn_infer  xc7z020clg400-1 10 csynth,export _f4impl
F4_WORKDIR='C:\f4' ./run_f4.sh snn_system xck26-sfvc784-2LV-c 5 csynth,export _f4uramoreg "-DSNN_W1T_URAM -DSNN_BRAM_OREG"
./run_f4.sh snn_system xck26-sfvc784-2LV-c 5 csynth,cosim _f4uramoregcosol3 "-DSNN_W1T_URAM -DSNN_BRAM_OREG" tv_f2/ol 3
cd ../.. && python scripts/f4_hls_report.py --extra C:/f4/prj_... && python scripts/f4_hls_report.py --figure
```

At most 2 Vitis/Vivado jobs ran at a time; Vivado used its default 2 threads.

**Scratch directory.** Implementation ran in `C:\f4`, which reached **1.24 GiB (1,332,922,737 bytes,
10,182 files)**. It held 4 projects:
* `prj_snn_infer_xc7z020clg400-1_10ns_f4impl`: 160 MB;
* `prj_snn_system_xc7z020clg400-1_10ns_f4impl`: 377 MB;
* `prj_snn_system_xck26-sfvc784-2LV-c_5ns_f4uramimpl`: 381 MB;
* `prj_snn_system_xck26-sfvc784-2LV-c_5ns_f4uramoreg`: 381 MB.

All reports used here were copied to `reports/`. The agent's `rm -rf /c/f4` was refused by a tool
safety check, so **`C:\f4` still exists and should be deleted by hand** (`rmdir /s /q C:\f4`).

## 10. Files

| file | content |
|---|---|
| `README.md`, `PROGRESS.md` | this report; resume notes |
| `widths.csv`, `range/{core,infer,f2}.txt` | range proof: per signal type / anonymous width, min, max, assignments, overflows, bits needed, margin |
| `hls_results.csv` | one row per F4 HLS project: csynth resources, est. clock, slack, cosim, impl |
| `hls_modules.csv` | every module / loop row of every F4 csynth report |
| `f3_vs_f4.csv` | F3 final vs F4 per top × part, with deltas (HLS) |
| `reports/` | trimmed csynth reports; cosim reports + per-transaction latencies; Vivado export / post-route utilisation, timing, vectorless power |
| `logs/` | Vitis C-sim and cosim testbench outputs |
| `csim_gpp.log` | final g++ check |
| `fig_utilisation.png` | F3 (hatched) vs F4 (solid) HLS utilisation per board |
| `scripts/f4_hls_report.py` | collector (reuses `scripts/f3_hls_report.py`) |
