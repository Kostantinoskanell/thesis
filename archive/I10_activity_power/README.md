# I10 — Activity-Annotated FPGA Power: Spiking `S_star` vs. Dense `int8` Twin

**Date:** 2026-12-15 to 2026-12-16 (Windows 11 PC, AMD Vitis HLS + Vivado **2026.1**, free licence; `g++` C-sim in WSL2; CPU only)  
**Plan & Lock:** [`PLAN.md`](PLAN.md) (`PLAN.sha256` = `4295dfc6…727b`, locked 2026-12-15 19:40 EET before any vector export, HLS, or power run) + [`PLAN_A1.md`](PLAN_A1.md) (`PLAN_A1.sha256` = `3dfa1905…03f8`, locked 2026-12-16 00:20 EET before any `D3`, `D2b`, or fault-trace power run).  
**Status:** Complete (all 4 designs `D1`, `D2`, `D2b`, `D3` + all 3 `PLAN_A1` fault/flat traces `D2_flat`, `D2_ice`, `D2_weakRL` passed post-route netlist simulation bit-exact with **0 mismatching words** and High-confidence SAIF power; F3–F5 regression untouched and PASS). Uncommitted (per `PLAN.md`).

**In plain words.** We built three FPGA versions of the same walking controller: the spiking net computed clock by
clock (D1), the spiking net that only processes neurons that actually spiked (D2), and an ordinary non-spiking int8
network with the same layer sizes (D3). We then let Vivado estimate their power from the real switching activity of a
gate-level simulation on recorded walking data. Per control step, the event-driven spiking core uses **4.5x less
energy** than the dense network (8.9 vs 40.2 uJ). That is in line with, and slightly better than, the 3.0x predicted by
the 45 nm analytic model. The saving exists only if (i) zero spikes are skipped in *time*, not just masked (the
clock-driven and masked versions are 1.3x *worse* than dense), and (ii) the core's clock is stopped between 50 Hz steps.
Otherwise idle clock power (~16.5 mW for every design) dominates the 20 ms period and the ratio falls to 1.06x. These
are tool estimates, not board measurements.

![Energy vs analytic](figures/energy_vs_analytic.png)

---

## TL;DR & Decision-Rule Verdict

* **Question:** Does the analytic ~3.1× energy saving from spike sparsity (`T1C C4`, 45 nm `E1-v2`: `S_star` `329 nJ/step` vs. `1,015 nJ` dense MLP with the exact same layout) survive a real FPGA hardware flow (`xc7z020clg400-1 @ 100 MHz`, out-of-context post-route) when dynamic PL power is estimated with post-route netlist switching activity (**SAIF**) instead of Vivado's vectorless default?
* **Primary result (`PLAN.md` rule):**
  * **Dense `int8` twin (`D3`):** `89.5 mW` × `44,958 cycles` = **`40.22 µJ/step`**
  * **Spiking `S_star` event-driven skip (`D2`):** `51.3 mW` × `17,442.5 cycles` = **`8.94 µJ/step`**
  * **`R_gated = E_step(D3) / E_step(D2) = 4.50×` → SURVIVES (`≥ 2.0×` pre-set bar).**
* **Agreement with 45 nm analytic model (`E1-v2`):** At the 64-frame window spike rates (`enc 0.457 / h0 0.058 / h1 0.087 / h2 0.095`), the analytic ratio is `A = 1,015 / 334 = 3.04×`. **`R_gated / A = 1.48` → agrees** (at the upper edge of the pre-set `[0.67, 1.5]` band; FPGA favors `D2` slightly more than 45 nm ASIC accounting because dense `D3` spends `9.8 mW` on 30 active DSP multipliers + `43.4 mW` on BRAM reads, whereas `D2` replaces synaptic MACs with sparse BRAM additions and finishes `2.58×` faster in wall clock).
* **Why event-driven cycle skipping is essential (`D1` and `D2b`):**
  * **Clock-driven `S_star` (`D1`, no skip):** `61.9 mW` × `84,048 cycles` = **`52.02 µJ/step`** → `R_clk = E(D3)/E(D1) = 0.77×` (worse than the dense twin; `E(D1)/E(D2) = 5.82×`).
  * **Predicated `S_star` (`D2b`, secondary — gates BRAM read/add on `spike`, keeps fixed 84,048-cycle schedule):** `60.9 mW` × `84,048 cycles` = **`51.20 µJ/step`** → `E(D3)/E(D2b) = 0.79×`. Gating without shortening latency saves only **1.6%** (`0.82 µJ/step`) because the clock tree (`16.9 mW`) and fixed BRAM loop keep burning across all 84,048 cycles.
* **Critical 50 Hz system caveat (inter-step clock gating, `I1`):** If the PL clock is left running during the ~19.8 ms idle gap between 50 Hz steps, idle clock dynamic power (`16.4–16.7 mW`) adds `~325–332 µJ/period`, compressing full-period dynamic energy to `361.5 / 367.7 / 369.7 / 340.8 µJ` (`D3 / D1 / D2b / D2`, ratio **`1.06×`**). **The 4.50× active-step saving is realized at the 50 Hz system level only if the core's clock is gated between steps** (e.g. `BUFGCE` / `CE` sleep).
* **Descriptive walker-fault traces (`PLAN_A1`):** Running `D2`'s routed netlist on `flat-healthy` (`8.31 µJ`), `weakRL × 0.6` (`8.44 µJ`, `+1.6%`), and `ice μ = 0.15` (`8.54 µJ`, `+2.8%`) shows nearly constant event-driven energy across physical body/floor faults because `S_star`'s firing rates shift only slightly (`h0–h2`: `0.045–0.075` flat vs. `0.049–0.089` ice).

---

## 1. Post-Route Resources, Latency, SAIF Power, and Step Energy

Part: `xc7z020clg400-1` @ `10 ns` (100 MHz), Vivado 2026.1 out-of-context place-and-route. Every power number is Vivado `report_power` PL dynamic power (`set_units -power mW`, µW precision) annotated with SAIF from post-route functional netlist simulation (`xsim`, `write_verilog -mode funcsim`).

| Design | LUT | FF | BRAM36 | DSP48 | WNS (ns) | Mean latency (cycles) | Min / Max | `P_dyn` SAIF (mW) | `P_dyn` vectorless (mW) | `P_dyn` idle SAIF (mW) | `E_step` (µJ) | Bit-exact (64-frame window) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **D1** `S_star` clock-driven | 4,627 | 3,745 | 67.0 | 20 | +1.061 | 84,048 | 84,048 / 84,048 | 61.9 | 148.1 | 16.5 | **52.02** | yes, 0 words differ |
| **D2** `S_star` event-driven (gated) | 4,622 | 3,846 | 68.5 | 20 | +1.022 | 17,442 | 15,920 / 21,141 | 51.3 | 172.9 | 16.7 | **8.94** | yes, 0 words differ |
| **D2b** `S_star` predicated (secondary) | 4,699 | 3,765 | 67.0 | 20 | +0.893 | 84,048 | 84,048 / 84,048 | 60.9 | 147.7 | 16.6 | **51.20** | yes, 0 words differ |
| **D3** dense `int8` twin | 3,536 | 3,301 | 59.5 | 30 | +1.887 | 44,958 | 44,958 / 44,958 | 89.5 | 146.5 | 16.4 | **40.22** | yes, 0 words differ |
| `D2_flat` (descriptive `PLAN_A1`) | 4,622 | 3,846 | 68.5 | 20 | +1.022 | 16,517 | 15,545 / 17,647 | 50.3 | 172.9 | 16.7 | **8.31** | yes, 0 words differ |
| `D2_ice` (`μ = 0.15`, `PLAN_A1`) | 4,622 | 3,846 | 68.5 | 20 | +1.022 | 16,870 | 15,609 / 18,439 | 50.6 | 172.9 | 16.7 | **8.54** | yes, 0 words differ |
| `D2_weakRL` (`×0.6`, `PLAN_A1`) | 4,622 | 3,846 | 68.5 | 20 | +1.022 | 16,665 | 15,956 / 17,857 | 50.6 | 172.9 | 16.7 | **8.44** | yes, 0 words differ |

### SAIF Power Breakdown (mW)

![Power breakdown](figures/power_breakdown.png)

| Design | Clocks | Signals | Logic | BRAM | DSP | Total Dynamic | Device Static | Confidence | Nets Matched |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **D1** `S_star` clock-driven | 16.7 | 5.8 | 3.1 | 35.8 | 0.4 | **61.9** | 107.3 | High | 85% (11,417 / 13,463) |
| **D2** `S_star` event-driven | 17.4 | 5.7 | 3.1 | 23.1 | 2.0 | **51.3** | 107.3 | High | 84% (11,504 / 13,763) |
| **D2b** `S_star` predicated | 16.9 | 5.6 | 3.2 | 34.9 | 0.4 | **60.9** | 107.3 | High | 85% (11,459 / 13,468) |
| **D3** dense `int8` twin | 16.7 | 12.3 | 7.1 | 43.4 | 9.8 | **89.5** | 107.2 | High | 84% (9,093 / 10,844) |
| `D2_flat` | 17.4 | 5.6 | 3.1 | 22.1 | 2.1 | **50.3** | 107.3 | High | 84% (11,504 / 13,763) |
| `D2_ice` | 17.4 | 5.6 | 3.1 | 22.5 | 2.0 | **50.6** | 107.3 | High | 84% (11,504 / 13,763) |
| `D2_weakRL` | 17.4 | 5.7 | 3.1 | 22.4 | 2.1 | **50.6** | 107.3 | High | 84% (11,504 / 13,763) |

Notice how **vectorless Vivado power** (`146.5–172.9 mW`) completely inverts the ranking: vectorless puts `D2` (`172.9 mW`) *above* `D3` (`146.5 mW`), whereas real SAIF switching activity drops `D2` to `51.3 mW` (`3.37×` lower than vectorless) and `D3` to `89.5 mW`.

---

## 2. FPGA (SAIF) vs. 45 nm Analytic Energy (`E1-v2`) & 50 Hz Period Budget

![One-step activity trace](figures/activity_step.png)

| Quantity | FPGA SAIF (xc7z020, 100 MHz) | 45 nm Analytic (`E1-v2`, window rates) |
| :--- | :---: | :---: |
| **D3** dense `int8` twin | `40.22 µJ` | `1,015 nJ` |
| **D1** `S_star` clock-driven | `52.02 µJ` | `1,811 nJ` (rate = 1, no sparsity) |
| **D2b** `S_star` predicated | `51.20 µJ` | `1,811 nJ` (rate = 1, fixed schedule) |
| **D2** `S_star` event-driven (gated) | **`8.94 µJ`** | **`334 nJ`** |
| **`R_gated = E(D3) / E(D2)` (primary)** | **`4.50×`** | **`3.04×`** |
| `R_clk = E(D3) / E(D1)` | `0.77×` | `0.56×` |
| `E(D3) / E(D2b)` | `0.79×` | `0.56×` |
| `E(D1) / E(D2)` (event-skip speedup × power) | `5.82×` | `5.42×` |

| 50 Hz Control Period (20 ms) Dynamic Energy | Active Only (clock gated between steps) | Clock Running Between Steps (`+ P_idle × (20 ms − L)`) |
| :--- | ---: | ---: |
| **D3** dense `int8` twin | `40.2 µJ` | `361.5 µJ` |
| **D1** `S_star` clock-driven | `52.0 µJ` | `367.7 µJ` |
| **D2b** `S_star` predicated | `51.2 µJ` | `369.7 µJ` |
| **D2** `S_star` event-driven | **`8.9 µJ`** | **`340.8 µJ`** (`1.06×` vs `D3`) |

---

## 3. Test Vectors, Dense Twin Fidelity, and Bit-Exactness Checks

* **Test vectors (`vectors_sstar.json`):** 8 closed-loop MuJoCo episodes of integer `S_star` (`DSNNInt.step_np`, fresh seeds `101000–101031`, 0/8 falls, 2,400 frames across `flat`, `rough_04`, `slope_up_20`, `stairs_up_10`). Power window = frames 150–165 of episode 0 of each terrain = **64 STEP frames**.
  * Window spike rates (`enc / h0 / h1 / h2`): **`0.457 / 0.058 / 0.087 / 0.095`** (matching T1/T1C reference `0.453 / 0.054 / 0.084 / 0.095`; all 2,400 test frames: `0.458 / 0.056 / 0.082 / 0.092`).
* **Dense twin (`D3`, `vectors_dense.json`):** Identical layout `(187→64, [64+48]→256→256→256→12)`, distilled from 18,000 frames of `S_star` rollouts (36 training episodes, seeds `102000–102083`, 0 falls; 3,000 Adam steps, weight decay `1e-4`), post-training `int8` quantized (see [`docs/debug-log/2026-12-15_i10-dense-twin-quantisation.md`](../../docs/debug-log/2026-12-15_i10-dense-twin-quantisation.md)). Action MAE vs. integer `S_star`: `0.172` (int vs. float `0.0096`); ReLU nonzero fraction on the 64-frame window: `0.445 / 0.600 / 0.735 / 0.666` (0% saturation at 127).
* **Bit-exact gates (all PASS):**
  * `g++` C-sim (`fpga/hls/i10/Makefile`) and Vitis HLS 2026.1 C-sim: **0 mismatching words** over 2,464 frames for `D1`, `D2`, `D2b`, and `D3`.
  * Post-route netlist `xsim` (used to generate every SAIF): **0 mismatching words, 0 mismatching frames** across all 7 runs (`D1`, `D2`, `D2b`, `D3`, `D2_flat`, `D2_ice`, `D2_weakRL`).
  * F3–F5 regression (`make csim csim_f2 csim_infer csim_walker csim_adapter`): **PASS, 0 mismatching words**; zero F3–F5 source files modified.

---

## 4. Explicit Limits & Reproducibility

* **Estimate, not board measurement:** Vivado `report_power` with post-route SAIF combines Xilinx device models with simulated net toggle rates; it is an activity-annotated estimate, not a physical rail measurement. (As noted in `PLAN.md` and FeNN-DMA, board-level monitors on PYNQ-Z2 and KV260 measure the whole SoC/board rather than isolated PL dynamic power.)
* **Out-of-context scope:** Reports cover PL dynamic power of the compute core alone at 100 MHz (`xc7z020clg400-1`), excluding ARM PS, AXI interconnect, DMA, and board I/O. Device static power (`~107.3 mW`) is reported separately and excluded from `E_step` because it is a chip constant shared across all designs.
* **Single clock, part, and weight set:** One clock frequency (`100 MHz`), one part (`Zynq-7020`), and one trained weight set per design. Absolute µJ numbers on a 28 nm FPGA are not directly comparable to 45 nm ASIC nJ; only dimensionless ratios (`R_gated` vs. `A`) are compared.
* **Out-of-context clock:** Vivado warns that `HD.CLK_SRC` is not set on the OOC `ap_clk`, so the global clock
  buffer (BUFG) and the device-level clock spine are not modelled. "Clocks" (16.4-17.4 mW) is the clock net from the
  port to the loads, about equal for all designs. In a full system the clock cost per cycle is higher, which would
  *raise* the weight of latency, and with it the D2 advantage, a little.
* **Net match 84-85 %:** SAIF matched 84-85 % of the design nets (Vivado confidence "High"). Vivado propagates
  activity to the unmatched nets (mostly constant/tie-off and internal primitive nets) vectorlessly from the matched
  ones. The share is the same for every design.
* **Why the FPGA ratio (4.50x) sits above the analytic one (3.04x):** on the FPGA, energy is roughly cycles x per-cycle
  power. D2 needs 2.58x fewer cycles than D3 *and* draws 1.75x less power per cycle: no multipliers (DSP 2.0 vs
  9.8 mW), int8-add datapath (signals 5.7 vs 12.3 mW), fewer BRAM words read (13.7k vs 43.7k per step in the schedule
  model). The 45 nm model charges per operation and memory access and has no per-cycle clock overhead. The pre-set
  agreement band is [0.67, 1.5], and R_gated / A = 1.48 is at its upper edge.
* **The dense twin is a power load, not a validated walker:** it is distilled from S_star (action MAE 0.17), so its
  ReLU activity is realistic. It is not a tuned dense controller, and a different dense design (e.g. more lanes, a
  wider word, lower latency) would give a different E_step. Note that the D2 vs D3 comparison is at **equal
  parallelism** (4 lanes, the same BRAM word layout and the same input stage), as PLAN.md fixes.
* **Activity figure:** `figures/activity_step.{png,gif}` is a cycle-schedule model of one window frame (spike lists /
  ReLU nonzeros -> which weight words are read). Its cycle totals match the measured netlist latencies within 0.7 %
  (D3 44,934 vs 44,958; D2 16,555 vs 16,444; D1 84,183 vs 84,048). It is not drawn from the SAIF itself.
* **Deviations from PLAN.md:** (1) the dense integer golden model lives in `src/nmc/fpga/i10_int.py` (`DenseInt`), not
  in a separate `i10_dense_int.py`. (2) The optional F4-navigator healthy/faulted run was replaced by a descriptive
  walker-fault run (`PLAN_A1.md`). (3) The optional xck26 @ 5 ns secondary part was not run. (4) The D3 flow process
  had been started before the power-script fix, so its power stage was rerun separately on the same SAIFs (see the
  debug log).
* **Scratch directory:** all builds, checkpoints, netlists, SAIFs (several hundred MB) and exported weights/vectors are in
  `C:\Users\hapos\i10_build` (outside the repo). Only text reports were copied to `reports/`. **The user can
  delete `C:\Users\hapos\i10_build`** once the SAIFs/checkpoints are no longer needed. Re-running the whole flow
  needs `scripts/i10_vectors.py` -> `fpga/hls/i10/run_hls_i10.sh` -> `scripts/i10_flow.py <D>` -> `scripts/i10_analyze.py`.
* **Archived files:**
  * HLS sources: `fpga/hls/i10/` (`i10_common.h`, `sstar_core.cpp`, `dense_core.cpp`, `tb_i10.cpp`, `tb_i10.sv`, `i10_impl.tcl`, `i10_power.tcl`, `run_hls_i10.tcl`, `run_hls_i10.sh`)
  * Golden models & scripts: `src/nmc/fpga/i10_int.py`, `scripts/i10_{vectors,flow,analyze,activity,collect_reports}.py`
  * Raw JSON/tables & text reports: `results/{summary.json,tables.md,flow_*.json,vectors_*.json}`, `reports/{hls,impl,power,sim,logs}/` (82 files; checkpoints/netlists/SAIFs kept out of repo in `C:\Users\hapos\i10_build`)
  * Figures: `figures/{power_breakdown.png,energy_vs_analytic.png,activity_step.png,activity_step.gif}`
  * Debug logs: `docs/debug-log/2026-12-15_i10-dense-twin-quantisation.md`, `docs/debug-log/2026-12-16_i10-xsim-saif.md`
