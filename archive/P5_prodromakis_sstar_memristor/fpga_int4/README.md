# P5-FPGA-int4 — 4-Bit Prodromakis Memristor-Aware `S_star` Synthesized on FPGA

**Date:** 2026-12-16 · AMD Vitis HLS + Vivado **2026.1** (out-of-context post-route on `xc7z020clg400-1 @ 100 MHz` + Vitis HLS `csynth` on `xck26-sfvc784-2LV-c @ 200 MHz`) · bit-exact against `scripts/p5_fpga_int4.py` · uncommitted.

## Motivation (Bridging `P5` Memristors → `I10`/`F5` FPGA Hardware)

In `P5` (`../README.md`), 25 seconds of pure-spiking memristor-aware QAT rescued the stair-climbing spiking walker `T1 S*` down to **4-bit (16-level) weights**. Here we take that exact checkpoint (`data/p5_memristor/sstar_memaware_L16_s0.pt`), quantize all weights to **exact symmetric `ap_int<4>` (`{-7..+7}`)**, pack **8 weights per 32-bit BRAM word (`LANES = 8`)** inside an event-driven HLS core (`fpga/hls/p5_int4/sstar_int4_core.cpp`, exact architectural twin of `I10 D2`), verify **bit-exact parity over 500 stair-climbing frames**, and run **real Vivado 2026.1 post-route place-and-route**.

---

## 1. Real Vivado 2026.1 Post-Route Comparison (`xc7z020clg400-1 @ 100 MHz`)

| Metric | `I10 D2` (`S*` **int8**, 4 lanes) | **`P5_int4` (`S*` int4, 8 lanes)** | Delta |
|---|---:|---:|---:|
| **Weight memory footprint** | `149.6 KB` | **`74.8 KB`** | **`−50.0 %` (2× smaller)** |
| **Post-Route BRAM36 Tiles** | `68.5 / 140` (`48.9 %`) | **`40.0 / 140` (`28.6 %`)** | **`−41.6 %` (`−28.5` BRAM36 saved!)** |
| **Post-Route Slice LUTs** | `4,622` (`8.7 %`) | `5,409` (`10.2 %`) | `+17.0 %` (8-lane unpack) |
| **Post-Route Slice FFs** | `3,846` (`3.6 %`) | `4,398` (`4.1 %`) | `+14.4 %` |
| **Post-Route DSP48** | `20` (`9.1 %`) | `26` (`11.8 %`) | `+6` DSPs (8 input MAC lanes) |
| **Post-Route WNS (`100 MHz`)** | `+1.022 ns` (`0` failing) | **`+0.649 ns` (`0` failing)** | Timing met cleanly! |
| **Vectorless Dynamic / Total Power** | `172.9 mW` / `280.2 mW` | `177.0 mW` / `285.0 mW` | Equivalent (`BRAM = 37 mW`) |
| **Bit-Exact C-Sim (`500` stair frames)** | `0` mismatches (`64` frames) | **`0` mismatches (`500` frames, `12,500` words)** | **100 % BIT-EXACT** |

### Kria KV260 (`xck26-sfvc784-2LV-c @ 200 MHz`, Vitis HLS `csynth` estimate)
* **BRAM18:** `78` (`27 %`) · **DSP48:** `30` (`2 %`) · **FF:** `6,205` (`2 %`) · **LUT:** `16,153` (`13 %`) — fits on KV260 with massive headroom for the full navigation + locomotion + adaptation stack!

---

## 2. Exact 4-Bit Integer MuJoCo Validation (`64` Fresh Episodes, Seeds `195000–195015`)

Using exact `sstar_ref` integer arithmetic (`ap_int<4>` symmetric `{-7..+7}` weights, `int16` Q.12 inputs, `int32` LIF states, `Q.15` leaks — **zero float inside the core**):

| Terrain (`16` eps each) | Falls | Crossing (`≥ 2 m`) | Mean Progress |
|---|---:|---:|---:|
| `flat` | **`0 / 16` (`0.0 %`)** | **`100.0 %`** | `5.59 m` |
| `rough_04` | **`0 / 16` (`0.0 %`)** | **`100.0 %`** | `5.61 m` |
| `slope_up_20` | **`0 / 16` (`0.0 %`)** | **`100.0 %`** | `5.47 m` |
| `stairs_up_10` | `4 / 16` (`25.0 %`) | `75.0 %` | `4.49 m` |
| **Overall (`64` eps)** | **`4 / 64` (`6.2 %`)** | **`93.8 %`** | **`5.29 m`** |

Measured per-tick spike rates across all 64 exact `int4` episodes: `enc 3.80 %`, `h0 12.13 %`, `h1 14.01 %`, `h2 9.56 %`.

*Honest note:* In `P5` Phase 2, `sstar_memaware_L16_s0.pt` was fine-tuned with 16 uniform unsigned-grid levels (achieving `0/16` stair falls in float-state eval), whereas mapping directly without fine-tuning to symmetric signed `{-7..+7}` (15 levels) plus `int32` integer LIF arithmetic incurs `4/16` falls on 10 cm stairs while keeping **`0/48` falls (`100 %` crossing)** across flat, rough, and slope. Re-running the 25-second QAT loop directly on the symmetric 15-level `{-7..+7}` grid is a straightforward next step if `0/16` stair falls are needed on-chip.

---

## 3. Archived Reports & Sources
* HLS IP & testbench: [`fpga/hls/p5_int4/`](../../../fpga/hls/p5_int4/) (`sstar_int4_core.cpp`, `p5_int4_common.h`, `tb_p5_int4.cpp`, `run_hls_p5_int4.tcl`)
* Validation & vector export script: [`scripts/p5_fpga_int4.py`](../../../scripts/p5_fpga_int4.py), [`mujoco_int4_validation.json`](mujoco_int4_validation.json)
* Reports: [`reports/csim_z7020.log`](reports/csim_z7020.log), [`reports/csynth_z7020.rpt`](reports/csynth_z7020.rpt), [`reports/csynth_k26.rpt`](reports/csynth_k26.rpt), [`reports/util.rpt`](reports/util.rpt), [`reports/timing.rpt`](reports/timing.rpt), [`reports/power_vectorless.rpt`](reports/power_vectorless.rpt)
