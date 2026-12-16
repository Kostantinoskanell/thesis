# I10 PLAN: activity-annotated FPGA power, spiking S_star vs its dense int8 twin

Written 2026-12-15 ~20:00 EET, before any vector export, any HLS run and any power run. Only reading has happened.
Amendments: dated, appended at the end, each with its own sha256 file. Nothing in this file is edited after the lock.

## Question
Does the analytic ~3.1x energy saving from spike sparsity (T1C C4, E1-v2 45 nm: S_star 329 nJ/step at measured rates
vs 1,015 nJ for a dense MLP with S_star's layout) survive a real FPGA hardware flow, when dynamic power is estimated
with switching activity from simulation (SAIF) instead of Vivado's vectorless default?

## Designs (new HLS C++ under `fpga/hls/i10/`; F3-F5 sources are not edited)
All designs share: the same S_star layout (scan 187 -> 64, [64 + 48 proprio] -> 256 -> 256 -> 256 -> 12), int8
per-row weights, weights in BRAM as 32-bit words holding 4 int8 weights, **4 lanes** (4 weight bytes consumed per
cycle by 4 adders / multipliers), the same AXI4-Stream in/out, `ap_ctrl_hs` block protocol, a scalar `cmd` port
(LOAD / STEP), and the **identical input stage** (dense int16 x int8 MACs: scan 187 -> 64 and proprio 48 -> 256).

* **D1 `sstar_clk` (clock-driven S_star).** Integer S_star exactly as `src/nmc/fpga/dsnn_int.py` (step_np),
  T = 2 ticks, LIF with Q.15 leak multipliers, membrane readout. Every synaptic layer (enc -> h0, h0 -> h1, h1 -> h2,
  h2 -> readout) reads **every** weight row every tick and adds `spike ? w : 0` (no skipping, no gating).
* **D2 `sstar_evt` (event-driven skip = gated).** Same numerics. Per tick, the spiking neurons are written to a
  spike list and only the weight rows of spiking presynaptic neurons are read and accumulated (the F5 `walker_infer`
  scheme). Zero spikes cost no weight read and no add; latency is data-dependent.
* **D2b `sstar_cg` (optional, secondary).** D1's schedule (all rows visited) with the weight read and the
  accumulator write predicated on the spike bit (clock-enable style gating, same latency as D1). Run only if time
  allows after D1/D2/D3; reported as secondary.
* **D3 `dense_twin` (dense int8 MLP, same layout, no sparsity).** Clock-driven: every MAC every step, ReLU zeros are
  NOT skipped. int8 activations in [0, 127] after ReLU; per-neuron integer requantisation multiply-shift; the
  12 outputs in Q.12 by one multiply-shift (as S_star's readout).
  - Weights: an MLP of exactly this layout distilled from S_star (CPU only): data = observations of closed-loop
    MuJoCo walking of the integer S_star on training seeds 102000-102xxx (disjoint from the test seeds below),
    label = the integer S_star action; MSE, Adam; then post-training int8 quantisation (per-row weights, per-layer
    activation scales calibrated on the training set). Its role is a realistic power load (realistic ReLU activity),
    not a walker. Its action MAE vs S_star on the test frames is reported (descriptive); a short closed-loop flat check
    is descriptive only.
  - Golden model: a numpy integer model (`src/nmc/fpga/i10_dense_int.py`).

## Bit-exactness (gate before any power number is used)
* g++ C-sim (WSL, header-only ap_int) and Vitis C-sim: every output word (12 actions + per-population spike counts +
  state checksums for S_star; 12 actions + per-layer checksums for D3) equals the Python integer model on all
  exported frames. S_star reference = `DSNNInt.step_np` (unchanged file).
* The RTL used for power is also checked: the simulation that produces the SAIF compares every output word of every
  window frame with the expected file (0 mismatches required).
* The F3-F5 targets (`make csim csim_f2 csim_infer csim_walker csim_adapter`) must still pass unchanged at the end.

## Test vectors (fresh seeds; CPU MuJoCo, no GPU)
* Closed-loop MuJoCo walking of the **integer** S_star (DSNNInt acting) with the T1 sim2sim protocol
  (`nmc.locomotion.terrain_mujoco`, tiles `assets/t1_terrain/t1s_final/tiles_5001.npz`, forward 0.6 m/s, heading 0).
* Cells: flat, rough_04, slope_up_20, stairs_up_10. Seeds: 101000 + 10 x cell_index + episode (episodes 0, 1),
  300 steps each (or until a fall). No earlier I-/T-/LC-experiment used seeds >= 100000 in this protocol.
* C-sim set: all frames. **Power window:** frames 150-165 (16 consecutive STEPs) of episode 0 of each of the 4 cells
  = **64 STEP frames**, identical XQ frames for every design (D3 consumes the same int16 inputs). If an episode ends
  before step 166, episode 1 of the same cell is used.
* The window's per-population spike rates are reported next to the T1/T1C rates (enc 0.45, h 0.054 / 0.084 / 0.095).

## Flow and parts
* Vitis HLS 2026.1 csynth, part **xc7z020clg400-1 @ 10 ns** (100 MHz), the F5 part and clock. (Secondary, only if
  time: xck26 @ 5 ns.)
* Vivado 2026.1 out-of-context implementation of the HLS Verilog (synth_design -mode out_of_context, opt, place,
  route; default strategies; create_clock 10 ns on ap_clk). Post-route utilisation and timing are reported.
* **Activity:** post-route functional simulation (xsim, `write_verilog -mode funcsim`, UNISIM) of the routed netlist,
  driven by a SystemVerilog testbench that streams LOAD then the 64 window STEPs back to back. SAIF is logged for all
  nets from the first window `ap_start` to the last window `ap_done` (LOAD excluded). `read_saif` into the routed
  checkpoint, `report_power`. The net match rate and Vivado's confidence level are recorded.
  - Fallback (only if the netlist simulation is infeasible in the time available): SAIF from behavioural RTL
    simulation of the HLS Verilog, mapped by name; stated as such, with its match rate.
* **Idle activity:** a second SAIF window of 20,000 cycles with the clock running and no `ap_start` (what the IP burns
  between 50 Hz steps if its clock is not gated).
* Reference: Vivado vectorless `report_power` (default activity) on the same routed design.

## Metrics
* P_dyn = PL dynamic power from `report_power` with the window SAIF (W), with its breakdown (clocks, signals, logic,
  BRAM, DSP). Static power is reported but excluded (it is a device constant).
* Latency L = mean cycles from `ap_start` to `ap_done` of a STEP over the window (includes streaming in/out), at 10 ns.
* **E_step = P_dyn x L** (energy per control step, active only). Secondary: E_period = E_step + P_idle x (20 ms - L)
  (no clock gating between steps) and the same with the clock gated between steps (idle dynamic = 0).
* **Primary ratio R_gated = E_step(D3) / E_step(D2).** Secondary: R_clk = E_step(D3) / E_step(D1);
  E_step(D1) / E_step(D2).
* Analytic comparison: E1-v2 (scripts/t1s_energy.direct_snn_nj, same accounting as T1C C4) of S_star at the window's
  measured rates, and of the dense twin (rate-independent, 1,014.8 nJ). Analytic ratio A = dense / S_star.

## Decision rules (pre-set)
* **Saving survives (in this flow):** R_gated >= 2.0.
* **ASIC-analytic only:** R_gated < 1.3 and R_clk < 1.3. The thesis energy claim is then restated as an ASIC-analytic
  claim.
* Otherwise: **partially survives** (1.3 <= R_gated < 2.0, or only R_clk >= 1.3).
* **Agreement with analytic:** the FPGA ratio R_gated "agrees" with A if R_gated / A is in [0.67, 1.5]; otherwise
  it disagrees, and the README says in which direction and why (which hardware cost the 45 nm model does not see).
* Absolute FPGA energies are NOT compared with 45 nm ASIC nJ as like-for-like (different technology, FPGA routing
  and clock overheads); only ratios are compared.

## Optional (after the primary)
* F4 navigator `snn_infer` (SNN v2) with SAIF from a healthy vs a faulted input trace (I1's clock-gating question),
  same flow; descriptive only.

## Limits stated in the README
Vivado `report_power` with SAIF is an estimate (device models + simulated toggle rates), not a measurement. Board
monitors (PYNQ-Z2, KV260) cannot isolate PL power (FeNN-DMA note), so a board measurement would not be better here.
Out-of-context: no I/O, no PS, no AXI interconnect. One clock (100 MHz), one part, one set of weights per design.

## Compute rules
Board-free, no GPU. At most 3 concurrent Vivado/HLS jobs. Builds in `C:\Users\hapos\i10_build` (outside the repo);
only reports are copied into this archive. Nothing is committed or pushed.
