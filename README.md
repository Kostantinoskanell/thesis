# Memristor-Inspired Neuromorphic Control for Quadruped Robotics

Undergraduate diploma thesis (Department of Electrical and Computer Engineering, University of Patras).  
End-to-end **spiking neural network (SNN)** control and online adaptation on a rigid-body **Unitree Go2** quadruped in MuJoCo / Isaac Lab, paired with **memristive device emulation** and **Vitis HLS / Vivado FPGA synthesis** structurally analogous to a memristive crossbar.

- **Proposal:** [`proposal/proposal.tex`](proposal/proposal.tex) · [`proposal/proposal.pdf`](proposal/proposal.pdf)
- **Master Roadmap:** [`ROADMAP.md`](ROADMAP.md)
- **Design Decisions & Audit Log:** [`docs/references/sota_decisions.md`](docs/references/sota_decisions.md)
- **Supervisor Meeting Kit (Dec 2026):** [`docs/meeting_hatzilygeroudis/MEETING_BRIEF_2026-12.md`](docs/meeting_hatzilygeroudis/MEETING_BRIEF_2026-12.md) · journey videos are kept out of git (local `media/`, see [`docs/VIDEO_COVERAGE.md`](docs/VIDEO_COVERAGE.md))
- **Thesis Draft Chapters:** [`docs/thesis/README.md`](docs/thesis/README.md) · **Research Diary:** [`docs/THESIS_DIARY.md`](docs/THESIS_DIARY.md)

---

## System Architecture

<img src="docs/assets/img/architecture.svg" alt="Two-layer spiking control architecture">

Two-layer closed-loop spiking control under full rigid-body physics (MuJoCo Go2, 250 Hz PD torque actuators):
1. **25 Hz Spiking Navigator (`SNN v2`):** 32-ray LiDAR + sigma-delta ON/OFF events → `105 → ALIF 512 → ALIF 512 → 4` (`T = 5` ticks, `317,952` int8 weights).
2. **50 Hz Spiking Walker (`L9 PopSAN` flat / `T1 S*` terrain & stairs):** proprioception (+ 187-ray height scan compressed to 64 LIF neurons for `S*`) → 12 joint position targets (`T = 2` ticks).
3. **Adaptation Layer:** rigorously compared **online synaptic plasticity** (R-STDP, e-prop, meta-ES, homeostatic gates) against **frozen-weight reafferent spiking adapters** (`ReS-RMA-v2`, closed-loop `V3.1` + Safety Monitor v2, and `L-ReS-RMA`).
4. **Memristor & FPGA Co-Design:** software device emulation of finite-level noisy memristive synapses (`D-A`, `D-A2`, `L9c`) plus bit-exact digital FPGA cores in Vitis HLS / Vivado (`F1`–`F5`) reproducing bounded on-chip weights, saturation, and local updates in BRAM/URAM (not analog device physics).

---

## Results at a Glance (Post-Audit, December 2026)

From the Track 3 audits onward (X1+, V3.x, T1, LC5, I-series) primary claims are pre-registered (locked `PLAN.md` + `PLAN.sha256`), paired across seeds/networks, Holm-corrected, with TOST (`±5 pts`) for nulls. Earlier milestones (M-track, pilots) were not pre-registered; see each archive.

| Track | Milestone(s) | Key Result (Verified) | Honest Caveat / Limit | Archive |
| :--- | :--- | :--- | :--- | :--- |
| **Navigator** | `T1`, `T2`, `P2`, `E1` | **`SNN v2`: 80.9% success** (matches MLP `81.3%`), **`881 nJ/decision`** (`2.70×` below dense int8 MLP, `1.37×` below sparse int8 MLP) | `~17%` above an equally sparse 3-bit QNN twin; main failure mode is moving-obstacle collisions (`AV`, `M12`) | [`P2_snn_v2`](archive/P2_snn_v2), [`E1_energy_v2`](archive/E1_energy_v2) |
| **Classical Plasticity** | `M5`, `P1`, `P3`, `E2b`, `E4`, `E7`, `BL`, `AU` | On strong `SNN v2`, local synaptic rules (R-STDP, e-prop, meta-ES) yield **0/28 gains** on body shifts and fail on unseen shift families; homeostasis (`D30`/`D34`) is protective, not broadly adaptive | `e-prop` retained a real `+10.1 pt` dropout gain only on older weaker nets (`P1`, survives deadlock control `BL`); negative result is well-controlled | [`P3_adaptation`](archive/P3_adaptation), [`E2b_body_shifts`](archive/E2b_body_shifts), [`E7_heldout_family`](archive/E7_heldout_family) |
| **Memristor Emulation** | `D-A`, `D-A2`, `L9b`, `L9c`, `R5` | **Accumulate-then-write** rescues 16-level memristive learning to **95%** (cancel window cuts writes **37%**); **device-in-the-loop training** cuts noisy 16-level walker falls **15.9% → 3.0%** (`L9c`; naive 16-level quantisation alone gave 69% falls, `L9b`) | Software NeuroSim-style device models (no physical RRAM crossbar); adaptive-threshold volatile-memristor encoder (`R5`) not yet run | [`DA2_accumulate_write`](archive/DA2_accumulate_write), [`L9c_device_walker`](archive/L9c_device_walker) |
| **Reafferent Adaptation** | `RTMA-v2`, `V3.1`, `L-RTMA`, `X1–X3`, `I3` | Open-loop `ReS-RMA-v2`: **`+15.5 pts`** mean over 13 nav shifts (INT8 ≡ float within `±5 pts`). Closed-loop **`V3.1`**: **`+15.2 pts`** on out-of-range `+60°` twists (`oor6`); Safety Monitor v2 (`AUROC 0.92/0.85`) cuts unfixable-fault collisions **`11–12 pts`** | **`X2`/`X3` controls:** hand-designed compensation pathways carry the bulk of the gain; training-free heuristics through the same pathways tie the spiking adapters (`±5 pts` nav, `76.9%` oracle share loco). `V3.1` spiking arm loses `−3.8` on `none`. Dead leg (`I3`) fails to walk. Push reflex (`VSR`, `52.8%` 4-kick) is **exploratory** | [`V3_1_gated_closed_loop`](archive/V3_1_gated_closed_loop), [`X3_nav_heuristic_control`](archive/X3_nav_heuristic_control), [`X2_pathwayA_controls`](archive/X2_pathwayA_controls) |
| **Flat Spiking Walker** | `L8`, `L9` | `PopSAN` (`T = 2` state carry, `109,688` weights): **`0/420` held-out falls** at **`26.3 nJ/step`** (`4.8×` below int8 MLP student, `43×` below MLP teacher) | Distilled from an MLP teacher; original `L-C` full stack trailed teacher by `−5.9 pts` on dynamic turns | [`L9_mujoco_spiking_walker`](archive/L9_mujoco_spiking_walker), [`LC_full_stack`](archive/LC_full_stack) |
| **Terrain, Stairs & Full Stack** | `T1`, `T1C`, `LC5` | Perceptive spiking walker **`S*`** (`174,784` weights, `329 nJ/step`): **`96/96` (100%) on 10 cm stairs**, rough ground, `40°` slopes, 15 cm obstacles. **`LC5` full stack (`SNN v2 + S*`, 3,000 paired eps):** **`80.8%` success**, level with MLP teacher (`81.8%`, `−1.0 [−2.7, +0.6]`), `0.1%` falls, **`81.9 µJ/m`** (`0.48×` teacher stack) | `15 cm` stairs up fail in MuJoCo (`39%` Isaac); `S*` has no slip training and fails on `ice μ = 0.15` (`82.7%` falls); `63%` of saving vs. MLP student comes from `187→64` scan compression and `37%` from sparsity | [`T1_terrain_walker`](archive/T1_terrain_walker), [`LC5_terrain_walker_stack`](archive/LC5_terrain_walker_stack) |
| **FPGA Synthesis** | `F1`–`F5` | Real **Vivado 2026.1** synthesis & post-route: `snn_infer` (`151 µs` cosim median, `94 BRAM / 25 DSP` post-route 7020); `snn_system` with F2 learning fits **Zynq-7020 @ 100 MHz** (`129 BRAM / 132 DSP / 25.5k LUT` post-route) and **Kria KV260 @ 200 MHz** (`63 BRAM + 8 URAM` post-route); `walker_infer` (`34.5 BRAM / 2 DSP`) & `loco_adapter` (`10.5 BRAM / 3 DSP`) **bit-exact** with MuJoCo (`3/216` vs `4/216` falls, TOST ≡) | Inference full stack on Zynq-7020 uses `139/140` BRAM36 (no margin left for AXI-DMA); K26 walker/adapter numbers are HLS estimates (not yet post-route); physical HIL & rail power require a board | [`F4_narrow_types`](archive/F4_narrow_types), [`F5_walker_fpga`](archive/F5_walker_fpga) |

---

## Visual Highlights

<table>
<tr>
<td align="center" width="50%">
<img src="archive/T1_terrain_walker/t1s/final_gifs/sbs_teacher_vs_Sstar_stairs_up_10.gif" alt="T1 S_star spiking walker climbing 10 cm stairs"><br>
<sub><b>T1 teacher vs S* spiking walker, side by side:</b> S* climbs 10 cm stairs in 96/96 held-out episodes at 329 nJ/step (<a href="archive/T1_terrain_walker">archive/T1_terrain_walker</a>).</sub>
</td>
<td align="center" width="50%">
<img src="archive/F5_walker_fpga/f5_walk_switch_s0_seed95150.gif" alt="F5 bit-exact integer FPGA walker vs float PyTorch in MuJoCo"><br>
<sub><b>F5 Bit-Exact FPGA Walker:</b> Vitis HLS integer walker (34.5 BRAM, 2 DSP) vs. float PyTorch in closed-loop MuJoCo (<a href="archive/F5_walker_fpga">archive/F5_walker_fpga</a>).</sub>
</td>
</tr>
<tr>
<td align="center" width="50%">
<img src="archive/LC5_terrain_walker_stack/figures/fig_outcomes.png" alt="LC5 full-stack outcomes over 3000 paired episodes"><br>
<sub><b>LC5 Full Stack (3,000 paired eps/arm):</b> all-spiking SNN v2 + S* reaches 80.8% success, tying the 81.8% MLP teacher walker (<a href="archive/LC5_terrain_walker_stack">archive/LC5_terrain_walker_stack</a>).</sub>
</td>
<td align="center" width="50%">
<img src="archive/F5_walker_fpga/fig_utilisation.png" alt="F4/F5 FPGA resource utilisation across Zynq-7020, ZU3EG, and Kria K26"><br>
<sub><b>Vivado Resource Utilisation (F4/F5):</b> Zynq-7020 fits nav+learning (92% BRAM) or tight inference; Kria KV260 fits full stack + learning with URAM headroom (<a href="archive/F5_walker_fpga/fullstack.md">fullstack.md</a>).</sub>
</td>
</tr>
</table>

---

## 1. Platform, SNN v2 Navigator & Plasticity Limits
- **Physics platform (`D1`–`D3`, `T1`):** Rigid-body Unitree Go2 in MuJoCo (`Go2NavEnv`, 32-ray LiDAR, static pillars, moving agents). Upgraded teacher from static A\* (`72%`) to a velocity-aware sampling-MPC teacher (`98%`).
- **SNN v2 (`R3`, `T2`, `P2`, `E1`):** Sigma-delta ON/OFF LiDAR events + direct input + membrane readout + on-policy DAgger lifted the spiking navigator from `54%` to **`80.9%`** (matching `81.3%` MLP), with sparse ALIF firing (`6.1–6.6%` L1, `2.6–3.3%` L2 per neuron-tick) and **`881 nJ/decision`** under memory-inclusive int8 accounting.
- **Classical plasticity audit (`M5`, `P1`, `P3`, `E2b`, `E4`, `E7`, `BL`, `AU`, `AV`):** Across sensor, body (`0/28` gains), and moving-world shifts, local synaptic plasticity (`R-STDP`, `e-prop`, meta-ES) failed to close the available adaptation headroom on strong `SNN v2`, and `R-STDP` destabilized locomotion gaits (`L4`, `L-B`). Homeostatic gates (`D30`, `D34`) acted as safe protective layers rather than general adapters. Avoidability testing (`AV`) traced remaining nominal collisions to a moving-obstacle imitation gap (`45%` student–teacher agreement near collisions).

## 2. Memristor-Device Emulation (`D-A`, `D-A2`, `L9b`, `L9c`, `R5`)
- **Learning under finite conductance levels (`D-A`, `D-A2`):** In NeuroSim-style memristive synapse models, 32-level devices kept `91%` of `e-prop`'s gain while 16-level dropped to `24%`. Adding an **accumulate-then-write** buffer rescued 16-level devices to **`95%`**, and a 50-decision cancel window cut writes by **`37%`** with no detectable accuracy loss.
- **Inference on noisy 16-level memristors (`L9b`, `L9c`):** Naive 16-level quantization of the flat spiking walker caused `69%` falls; device-aware fine-tuning dropped this to `7%` (`16%` noisy), and device-in-the-loop PPO cut noisy 16-level memristor falls to **`3.0%`**.

## 3. Reafferent Spiking Adaptation & Pre-Registered Controls (`RTMA-v2`, `V3.1`, `L-RTMA`, `X1`–`X3`)
- **Zero-weight-write adaptation:** Froze 100% of main policy weights and inferred faults from physical reafference mismatch via a 96-neuron bipolar ALIF (`{-1, 0, +1}`) estimator driving compensation pathways (`ReS-RMA-v2` `+15.5 pts` mean over 13 nav shifts; `INT8` equivalent to float within `±5 pts`).
- **Closing the loop (`V3.1`):** Feeding the adapter's own estimate back into the reafference comparator enabled gated integration past the `36–39°` open-loop ceiling (**`+15.2 pts`** on out-of-range `+60°` twists `oor6` without harming standard shifts), while Safety Monitor v2 (`AUROC 0.920` heuristic / `0.852` SNN) triggered safe stops that cut unfixable-fault collisions by **`11–12 pts`** (`CL-SNN-G` still loses `−3.8 pts` on `none`).
- **Pre-registered controls (`X1`, `X2`, `X3`, `I3`):**
  - `X1`: Re-baselined against locked `D34`; `ReS-RMA-v2` keeps clear wins on LiDAR yaw (`+21` to `+33 pts`) and moderate wins on latency (`≈ +12 pts`).
  - `X2` & `X3`: Training-free hand-crafted heuristics driving the **same** Pathway A/B compensators tie the spiking adapters (`+14.6` vs. `+15.5` in nav, TOST `±5`; `76.9%` of oracle gain in loco, though the loco heuristic harms `ice_0.15` by `+3.3 pts`). Credit therefore belongs primarily to the reafferent framework + compensators, with the spiking core matching the heuristic at low hardware cost.
  - `I3`: A dead leg (`≤ 35%` torque) cannot walk via torque boosting alone; cross-leg weight shifts prevent falls but leave the robot parked.

## 4. FPGA Synthesis Summary (Vivado / Vitis HLS 2026.1, `F1`–`F5`)

| Target Part | Stack Configuration | BRAM36 (%) | URAM (%) | DSP48 (%) | LUT (%) | Source / Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Zynq-7020** (`140 BRAM, 220 DSP, 53.2k LUT`) | `snn_infer` (Nav only, `F4`) | 94 (67.1%) | 0 | 25 (11.4%) | 7,148 (13.4%) | **Post-route @ 100 MHz** (`151 µs` cosim med) |
| **Zynq-7020** | `snn_system` (Nav + F2 Learning, `F4`) | 129 (92.1%) | 0 | 132 (60.0%) | 25,466 (47.9%) | **Post-route @ 100 MHz** (`WNS +0.320 ns`, `~1.1 ms`) |
| **Zynq-7020** | `walker_infer` + `loco_adapter` (`F5`) | 45 (32.1%) | 0 | 5 (2.3%) | 11,414 (21.5%) | **Post-route @ 100 MHz** (bit-exact with MuJoCo) |
| **Zynq-7020** | Full Inference Stack (`nav + walk + adapt`) | 139 (99.3%) | 0 | 30 (13.6%) | 18,562 (34.9%) | Sum of post-route (**no margin for AXI-DMA**) |
| **Kria KV260 (`K26`)** (`144 BRAM, 64 URAM, 1,248 DSP, 117.1k LUT`) | `snn_system` (Nav + F2 Learning, `F4`) | 63 (43.8%) | 8 (12.5%) | 138 (11.1%) | 25,000 (21.3%) | **Post-route @ 200 MHz** (`WNS +0.049 ns`) |
| **Kria KV260 (`K26`)** | Full Stack + F2 Learning (`F4` + `F5`) | 74 (51.4%) | 15 (23.4%) | 143 (11.5%) | 51,953 (44.4%) | `snn_system` post-route + `walker`/`adapter` **HLS** |

Full hardware tables and bit-exact verification logs: [`fpga/README.md`](fpga/README.md), [`archive/F4_narrow_types/README.md`](archive/F4_narrow_types/README.md), [`archive/F5_walker_fpga/fullstack.md`](archive/F5_walker_fpga/fullstack.md).

---

## Repository Layout

```text
src/nmc/                  Core library: envs, SNN/MLP/PopSAN/S* controllers, plasticity, memristor wrappers, FPGA golden models
scripts/                  Experiment runners, WSL/Isaac Lab launchers, statistical analysis, figure & video generators
fpga/hls/                 Bit-exact Vitis HLS C++ IP cores (snn_infer, plast_engine, walker_infer, loco_adapter) & Vivado runs
tests/                    Unit tests (fixed-point parity, plasticity, memristive rules, RTMA/V3.1 loops)
assets/                   Trained checkpoints, Unitree Go2 MuJoCo Menagerie XML, and parity vectors
archive/<milestone>/      Self-contained experiment folders (README, pre-registration, CSV/JSON metrics, figures, GIFs)
docs/thesis/              12-chapter Markdown thesis draft skeleton (through W2; Dec 4+)
docs/meeting_hatzilygeroudis/  Supervisor meeting brief, FPGA guide, custom animations, and 1080p journey video
docs/references/          Literature reviews (55+ papers) and dated sota_decisions.md log
docs/debug-log/           Dated engineering logs (symptom -> root cause -> fix)
media/                    Additional 1080p EN/EL full and short journey videos
proposal/                 Original LaTeX thesis proposal and PDF
```

## Setup

```powershell
# Windows CPU / MuJoCo environment (conda `nmc`, Python 3.11)
conda create -n nmc python=3.11 -y
conda run -n nmc python -m pip install -r requirements.txt
# Run tests
$env:PYTHONPATH = "src"
pytest -q
```

GPU locomotion training (`L1`–`L9`, `T1`) runs in WSL2 + Isaac Lab — see [`docs/debug-log/2026-07-21_isaac-lab-wsl-8gb-bringup.md`](docs/debug-log/2026-07-21_isaac-lab-wsl-8gb-bringup.md).  
FPGA C-simulation and synthesis (`F1`–`F5`) use `g++` (WSL2) and AMD Vitis HLS / Vivado **2026.1** (free licence, no board needed) — see [`fpga/README.md`](fpga/README.md).

## Current Status & Next Steps (December 2026)

- **Done:** Full-stack spiking control (`SNN v2` + `L9` / `T1 S*`, `LC5`), classical plasticity & Track 3 audits (`X1`–`X3`, `V3.1`, `I3`), memristor device emulation (`D-A`, `D-A2`, `L9c`), and real Vivado synthesis (`F3`–`F5`).
- **Done (15–17 Dec):** `I8` observable-velocity MPC (CONTINUE: mover velocity is recoverable from the 32-ray LiDAR), `I9` yaw wobble (cause found; no fix met the bar), `I10` SAIF power (event-driven `S*` 4.50× less energy/step than its dense twin, only with clock gating between steps), `I11` forecaster (10.4 % vs best heuristic, 15 % bar not met), plus `I11v2/v3`, `I7/I7v2`, `V3.2`, `P5`, `I3v2` (see each archive; `I3v2` walks further on a dead leg but falls more, 16 runs per cell).
- **Next Hardware Milestone (`M7'` / `M8`):** Physical board Hardware-in-the-Loop (Ethernet UDP ⇄ MuJoCo) and real rail/board power logging (Zynq-7020 borrow or AMD Kria KV260 + INA260/INA228).
