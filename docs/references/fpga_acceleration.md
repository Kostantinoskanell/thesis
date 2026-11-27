# FPGA SNN Acceleration & On-Chip Learning

## Surveys (start here — map the design space)
- **SNNs on FPGA: methodologies and recent advancements (2025)**, *Neural Networks*
  vol. 186 — the current survey of FPGA SNN methods. https://doi.org/10.1016/j.neunet.2025.107256
- **A Survey of SNN Accelerator on FPGA (2023)**, arXiv:2307.03910 — taxonomy of
  architectures, incl. resource multiplexing (our time-multiplexed PE design).
  https://arxiv.org/abs/2307.03910
- **A Quarter Century of Neuromorphic Architectures on FPGAs — Overview (2025)**,
  arXiv:2502.20415. https://arxiv.org/abs/2502.20415

## On-chip / local learning accelerators (our M7–M8 target)
- **Spiker-LL (2026)**, arXiv:2605.18003 — energy-efficient FPGA accelerator with
  *adaptive local learning* (extends the open-source Spiker+ inference core). Closest
  open architecture to what we build; check their local-learning datapath.
- **FireFly-P (2026)**, arXiv:2601.21222 — **FPGA-accelerated SNN plasticity for adaptive
  control** — the most direct comparison point for H3. Concrete numbers to beat/cite:
  **8 µs end-to-end latency (inference + plasticity update), 0.713 W, ~10K LUTs** on a
  tiny Cmod A7-35T. Uses a forward engine + a plasticity engine (same split we scoped);
  their plasticity rule is meta-learned offline via Evolutionary Strategy then run online.
  Use their latency/power/LUT figures as the H3 baseline our R-STDP datapath is measured
  against. https://arxiv.org/abs/2601.21222
- **Low-cost FPGA spiking ELM with on-chip R-STDP (2021)** — proves on-chip R-STDP on
  modest FPGA resources; a resource-budget reference point.
  https://www.researchgate.net/publication/355102502
  https://arxiv.org/abs/2605.18003
- **Neil & Liu (2014)**, Minitaur — FPGA SNN with on-chip STDP + resource multiplexing.
  (In proposal.)
- **Energy-Aware FPGA Implementation of SNN with LIF Neurons (2024)**, arXiv:2411.01628.
  https://arxiv.org/abs/2411.01628

## Context
- Loihi (Davies 2018, in proposal) supports reward-modulated STDP on-chip but is
  proprietary — this is exactly the gap an **open FPGA** R-STDP/e-prop accelerator fills.

## R6 sweep (2026-11-27) — see `archive/R6_literature_2026-11-28/README.md` §6
- **FireFly — Li J., Shen, Zhao, Zhang & Zeng (2023)**, IEEE TVLSI (doi 10.1109/TVLSI.2023.3279349),
  arXiv 2301.01905 — SNN accelerator that maps synaptic ops onto UltraScale DSP48E2. 5.53 TOP/s at
  300 MHz. *Why relevant:* the base of FireFly-P (our H3 comparator). Its DSP tricks need
  UltraScale+, not Zynq-7000. https://arxiv.org/abs/2301.01905
- **FireFly v2 — same authors (2023)**, arXiv 2309.16158 — spatiotemporal systolic engine at
  500–600 MHz, supports non-spike ops. *Why relevant:* the same family, for the related-work table.
  https://arxiv.org/abs/2309.16158
- **FireFly-S — Li T., Li J., Shen, Zhao, Zhang & Zeng (2024, v3 2026)**, arXiv 2408.15578 — dual-side
  (weight + spike) sparsity, 4-bit weights, on a Kria KV260. *Why relevant:* sparsity-exploiting
  design on the board class we recommend (D28 draft). https://arxiv.org/abs/2408.15578
- **Spiker+ — Carpegna, Savino & Di Carlo (2025)**, IEEE TETC 13(3):784–798, arXiv 2401.01141 —
  Python-to-VHDL SNN accelerator generator for edge FPGAs. *Why relevant:* the inference core that
  Spiker-LL (already cited, PYNQ-Z2) extends. https://arxiv.org/abs/2401.01141
- **Dillon (2026)**, arXiv 2606.10008 — SNN inference via hls4ml (clock-driven HLS, ap_fixed),
  ~34 µs latency. *Why relevant:* an existing HLS flow to cross-check our HLS core against.
  https://arxiv.org/abs/2606.10008
- **Aizaz, Knight & Nowotny (2025)**, NICE 2025, arXiv 2506.11760 — FeNN RISC-V vector processor for
  SNNs with stochastic rounding + saturation. *Why relevant:* low-precision plasticity/threshold
  updates (η = 2⁻¹⁰) underflow in int8 without stochastic rounding or wider state.
  https://arxiv.org/abs/2506.11760
- **Ansari & Wielgosz (2026)**, arXiv 2608.00595 — time-multiplexed SNN with pipelined readout on
  Artix-7 XC7A200T: 82 µs/image, 0.336 W (Vivado estimate). *Why relevant:* a recent
  time-multiplexed design point, power estimated (not measured).
  https://arxiv.org/abs/2608.00595
- **Lee, Chakraborty, Alam & Park (2026)**, ICONS 2026 pp. 124–127, arXiv 2604.22179 — event-driven
  SNN deployment on a low-cost FPGA from one exported artefact, bit-exact vs software on 10k
  images. *Why relevant:* the golden-model / single-artefact workflow we plan for F1.
  https://arxiv.org/abs/2604.22179
- **Harmeling, De Geeter & Drion (2026)**, arXiv 2605.10679 — FPGA spiking recurrent cells with
  piecewise fixed-point approximations of exp/tanh. *Why relevant:* fixed-point tricks for the ALIF
  decay and adaptation terms. https://arxiv.org/abs/2605.10679
