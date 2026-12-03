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

## R7 sweep (2026-12-03) — on-chip learning engines, toolflow, power (see `archive/R7_literature_2026-12-03/README.md` Q5)
- **Jin, Ma, Zhang & Qiu (2026)**, arXiv 2610.17463 — FPGA SNN with forward-only training and inference
  on the same chip. It resolves port-conflict and read-after-write hazards between learning and
  inference. *Why relevant:* our plasticity engine's hazard class. Update once per decision from a
  shadow copy (R7 D35).
- **Sekertzis & Dimitrakopoulos (2026)**, DATE 2027 (accepted), arXiv 2611.32288 — hybrid BRAM/LUT
  bit-level weight storage, over 26 % less BRAM. *Why relevant:* a way to fit D29's shadow-register
  e-prop (102 % BRAM) on a 7020.
- **Sekertzis & Dimitrakopoulos (2026)**, arXiv 2606.20675 — VQ4SNN: vector-quantised weight sharing for
  FPGA SNNs. *Why relevant:* second memory-reduction route, and a Greek FPGA-SNN group.
- **Pedersen, Abreu, Jobst, Lenz, Fra et al. (2024)**, *Nat Commun* 15:8122,
  doi:10.1038/s41467-024-52259-9, arXiv 2311.14641 — Neuromorphic Intermediate Representation (NIR).
  *Why relevant:* standard format for the single golden artefact (D28/D29).
- **Rontionov, Ayala Le Brun, Beladel, Thomas, Frenkel & Pedersen (2026)**, arXiv 2612.04296 — NIR2FPGA:
  NIR graph → streaming FPGA accelerator on a **PYNQ-Z2**, with primitive-level quantisation
  verification. *Why relevant:* an independent inference baseline and verification oracle on our
  candidate board (check ALIF/recurrence support).
- **Al Hafiz, Ravichandran, Lansner, Herman & Podobas (2025)**, arXiv 2506.18530 — BCPNN on-line
  learning + inference in Vitis HLS on Zynq UltraScale+, compared with the on-board ARM. *Why relevant:*
  an HLS on-line-learning engine on our board family, and the "vs on-chip ARM" baseline.
- **Xia, Zhao, Wang, Goodenough, Abhayaratne, Panagiotou, Song & Deng (2026)**, arXiv 2606.06159 —
  ITP-STDP: power-of-two (shift-only) STDP engine with a mean-field drift analysis. *Why relevant:*
  shift-only plasticity arithmetic and a no-drift argument for fixed-point state.
- **Gautam, Date, Kulkarni, Patton & Potok (2025)**, arXiv 2506.14138 — NeuroCoreX: open-source VHDL
  LIF + STDP emulator. *Why relevant:* open reference for an on-chip learning loop.
- **Pachideh, Nitzsche, Neher, Krausse, Weigelt, Knobloch, Pazmino Betancourt & Becker (2026)**, Brain
  Informatics 2025 (accepted), arXiv 2604.03432 — YANA: event-driven FPGA SNN, run time near-linear in
  sparsity. *Why relevant:* the sparsity-scaling measurement to replicate for SNN v2.
- (Cross-listed from memristors_hardware.md) Kresse & Lampert 2025, arXiv 2511.07046 — QAT policies
  synthesised to an Artix-7 at µs/µJ per action.

## F2 sweep (2026-12-03): on-chip plasticity engines, e-prop hardware, stochastic rounding — see `archive/F2_plasticity_engine/README.md` §8
All entries checked against the arXiv abstract pages on 2026-12-03.
- **FireFly-P — Li T., Li J. et al. (2026)**, arXiv 2601.21222, accepted at ISCAS 2026 — offline-optimised
  plasticity rule + dual-engine FPGA (forward engine + plasticity engine), Cmod A7-35T, ~10k LUT,
  0.713 W, ~8 µs inference + update; UR5e reaching task. *Why relevant:* the same forward/plasticity
  split as our F2 `snn_core` + `plast_engine`; its decay term plays the role of our elastic anchor.
  https://arxiv.org/abs/2601.21222
- **ReckOn — Frenkel & Indiveri (2022)**, ISSCC 2022, arXiv 2208.09759 — 28 nm spiking RNN processor with
  a modified e-prop whose memory scales with neurons, not synapses (open Verilog on GitHub).
  *Why relevant:* the reference e-prop silicon; our rank-1 SNN v2 e-prop reaches the same
  "no per-synapse eligibility" property for a feed-forward ALIF net. https://arxiv.org/abs/2208.09759
- **Linares-Barranco, Prono, Lengenstein, Indiveri & Frenkel (2024)**, arXiv 2405.12849 (ICECS 2024) —
  ReckOn ported to a Zynq UltraScale+ MPSoC (Pynq-ZU) with a Python framework, online-adaptive robot
  arm control, up to 3.8 M events/s. *Why relevant:* the closest published "e-prop on a Zynq board
  in a control loop", on the board class D28 prefers. https://arxiv.org/abs/2405.12849
- **Barocci, Fra, Macii & Urgese (2026)**, arXiv 2605.12217 (ECML-PKDD 2024 workshop, LNCS 2026) —
  heterogeneous SoC: ReckOn + X-HEEP RISC-V + Zynq UltraScale ARM, online learning validated
  against the taped-out chip. *Why relevant:* PS/PL partitioning of an on-chip-learning SNN on Zynq,
  like our PS (critic, third factor) / PL (forward + engine) split. https://arxiv.org/abs/2605.12217
- **Spiker-LL (2026)**, arXiv 2605.18003 (already listed above) — picks the STSF local rule over e-prop
  explicitly to avoid per-synapse eligibility traces. *Why relevant:* our rank-1 factorisation removes
  that objection for SNN v2's plastic layers. https://arxiv.org/abs/2605.18003
- **Mirsadeghi, Mirbagheri & Kheradpisheh (2026)**, arXiv 2604.23218 — multiplication-free spike-time
  learning rule implemented on an Artix-7 for on-chip SNN training (no resource figures in the
  abstract). *Why relevant:* the multiplier-free direction for the update datapath (our SR lane still
  uses 2 DSP48E1 per lane). https://arxiv.org/abs/2604.23218
- **Fan & Levy (2025)**, arXiv 2507.07284 — open-source SNN accelerator + PyTorch compiler on a low-end
  Artix-7 at 100 MHz, ~0.52 ms per MNIST image. *Why relevant:* recent low-end-FPGA design point and
  open toolflow for the related-work table. https://arxiv.org/abs/2507.07284
- **Hopkins, Mikaitis, Lester & Furber (2020)**, Phil. Trans. R. Soc. A (doi 10.1098/rsta.2019.0052),
  arXiv 1904.11263 — stochastic rounding makes reduced-precision fixed-point neural ODE solvers
  (incl. Izhikevich) accurate; SpiNNaker-2 context. *Why relevant:* the numerical argument behind
  our SR write-back and FeNN's SR state. https://arxiv.org/abs/1904.11263
- **Gupta, Agrawal, Gopalakrishnan & Narayanan (2015)**, ICML 2015, arXiv 1502.02551 — training with
  16-bit fixed point works only with stochastic rounding; FPGA prototype. *Why relevant:* the classic
  result that sub-LSB updates need SR (our int8 e-prop freezes with round-to-nearest, F1 §4.2).
  https://arxiv.org/abs/1502.02551
- **Marsaglia (2003)**, "Xorshift RNGs", J. Statistical Software 8(14), doi 10.18637/jss.v008.i14 —
  the xorshift32 (13, 17, 5) generator used per lane in `plast_engine.cpp` / `sr_lane.sv`.
  *Why relevant:* the multiplier-free random source of the SR write-back.
