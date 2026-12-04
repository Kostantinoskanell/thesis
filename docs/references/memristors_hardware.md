# Memristors & Neuromorphic Hardware

## Foundational (in proposal)
- **Strukov et al. (2008)**, *Nature* — "The missing memristor found."
- **Biolek et al. (2009)** — SPICE memristor model with window function (our Eq. 6 reference).
- **Merolla et al. (2014)** TrueNorth; **Davies et al. (2018)** Loihi.

## Recent reviews (the hardware-bridge framing)
- **Shooshtari et al. (2025/2026)**, *Advanced Intelligent Systems* — "Review of
  Memristors for In-Memory Computing and SNNs." Our main framing citation for
  memristor↔crossbar↔STDP. https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.202500806
- **Brain-Inspired Computing Based on Large-Scale Memristor Crossbar Arrays (2026)**,
  *Adv. Functional Materials* — crossbar structures & history.
  https://advanced.onlinelibrary.wiley.com/doi/10.1002/adfm.202528309
- **Memristor Synapse — A Device-Level Critical Review** — STP/LTP/STDP/SRDP device
  properties; good for our "three memristive properties" table.
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12899887/

## Device non-idealities (grounds our stochasticity/noise modelling)
- **On-Chip Learning with Memristor-Based NNs: Accuracy & Efficiency Under Device
  Variations, Conductance Errors, and Input Noise (2024)**, arXiv:2408.14680 — directly
  supports our LFSR-noise / additive-weight-noise "stochasticity" property and the
  robustness sweep (H4). https://arxiv.org/abs/2408.14680

## Real-device option (characterization add-on — see D5 in sota_decisions.md)
Real memristors are purchasable and thesis-viable as a **complement** to the FPGA, not a
replacement. Off-the-shelf source (2026) is **Knowm**: discrete SDC devices (8 in 16-DIP,
16 in 32-DIP) and small crossbars up to 32×32 on 64-pin edge boards. Ceiling ~1024
synapses, stochastic, drift over cycling — too small/noisy to *be* the controller, but
ideal to **measure real STDP conductance-change curves, fit the synapse model, and load
the measured parameters into the FPGA update rule** ("R-STDP validated against real device
physics"). Gating resource: an SMU (Keithley 2400/2600) for controlled pulsing + readout —
check the ECE Patras electronics lab. Est. ~2–4 weeks incl. instrument time.
- Store: https://knowm.com/collections/all
- 8-Discrete 16-DIP: https://knowm.com/products/m-sdc-memristor-8-discrete-16-dip
- W+SDC crossbars: https://knowm.com/products/w-sdc-memristor-crossbars

## Honest-scope reminder
We are **memristor-inspired**, not device-level. These device papers justify *why* the
structural analogy is faithful (bounded, history-dependent, stochastic conductance) —
they are not claims that our FPGA reproduces device physics. Keep that line in the text.
(The D5 real-device add-on *grounds* the analogy with measured parameters; it does not
change the memristor-inspired framing of the compute substrate.)

## R6 sweep (2026-11-27) — on-chip learning under non-idealities (see `archive/R6_literature_2026-11-28/README.md` §4)
- **Demirag, Frenkel, Payvand & Indiveri (2021)**, arXiv 2108.01804 — e-prop training of a spiking
  RNN on simulated differential PCM crossbars. Naive writes fail, and accumulating updates before
  writing restores learning. *Why relevant:* the direct precedent for D-A and the standard fix for
  our harsh 8-level failure. https://arxiv.org/abs/2108.01804
- **Rasch, Carta, Fagbohungbe & Gokmen (2024)**, *Nat Commun* 15:7133,
  doi:10.1038/s41467-024-51221-z — fast, robust analog in-memory training (Tiki-taka family, AGAD)
  without a precisely programmed reference conductance. *Why relevant:* our W = Wr(2g−1) map
  assumes an exact reference; add a reference-offset sensitivity.
- **Song et al. (2024)**, *Science* 383:903–910, doi:10.1126/science.adi9405 — arbitrarily
  high-precision memristor programming by combining several devices per weight. *Why relevant:*
  multi-device weights as a precision fallback for few-level devices.
- **Renaudineau, …, Vianello, Bocquet, Portal & Querlioz (2026)**, arXiv 2601.09903 — on-chip
  forward-only learning on HfOx arrays (≤ 8,064 devices) with reset-only single-pulse updates,
  460× less energy than program-and-verify, stable for a month. *Why relevant:* write-verify
  must not be counted in an online learning loop. https://arxiv.org/abs/2601.09903
- **Read, Lee, Huang, Luo, Lu & Yu (2025, rev. 2026)**, arXiv 2505.02314 — NeuroSim V1.5. *Why
  relevant:* the current version of the simulator whose device conventions D-A follows.
  https://arxiv.org/abs/2505.02314
- **Shaban, Bezugam & Suri (2021)**, *Nat Commun* 12:4234, doi:10.1038/s41467-021-24427-8 — DEXAT
  double-exponential adaptive-threshold neuron realised with RRAM. *Why relevant:* a device
  path for ALIF/threshold state, if ThreshAdapt is the mechanism the thesis keeps.
- **Khan & Sabuj (2026)**, arXiv 2611.00119 (under review) — device-informed state-dependent STDP
  with asymmetry, variation, write noise and stuck-at sweeps (MNIST). *Why relevant (minor):*
  confirms our D-A non-ideality set is the standard one. https://arxiv.org/abs/2611.00119

**Prodromakis group (new, beyond R5)**
- **Tsiamis, Stathopoulos & Prodromakis (2025)**, arXiv 2512.09791 — a rapid-prototyping CMOS-RRAM
  integration strategy. *Why relevant:* the fabrication route behind in-sensor adaptive encoders
  and RRAM synapses. https://arxiv.org/abs/2512.09791

**Antonakopoulos group, Univ. of Patras (new, beyond 2004.03073)**
- **Petropoulos & Antonakopoulos (2025)**, IEEE TVLSI 33(8):2334–2338, arXiv 2510.08137 — scalable
  FPGA GEMM architecture, with a described extension to emulate analog IMC device noise. *Why
  relevant:* a local FPGA platform for device-noise emulation. https://arxiv.org/abs/2510.08137
- **Bougioukou & Antonakopoulos (2025)**, MOCAST 2025, arXiv 2511.04682 — deploying CNNs on multiple
  IMC units of their emulator. *Why relevant:* shows the emulator in use.
  https://arxiv.org/abs/2511.04682
- Venue confirmed for the already-cited **Bougioukou, Petropoulos, Toulgaridis, Chatzimichail &
  Antonakopoulos, arXiv 2510.08257**: IEEE I2MTC 2025, doi:10.1109/I2MTC62753.2025.11078997.
- Note: the IBM 64-core PCM chip (Le Gallo et al., Nat Electron 2023) is **not** co-authored by the
  Patras group (a search summary claimed so; checked, false).

## R7 sweep (2026-12-03) — device-aware training for deploying control policies (see `archive/R7_literature_2026-12-03/README.md` Q3)
- **Rasch, Mackin, Le Gallo, Chen et al. (2023)**, *Nat Commun* 14, doi:10.1038/s41467-023-40770-4,
  arXiv 2302.08469 — hardware-aware (noise-in-forward-pass) retraining brings many DNN types to
  float accuracy on analog in-memory hardware. *Why relevant:* the reference method behind L9b's
  device-aware fine-tuning of the walker.
- **Le Gallo, Lammie, Büchel et al. (2023)**, *APL Machine Learning* 1(4):041102,
  doi:10.1063/5.0168089, arXiv 2307.09357 — AIHWKit tutorial (device presets, drift, HWA training).
  *Why relevant:* an open tool to cross-check our hand-written D-A device model.
- **Li, Ferro, Lammie, Le Gallo, Boybat & Rajendran (2026)**, *Neuromorph. Comput. Eng.* 6:014011,
  doi:10.1088/2634-4386/ae405e, arXiv 2411.17367 — AHWA-LoRA: analog weights stay fixed, adaptation
  goes into small digital adapters (incl. RL fine-tuning). *Why relevant:* the "frozen device weights +
  digital plastic state" architecture our D-A and L9b results point to (R7 D34).
- **Kresse & Lampert (2025)**, arXiv 2511.07046 — QAT continuous-control policies at 2–3 bits on MuJoCo,
  synthesised to an Artix-7 (µs, µJ/action), more robust to input noise. *Why relevant:* suggests int4
  with QAT is viable (D29 fallback), relaxing the walker's "≥ 64 levels" constraint.
- **Wang, Borras, Klein & Fröning (2025)**, arXiv 2503.16183 — variance-aware noisy training: train on a
  schedule of noise levels when deployment noise drifts. *Why relevant:* next arm for the L9b noisy-L32
  case.
- **Feng, Zhou, Lyu, Zhang, Liu, Wong & Kang (2025)**, arXiv 2508.11940 — STE-style split: realistic
  (non-differentiable) noise forward, straight-through backward. *Why relevant:* the method citation
  for L9b's programming-in-forward + STE.
- **Yan, Hu & Shi (2023)**, arXiv 2401.05357 — U-SWIM: write-verify only a small, sensitivity-ranked
  fraction of weights. *Why relevant:* cheaper realistic programming for D-A.
- **Qin, Zheng, Yan, Wen, Hu & Shi (2026)**, VLSI-TSA 2026, arXiv 2603.03491 — small device variations
  cause rare catastrophic failures that average accuracy hides. *Why relevant:* report the worst-decile
  fall rate per device draw.
- **Lammie, Büchel, Vasilopoulos, Le Gallo & Sebastian (2025)**, *Nat Commun* 16,
  doi:10.1038/s41467-025-56595-2, arXiv 2411.07023 — measured adversarial robustness from PCM
  stochasticity. *Why relevant:* device noise is not only a cost (discussion).
- **Tyagi & Sahay (2024)**, arXiv 2407.08242 — Monte-Carlo (episode-end) RL updates on a passive RRAM
  crossbar for endurance. *Why relevant:* the "write rarely" principle, aligned with D26.
- **Rudge, Izzo, Fieback, Gebregiorgis, Hamdioui & Dold (2025)**, SPAICE 2024, arXiv 2509.02369 —
  memristor-accelerated guidance-and-control net under noise and drift. Re-training restores it. *Why
  relevant:* closest control-policy peer to D-A.
- (Already cited, full bibliographic data now confirmed.) Portner et al., *Nat Mach Intell*
  7(12):1939–1953 (2025), doi:10.1038/s42256-025-01149-w — they argue TD learning beats R-STDP for
  navigation, consistent with our R-STDP null.
