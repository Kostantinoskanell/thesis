# R5 — Does Themis Prodromakis's work connect meaningfully to the thesis? (2026-11-26)

**Scope.** A quick literature check, requested by the user. The question: is any work from
Prodromakis's group (memristors / RRAM; Southampton, then Edinburgh; ArC Instruments) worth
connecting to this thesis? A link counts only if it adds real value: an experiment we can run,
or a design choice it justifies. Name-dropping does not count.

## Verdict

**Two meaningful links, one useful framing, and the rest not relevant.**

| his work | link to us | value | action |
|---|---|---|---|
| **Volatile-memristor adaptive-threshold delta-modulation spike encoder.** Guo, Prodromakis, Wang et al., arXiv 2512.05701 (2025): HfTiOx device volatility sets an adaptive threshold for asynchronous delta-modulation events; 8-channel 130 nm IC + off-chip memristors. Earlier: Gupta … Prodromakis, TBioCAS 2018, TiOx volatile memristor encoding neural spikes at < 100 nW. | Our winning motion input (R3 S3) is a **fixed-threshold sigma-delta event encoder** on the LiDAR rays. Their encoder is the same scheme with a **self-adapting threshold** that decays like a volatile device. This is also what our planned per-ray homeostatic gate (S4) does in software. | **High.** It gives a concrete variant to test (adaptive-threshold sigma-delta per ray) that may help under sensor bias / miscalibration, our weakest case. It also gives a credible in-sensor hardware path for the encoder. | Add as an arm in S4 / E3 (adaptive-threshold sigma-delta vs fixed θ = 0.01), and cite as the hardware realisation. |
| **On-device plasticity with multi-state metal-oxide memristive synapses.** Serb, Bill, Khiat, Berdan, Legenstein, Prodromakis, *Nat Commun* 7, 12611 (2016); spike-based perceptron learning with TiO2−x memristors, Mostafa … Indiveri, Prodromakis, *Front. Neurosci.* 2015. | Our plasticity rules (e-prop, R-STDP, M10) assume ideal float or int8 weight updates. Memristive synapses have few conductance levels, nonlinear and asymmetric updates, and write noise. | **Medium.** A cheap **device-aware plasticity test** answers whether the e-prop gain could survive on emerging in-memory hardware. It strengthens the hardware chapter beyond the FPGA. | Optional experiment: quantise the plastic weights to N levels (8–64), with asymmetric nonlinear potentiation / depression and cycle-to-cycle noise; re-run the e-prop arm on the strongest R4 shift. |
| **RRAM compute-in-memory / edge classification** (ArC TWO demo, Edinburgh; 9T4R RRAM ACAM, Papandroulidakis et al.) | Our E1 energy analysis shows the SNN's energy is dominated by **weight fetches** from SRAM (layer-2 event-driven reads). In-memory compute targets exactly that cost. | **Framing only.** It belongs in the discussion: the next lever after sparsity is removing weight movement. We have no measured RRAM numbers, so there is no quantitative claim. | One discussion paragraph in the energy chapter, with no extra scenario unless measured per-MAC figures are adopted from a cited source. |
| ArC TWO instrument (FPGA-based 64-channel device tester), CMOS–memristor neural-recording front-ends, ACAM template matching for TinyML, low-voltage STDP device models | Device characterisation and biomedical sensing | **None** for a robot-navigation controller on an FPGA | — |

**Not attributed:** a 2025 *Science Advances* paper on memristive reservoir computing for
real-time robot control came up in the search, but its author list could not be confirmed as
his group, so it is not cited as his.

## Why this matters for the thesis story

* The thesis argues for **sparse, event-driven computation plus cheap online adaptation**
  (R3, P1, E1).
* His group's devices are a physical substrate for exactly two of our blocks:
  * **adaptive event encoding at the sensor** (volatile memristors);
  * **plastic synapses** (non-volatile multi-state memristors).
* So the FPGA prototype (M7′) can be framed as the digital stepping stone, with
  memristive in-sensor encoding and in-memory plastic synapses as the path forward. That
  framing is credible only once the device-aware plasticity test has been run.

## Sources

* arXiv 2512.05701, multi-channel auditory encoder with adaptive resolution using volatile memristors — https://arxiv.org/abs/2512.05701v1
* Gupta et al. 2018, TiOx volatile memristor spike encoding — https://eprints.soton.ac.uk/421127
* Mostafa et al. 2015, spike-based perceptron learning with TiO2−x memristors — https://eprints.soton.ac.uk/377545/1/fnins-09-00357.pdf
* Serb et al. 2016, *Nat Commun* 7, 12611 (cited via the survey https://arxiv.org/pdf/2004.14942)
* ArC TWO RRAM edge-classification demo — https://www.research.ed.ac.uk/en/publications/live-demonstration-hardwaresoftware-co-design-to-exploit-rram-pro/
* 9T4R RRAM ACAM — https://arxiv.org/pdf/2410.03414
* Profile — https://en.wikipedia.org/wiki/Themis_Prodromakis
