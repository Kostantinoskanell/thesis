# E1c -- SNN vs its QNN twin (Yan et al., TCAD 2026)

Source: Z. Yan, Z. Bai, K. Tang, W.-F. Wong, *Reconsidering the Energy Efficiency of Spiking Neural Networks Inference from Analytical Perspectives*, arXiv:2409.08290 v6 (4 Aug 2026), accepted IEEE TCAD. Used: Theorem 1 (twin activation bits B = ceil(log2(T+1)), same weight precision), Eqs. 2-3 and 5-8 (per-output-neuron compute and data movement, cheaper of sparse/dense transfer), Sec. IV-A / Fig. 3 constants (22 nm: E_ACC = E_CMP = E_SUB = 0.05448 pJ; sparse move 3.0 pJ/bit/hop, dense move 0.25 pJ/bit/hop, k_hop = 1), headline: T = 5, 4-bit weights, N_src = 4096, QNN sparsity gamma = 0.8 -> SNN must stay below ~5.7% spike rate; Sec. V-E sensitivity (3.4-10.8% for +/-50% move energy, 5.4-6.1% for weight energy).

Pure arithmetic (`scripts/energy_v2_qnn.py`, model in `src/nmc/eval/energy_v2.py`); rates from `rates.json` (frozen T=20 SNN, 24 closed-loop episodes). No simulation was run.

## Model of the twin (our assumptions)

* Twin = same layer shapes as our int8 MLP (37-512-512-4, + 512-weight value head; 283,648 weights), int8 weights, B-bit hidden activations; input layer fed int8 sensor values (the SNN's encoder also sees raw values); heads output int8. A strict *structural* twin of the SNN (73-512-512-64, 332,288 weights, B-bit encoded input, no LayerNorm) is also shown.
* B-bit x 8-bit multiply: an array multiplier has (B-1) rows of 8-bit adders; E_MUL = 0.2 pJ x (B-1)/7 (Horowitz int8 MUL = 0.2 pJ). B = 1 -> the multiply is an AND that selects the weight, so the MAC is just the accumulate. Accumulate at int32 (0.1 pJ), as every int8 row of E1 (an int24 register would do; conservative for the twin). Alternatives (E ~ B/8, or no saving at all) are in the sensitivity table.
* Requantisation to B bits: 1 int16 MUL + 2 int16 ADD per hidden neuron; LayerNorm at int16, as `mlp_energy`.
* Memory: int8 weights (+ biases) from one SRAM sized to the model, one fetch per used MAC (same as the int8 MLP row); activations written + read once at 8 KB SRAM cost **at their own bit-width** (B bits packed).
* gamma = activation sparsity the twin exploits by zero-skipping (MACs and weight fetches x (1 - gamma) in layers >= 1). gamma = 0 = dense, as our int8 MLP row. Yan fix gamma = 0.8. **Our MLP's ReLU sparsity has not been measured** (the MLP is Linear -> LayerNorm -> ReLU, `src/nmc/controllers/mlp.py`; a centred LayerNorm output gives roughly 50% zeros as a prior), so gamma is a sweep, not a fact.
* Consistency check: twin with B = 8 and no multiplier saving = 2037.6 nJ vs int8 MLP row 2036.7 nJ (difference = requantisation ops only).
* SNN: unchanged `snn_energy` int8 scenarios (int32 accumulate, ALIF int16 state in SRAM or in registers, weight fetched per SynOp; spike traffic itself is not charged, which favours the SNN slightly).

## 1. Energy per decision (nJ)

SNN rates are held at the measured T=20 **per-tick** rates (synapse-weighted presynaptic rate 2.09%) for every T. This is **optimistic for small T**: a network with fewer ticks usually needs higher rates. The *spike-count-conserving* column instead keeps the measured 0.419 spikes per synapse per decision (rate = 0.419/T, a pessimistic-ish bound). Ratio = twin / SNN, > 1 means the SNN is cheaper.

| T | B | int8 MLP | QNN twin (MLP shape) | QNN twin (SNN shape) | SNN, state SRAM (rates held, optimistic) | ratio | SNN, state regs (rates held, optimistic) | ratio | SNN, state SRAM, spike count conserved | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 2037 | 1979 | 2483 | 66 | 29.78x | 56 | 35.62x | 1049 | 1.89x |
| 2 | 2 | 2037 | 1987 | 2493 | 133 | 14.96x | 111 | 17.90x | 1063 | 1.87x |
| 5 | 3 | 2037 | 1996 | 2503 | 332 | 6.01x | 278 | 7.19x | 1107 | 1.80x |
| 10 | 4 | 2037 | 2004 | 2513 | 664 | 3.02x | 555 | 3.61x | 1181 | 1.70x |
| 20 | 5 | 2037 | 2012 | 2523 | 1327 | 1.52x | 1110 | 1.81x | 1327 | 1.52x |

Twin memory share at T=20: 96.7% (weight fetches from a 278 KB SRAM at 6.82 pJ per int8 weight). Cutting activations to B bits therefore saves almost nothing in this memory model: the twin is only 2.8% (T=1) to 1.2% (T=20) cheaper than the int8 MLP.

## 2. Break-even spike rate (SNN == QNN twin, MLP shape)

Uniform presynaptic rate s (encoder and hidden layers alike), solved exactly (SNN energy is affine in s). Compare with the measured synapse-weighted rate 2.09% (neuron-averaged rate over all layers: 1.49%). 'n/a' = state updates alone already exceed the twin.

| T | B | s* SRAM, gamma 0 | s* regs, gamma 0 | s* SRAM, gamma 0.5 | s* regs, gamma 0.5 | s* SRAM, gamma 0.8 | s* regs, gamma 0.8 | measured T=20 rate held | spike-count-conserving rate | measured rate of a net trained at this T |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 79.55% | 80.00% | 42.45% | 42.89% | 20.18% | 20.62% | 2.09% | 41.87% | -- (no net trained) |
| 2 | 2 | 39.65% | 40.09% | 21.02% | 21.46% | 9.84% | 10.28% | 2.09% | 20.94% | -- (no net trained) |
| 5 | 3 | 15.57% | 16.01% | 8.09% | 8.53% | 3.60% | 4.04% | 2.09% | 8.37% | _PLACEHOLDER -- not measured_ (M13 `assets/snn_tsweep/snn_T5_seed*.pt` exist; needs closed-loop rollouts) |
| 10 | 4 | 7.52% | 7.96% | 3.77% | 4.21% | 1.51% | 1.95% | 2.09% | 4.19% | _PLACEHOLDER -- not measured_ (M13 `assets/snn_tsweep/snn_T10_seed*.pt` exist; needs closed-loop rollouts) |
| 20 | 5 | 3.48% | 3.92% | 1.60% | 2.04% | 0.46% | 0.90% | 2.09% | 2.09% | **2.09%** (measured) |

* **T = 20 (the measured network):** 2.09% vs s* = 3.48% (SRAM) / 3.92% (registers) against a dense twin -> the SNN wins (1.52x / 1.81x). Against a zero-skipping twin it flips: s* = 1.60% / 2.04% at gamma 0.5 and 0.46% / 0.90% at gamma 0.8 (SRAM / registers). The measured T=20 SNN ties with its twin at gamma = 0.37 (state SRAM) / 0.48 (registers): if the int8 MLP's ReLU outputs are sparser than that AND the hardware skips zeros, the twin wins.
* **Small T:** with rates held, the SNN beats the dense twin by a wide margin (s* = 15.57% at T=5, 79.55% at T=1). Under spike-count conservation the SNN still wins vs the dense twin at every T (T x s* ~ 0.78-0.70 spikes/synapse vs 0.419 used), but loses to a gamma = 0.8 twin at every T (T x s* ~ 0.18 at T=5).
* In this memory model the break-even is set by weight fetches: the SNN fetches a weight per SynOp (T x s per synapse), the twin per non-zero activation (1 - gamma per synapse). So s* ~ (1 - gamma)/T minus the neuron-state overhead.

### Multiplier-pricing sensitivity (T = 5, gamma = 0, state in SRAM)

| B x 8 MUL model | E_MUL (pJ) | twin (nJ) | s* |
|---|---|---|---|
| adder_rows | 0.057 | 1995.8 | 15.57% |
| partial_products | 0.075 | 2000.5 | 15.61% |
| int8 | 0.200 | 2033.6 | 15.88% |

The multiplier model is irrelevant at this scale (compute is 2.6% of the twin at T=5).

## 3. Yan-style break-even at T = 5 and why ours differs

We re-implemented Yan's per-output-neuron model (`yan_neuron_energy`, Eqs. 2-3, 5-8; IF neuron, membrane read+write per tick, weight per spike per tick, no temporal reuse, cheaper of sparse/dense transfer). E_MAC(B x 4) and E_weight are not printed in the text (Fig. 4 / memory compiler), so E_MAC is set to 2 E_ACC (their study: <= 0.05 pp effect) and **E_weight is calibrated** to reproduce 5.7%.

| setting | break-even s* at T = 5 |
|---|---|
| Yan headline (paper) | 5.7% |
| our re-implementation, N_src 4096, 4-bit w, gamma 0.8, E_weight calibrated = 0.139 pJ | 5.70% |
| ... sparse move 1.5 / 4.5 pJ/bit (+/-50%, paper: 3.4-10.8%) | 3.88% - 10.75% (dense move scaled too: 5.48% - 6.32%) |
| ... E_weight +/-50% (paper: 5.4-6.1%) | 5.38% - 6.00% |
| ... gamma 0 (dense twin) | 6.25% |
| Yan model, our weight fetch (7.33 pJ per int8 weight from a 324 KB SRAM), N_src 512, gamma 0 | 15.50% |
| ... same, gamma 0.8 | 6.06% |
| ... same, gamma 0, no NoC (spikes/activations at our 8 KB SRAM cost, 0.156 pJ/bit) | 20.59% |
| **our model** (ALIF, state SRAM, gamma 0 / 0.5 / 0.8) | **15.57% / 8.09% / 3.60%** |

**Why the numbers differ.** In Yan's 'typical neuromorphic' setting the dominant cost is inter-core movement *per bit*: a sparse spike event costs 3.0 pJ/bit/hop (Loihi-normalised address-event routing) while the twin's B-bit activations go over a dense circuit-switched NoC at 0.25 pJ/bit; weights sit in small local SRAMs (calibrated ~0.14 pJ per 4-bit weight). The SNN pays T x s x 3.0 pJ per input, the twin B x 0.25 pJ, so s* ~ (B x 0.25 + E_w) / (T x (3.0 + E_w)) = ~5.7% at T = 5, nearly independent of gamma because the twin's dense transfer mode is already cheap. Our model is a single-chip accelerator with no NoC: spikes and activations are cheap, and every weight fetch from a ~300 KB SRAM costs ~7 pJ, for both networks. Then the comparison is weight fetches per synapse, T x s (SNN) vs 1 - gamma (twin), which gives s* ~ (1 - gamma)/T. Feeding our weight-fetch energy into Yan's own equations moves their T = 5 break-even to 15.5% (gamma 0), next to our 15.6%. The close agreement is partly a cancellation: removing Yan's NoC term as well raises it to 20.6%, and our ALIF state traffic (2 int16 variables read + written every tick, amortised over a fan-in of 73-512 instead of 4096) pulls it back down. With a gamma = 0.8 twin both models put the break-even in the few-percent range (6.1% Yan-style vs our 3.6%). Our re-implementation reproduces Yan's E_weight sensitivity and the upper end of their move-energy sensitivity; the lower end (3.9% vs their 3.4%) differs, presumably through constants we could not read (Fig. 4 E_MAC, membrane access energy).

## Placeholders (to fill after simulation)

* Closed-loop firing rates of the M13 networks retrained at T = 5 and T = 10 (`assets/snn_tsweep/snn_T{5,10}_seed{0,1,2}.pt`) are **not measured yet**. Save them as `archive/E1_energy_v2/rates_T5.json` / `rates_T10.json` (same format as `rates.json`) and re-run this script; the last column of section 2 fills in.
* The int8 MLP's ReLU activation sparsity (the twin's gamma) is not measured; it decides whether the SNN wins at T = 20.
