# E1 -- navigation-layer energy, model v2 (memory access + precision)

Frozen SNN firing rates re-measured on 24 closed-loop episodes (sensor dropout 0.20, as M6): encoder 6.06%, hidden-1 1.61%, hidden-2 1.47%, readout 0.78%; T=20.

## NeuroBench-style algorithm metrics (per decision)

| metric | Frozen MLP | Frozen SNN |
|---|---|---|
| parameters (weights) | 283,648 | 332,288 |
| footprint fp32 / int8 | 1108 KB / 277 KB | 1298 KB / 324 KB |
| dense ops | 283,648 MACs | 6,645,760 (T x synapses) |
| effective ops | 283,648 MACs | 139,140 ACs (SynOps) |
| activation sparsity | ReLU (not measured) | 98.51% |
| neuron-state updates | 0 | 21,760 |

## Break-even checks from the literature

* **Spikes per synapse per inference** (Dampfhoffer 2023 break-even ~0.15-1.38 vs a data-reusing ANN): SynOps / synapses = **0.419**.
* **SynOps / MACs** = 0.491 (the SNN performs about half as many synaptic operations as the MLP, not 10x fewer; the 10.4x in M6 comes from AC vs MAC pricing at fp32).
* **Per-tick spike rate** (Yan 2024: SNN needs ~5-7% or less vs a quantised ANN at T>=5): hidden layers fire 1.61% / 1.47% per tick -- well inside the favourable region; the cost is in T=20 and in per-tick neuron-state updates, not in spikes.

## Per-decision energy under each accounting scenario

| scenario | MLP compute | MLP memory | **MLP total** | SNN compute | SNN memory | **SNN total** | **MLP / SNN** |
|---|---|---|---|---|---|---|---|
| v1: fp32 arithmetic only (published M6) | 1321.7 | 0.0 | **1321.7** | 549.4 | 0.0 | **549.4** | **2.41x** (SNN cheaper) |
| fp32 + SRAM weights + state in SRAM | 1321.7 | 14815.5 | **16137.2** | 549.4 | 8215.4 | **8764.8** | **1.84x** (SNN cheaper) |
| fp32 + SRAM, SNN state in registers | 1321.7 | 14815.5 | **16137.2** | 549.4 | 7766.8 | **8316.2** | **1.94x** (SNN cheaper) |
| int8 weights/acts, int32 acc, int16 state, SRAM | 87.9 | 1948.8 | **2036.7** | 89.8 | 1237.6 | **1327.4** | **1.53x** (SNN cheaper) |
| int8, SNN state in registers | 87.9 | 1948.8 | **2036.7** | 89.8 | 1020.0 | **1109.8** | **1.84x** (SNN cheaper) |
| int8 + SNN accumulators read/written per SynOp | 87.9 | 1948.8 | **2036.7** | 89.8 | 2629.0 | **2718.8** | **0.75x** (MLP cheaper) |
| int8, weights streamed from DRAM (worst case) | 87.9 | 45554.8 | **45642.7** | 89.8 | 22480.0 | **22569.8** | **2.02x** (SNN cheaper) |

## Sensitivity to the number of timesteps T (int8 scenarios, rates held fixed)

Holding per-tick rates fixed while shrinking T is optimistic (fewer ticks usually need higher rates); this shows where the break-even lies, not a measured result.

| T | SNN total, state in SRAM (nJ) | MLP / SNN | SNN total, state in registers (nJ) | MLP / SNN |
|---|---|---|---|---|
| 1 | 66.4 | 30.65x | 55.6 | 36.65x |
| 2 | 132.8 | 15.34x | 111.1 | 18.34x |
| 4 | 265.5 | 7.67x | 222.0 | 9.17x |
| 5 | 331.9 | 6.14x | 277.5 | 7.34x |
| 8 | 531.0 | 3.84x | 444.0 | 4.59x |
| 10 | 663.7 | 3.07x | 554.9 | 3.67x |
| 20 | 1327.4 | 1.53x | 1109.8 | 1.84x |

## Reading

* The published M6 figure (2.4x, fp32 arithmetic only) is the first row. Every row below it is a more complete accounting.
* Precision matters more than spiking: an int8 MAC (0.23 pJ) is cheaper than the fp32 accumulate (0.9 pJ) the SNN was charged in M6, so the fair comparison is int8 MLP vs int8 SNN, not fp32 MLP vs fp32-priced SNN.
* The SNN's dominant cost is the per-tick neuron-state traffic (21,760 ALIF updates per decision, two state variables each). Keeping the state in registers (FPGA flip-flops, ASIC latches) is the single biggest lever, followed by T.
* These are analytical 45 nm estimates. They are not hardware measurements; the FPGA chapter is where a measured number should replace them.