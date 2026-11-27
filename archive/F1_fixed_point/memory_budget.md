# F1 -- on-chip memory budget (BRAM36 / URAM tiles; 16 parallel lanes for the big arrays)

`banked` = real BRAM36 count with the best aspect ratio (lanes as separate banks or packed side by side in one word); `ideal` = bits / 36,864 (perfect packing). Per-neuron state is conservatively counted as BRAM. URAM boards: the big arrays go to UltraRAM (4K x 72, lanes packed in the word) largest first while URAM lasts, everything else to BRAM.


## int4 weights

| scenario | Mbit | BRAM36 ideal | BRAM36 banked | Zynq-7010 (Arty Z7-10) | Zynq-7020 (PYNQ-Z2, Arty Z7-20) | ZU3EG (Ultra96-V2) | ZU5EG (Pynq-ZU) | K26 / ZU5EV-class (Kria KV260) |
|---|---|---|---|---|---|---|---|---|
| A frozen inference | 1.42 | 39 | 46 | fits (77 %) | fits (33 %) | fits (21 %) | fits (7/144 BRAM + 5/64 URAM) | fits (7/144 BRAM + 5/64 URAM) |
| A+B inference + ThreshAdapt | 1.50 | 41 | 49 | fits (82 %) | fits (35 %) | fits (23 %) | fits (10/144 BRAM + 5/64 URAM) | fits (10/144 BRAM + 5/64 URAM) |
| A+B+S + e-prop rank-1, stochastic rounding (no shadow) | 1.82 | 49 | 59 | fits (98 %) | fits (42 %) | fits (27 %) | fits (13/144 BRAM + 6/64 URAM) | fits (13/144 BRAM + 6/64 URAM) |
| A+B+C + e-prop rank-1, 16-guard-bit shadow | 2.94 | 80 | 94 | NO (157 %) | fits (67 %) | fits (44 %) | fits (13/144 BRAM + 11/64 URAM) | fits (13/144 BRAM + 11/64 URAM) |
| A+B+C+D + per-synapse eligibility (plastic layers) | 3.83 | 104 | 122 | NO (203 %) | fits (87 %) | fits (56 %) | fits (13/144 BRAM + 15/64 URAM) | fits (13/144 BRAM + 15/64 URAM) |
| A..E all 318k synapses plastic + eligibility | 14.32 | 388 | 414 | NO (690 %) | NO (296 %) | NO (192 %) | fits (13/144 BRAM + 55/64 URAM) | fits (13/144 BRAM + 55/64 URAM) |

## int6 weights

| scenario | Mbit | BRAM36 ideal | BRAM36 banked | Zynq-7010 (Arty Z7-10) | Zynq-7020 (PYNQ-Z2, Arty Z7-20) | ZU3EG (Ultra96-V2) | ZU5EG (Pynq-ZU) | K26 / ZU5EV-class (Kria KV260) |
|---|---|---|---|---|---|---|---|---|
| A frozen inference | 2.06 | 56 | 62 | NO (103 %) | fits (44 %) | fits (29 %) | fits (7/144 BRAM + 10/64 URAM) | fits (7/144 BRAM + 10/64 URAM) |
| A+B inference + ThreshAdapt | 2.14 | 58 | 65 | NO (108 %) | fits (46 %) | fits (30 %) | fits (10/144 BRAM + 10/64 URAM) | fits (10/144 BRAM + 10/64 URAM) |
| A+B+S + e-prop rank-1, stochastic rounding (no shadow) | 2.57 | 70 | 79 | NO (132 %) | fits (56 %) | fits (37 %) | fits (13/144 BRAM + 12/64 URAM) | fits (13/144 BRAM + 12/64 URAM) |
| A+B+C + e-prop rank-1, 16-guard-bit shadow | 3.80 | 103 | 114 | NO (190 %) | fits (81 %) | fits (53 %) | fits (13/144 BRAM + 17/64 URAM) | fits (13/144 BRAM + 17/64 URAM) |
| A+B+C+D + per-synapse eligibility (plastic layers) | 4.69 | 127 | 142 | NO (237 %) | NO (101 %) | fits (66 %) | fits (13/144 BRAM + 21/64 URAM) | fits (13/144 BRAM + 21/64 URAM) |
| A..E all 318k synapses plastic + eligibility | 16.23 | 440 | 462 | NO (770 %) | NO (330 %) | NO (214 %) | fits (24/144 BRAM + 63/64 URAM) | fits (24/144 BRAM + 63/64 URAM) |

## int8 weights

| scenario | Mbit | BRAM36 ideal | BRAM36 banked | Zynq-7010 (Arty Z7-10) | Zynq-7020 (PYNQ-Z2, Arty Z7-20) | ZU3EG (Ultra96-V2) | ZU5EG (Pynq-ZU) | K26 / ZU5EV-class (Kria KV260) |
|---|---|---|---|---|---|---|---|---|
| A frozen inference | 2.69 | 73 | 81 | NO (135 %) | fits (58 %) | fits (38 %) | fits (7/144 BRAM + 10/64 URAM) | fits (7/144 BRAM + 10/64 URAM) |
| A+B inference + ThreshAdapt | 2.77 | 75 | 84 | NO (140 %) | fits (60 %) | fits (39 %) | fits (10/144 BRAM + 10/64 URAM) | fits (10/144 BRAM + 10/64 URAM) |
| A+B+S + e-prop rank-1, stochastic rounding (no shadow) | 3.32 | 90 | 101 | NO (168 %) | fits (72 %) | fits (47 %) | fits (13/144 BRAM + 12/64 URAM) | fits (13/144 BRAM + 12/64 URAM) |
| A+B+C + e-prop rank-1, 16-guard-bit shadow | 4.66 | 126 | 143 | NO (238 %) | NO (102 %) | fits (66 %) | fits (13/144 BRAM + 18/64 URAM) | fits (13/144 BRAM + 18/64 URAM) |
| A+B+C+D + per-synapse eligibility (plastic layers) | 5.55 | 151 | 171 | NO (285 %) | NO (122 %) | fits (79 %) | fits (13/144 BRAM + 22/64 URAM) | fits (13/144 BRAM + 22/64 URAM) |
| A..E all 318k synapses plastic + eligibility | 18.13 | 492 | 519 | NO (865 %) | NO (371 %) | NO (240 %) | fits (55/144 BRAM + 64/64 URAM) | fits (55/144 BRAM + 64/64 URAM) |

## int16 weights

| scenario | Mbit | BRAM36 ideal | BRAM36 banked | Zynq-7010 (Arty Z7-10) | Zynq-7020 (PYNQ-Z2, Arty Z7-20) | ZU3EG (Ultra96-V2) | ZU5EG (Pynq-ZU) | K26 / ZU5EV-class (Kria KV260) |
|---|---|---|---|---|---|---|---|---|
| A frozen inference | 5.23 | 142 | 151 | NO (252 %) | NO (108 %) | fits (70 %) | fits (7/144 BRAM + 20/64 URAM) | fits (7/144 BRAM + 20/64 URAM) |
| A+B inference + ThreshAdapt | 5.32 | 144 | 154 | NO (257 %) | NO (110 %) | fits (71 %) | fits (10/144 BRAM + 20/64 URAM) | fits (10/144 BRAM + 20/64 URAM) |
| A+B+S + e-prop rank-1, stochastic rounding (no shadow) | 6.31 | 171 | 185 | NO (308 %) | NO (132 %) | fits (86 %) | fits (13/144 BRAM + 24/64 URAM) | fits (13/144 BRAM + 24/64 URAM) |
| A+B+C + e-prop rank-1, 16-guard-bit shadow | 8.09 | 220 | 241 | NO (402 %) | NO (172 %) | NO (112 %) | fits (13/144 BRAM + 32/64 URAM) | fits (13/144 BRAM + 32/64 URAM) |
| A+B+C+D + per-synapse eligibility (plastic layers) | 8.99 | 244 | 269 | NO (448 %) | NO (192 %) | NO (125 %) | fits (13/144 BRAM + 36/64 URAM) | fits (13/144 BRAM + 36/64 URAM) |
| A..E all 318k synapses plastic + eligibility | 25.76 | 699 | 729 | NO (1215 %) | NO (521 %) | NO (338 %) | NO (269/144 BRAM + 64/64 URAM) | NO (269/144 BRAM + 64/64 URAM) |

## Items (int8)

| group | item | words | width | lanes | BRAM36 ideal | BRAM36 banked | URAM |
|---|---|---|---|---|---|---|---|
| A inference | W0 weights | 53,760 | 8 | 16 | 11.7 | 14 | 2 |
| A inference | W1 weights | 262,144 | 8 | 16 | 56.9 | 60 | 8 |
| A inference | W2 weights | 2,048 | 8 | 1 | 0.4 | 1 | 0 |
| A inference | membranes 2x512 + readout (int32) | 1,028 | 32 | 1 | 0.9 | 2 | 0 |
| A inference | adaptation a 2x512 (uint15->16) | 1,024 | 16 | 1 | 0.4 | 1 | 0 |
| A inference | thresholds TH0 + KA 2x512 (int32) | 2,048 | 32 | 1 | 1.8 | 2 | 0 |
| A inference | spike lists / currents (2x512 int32) | 1,024 | 32 | 1 | 0.9 | 1 | 0 |
| B ThreshAdapt (16-bit state) | rbar, r*, 1/(T sigma*), dth 4x1024 (16-20 bit) | 4,096 | 20 | 1 | 2.2 | 3 | 0 |
| C e-prop rank-1 (input layer + readout) | shadow weights W0+W2 (int8+16 guard) | 55,808 | 24 | 16 | 36.3 | 42 | 6 |
| C e-prop rank-1 (input layer + readout) | anchor copy W0+W2 (int8) | 55,808 | 8 | 16 | 12.1 | 14 | 2 |
| S e-prop rank-1, stochastic rounding (no shadow) | anchor copy W0+W2 (int8) | 55,808 | 8 | 16 | 12.1 | 14 | 2 |
| S e-prop rank-1, stochastic rounding (no shadow) | per-neuron traces P, h, ebar, L (4x512 int32) + psi LUT | 3,072 | 32 | 1 | 2.7 | 3 | 0 |
| C e-prop rank-1 (input layer + readout) | per-neuron traces P, h, ebar, L (4x512 int32) + psi LUT | 3,072 | 32 | 1 | 2.7 | 3 | 0 |
| D per-synapse eligibility, plastic layers | eligibility W0+W2 (16 bit) | 55,808 | 16 | 16 | 24.2 | 28 | 4 |
| E all layers plastic (worst case) | eligibility W1 (16 bit) | 262,144 | 16 | 16 | 113.8 | 116 | 16 |
| E all layers plastic (worst case) | shadow W1 (int8+16 guard) | 262,144 | 24 | 16 | 170.7 | 172 | 24 |
| E all layers plastic (worst case) | anchor copy W1 (int8) | 262,144 | 8 | 16 | 56.9 | 60 | 8 |

Boards: Zynq-7010 (Arty Z7-10): 60 BRAM36 (2.2 Mb), 0 URAM, 80 DSP, 17600 LUT; Zynq-7020 (PYNQ-Z2, Arty Z7-20): 140 BRAM36 (5.2 Mb), 0 URAM, 220 DSP, 53200 LUT; ZU3EG (Ultra96-V2): 216 BRAM36 (8.0 Mb), 0 URAM, 360 DSP, 70560 LUT; ZU5EG (Pynq-ZU): 144 BRAM36 (5.3 Mb), 64 URAM, 1248 DSP, 117120 LUT; K26 / ZU5EV-class (Kria KV260): 144 BRAM36 (5.3 Mb), 64 URAM, 1248 DSP, 117120 LUT