# T1-S FPGA note: final spiking walkers on F5-style IP (ESTIMATE, not synthesised)

Script: `scripts/t1s_fpga_note.py`. Reference: F5 measured walker t2c_sp = 34.5 BRAM36 (28 for weights), 2 DSP, mean STEP 4,211 cycles (42 us at 100 MHz).
Assumptions: int8 weights packed 4 per 32-bit word; dense input MACs at 4 per cycle, once per step; event layers scaled by F5's measured overhead factor 1.87.

| network | int8 weights | of which dense input | weight BRAM36 | or URAM | dense cycles | event cycles (mean rates) | total @100 MHz | dense bound @100 MHz |
|---|---|---|---|---|---|---|---|---|
| S_star (perceptive: scan 187->64 LIF enc, proprio 48->h1, 256-256-256, mem readout 12) | 174,784 | 24,256 | 43 | 8 | 6,064 | 15,696 | 218 us | 1468 us |
| blind_s1 (5-frame proprio 240 -> 256-256-256, mem readout 12) | 195,584 | 61,440 | 48 | 7 | 15,360 | 12,680 | 280 us | 1408 us |

Fit (weights + F5's ~6.5 BRAM36 non-weight part):

* S_star on xc7z020 (Zynq-7020): 49.5 of 140 BRAM36 (35 %)
* S_star on XCK26 (KV260): 49.5 of 144 BRAM36 (34 %)
* blind_s1 on xc7z020 (Zynq-7020): 54.5 of 140 BRAM36 (39 %)
* blind_s1 on XCK26 (KV260): 54.5 of 144 BRAM36 (38 %)

Reading:
* The height scan costs 187 x 64 = 11,968 dense int8 weights (3 BRAM36) because the learned 64-neuron scan encoder
  compresses it before the 256-wide hidden layers. The perceptive student therefore has FEWER input weights than
  the blind one (whose 5-frame proprio stack is 240 x 256). The bulk of memory is the two 256x256 hidden layers.
* Weights alone fit the Zynq-7020 but not next to the F5 navigator (F5 used 139/140 BRAM36 for the full stack);
  on the KV260 they fit in URAM. The 256-wide hidden layers are ~4x F5's 128-wide ones; shrinking them is the main lever.
* The dense input stage needs MAC DSPs (F5's walker had only the encoder DSP): 4 DSPs at 4 MACs/cycle, ~6k cycles.
  Latency (~0.2-0.3 ms at mean rates, <1.5 ms dense bound) is far below the 20 ms control period.
* Bit-exactness is NOT free: post-training int8 quantisation moved this SNN's actions ~6x more than the MLP's
  (debug-log 2026-12-14_t1s-tgrl-smoke-lr.md, int8 follow-up), so an FPGA port needs QAT (`terrain_qat.py`) and a
  closed-loop re-check of the quantised model on terrain before synthesis.
