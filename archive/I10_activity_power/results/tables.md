Post-route (xc7z020clg400-1, OOC, 10 ns) resources, timing, netlist-simulation latency, power and energy.
Power = Vivado report_power dynamic PL power with switching activity from the post-route netlist simulation (SAIF).

| design | LUT | FF | BRAM tiles | DSP | WNS (ns) | mean latency (cycles) | min / max | P_dyn SAIF (mW) | P_dyn vectorless (mW) | P_dyn idle SAIF (mW) | E_step (uJ) | bit-exact (64-frame window) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 S_star clock-driven | 4627 | 3745 | 67 | 20 | 1.061 | 84048 | 84048 / 84048 | 61.9 | 148.1 | 16.5 | 52.02 | yes, 0 words differ |
| D2 S_star event-driven (gated) | 4622 | 3846 | 68.5 | 20 | 1.022 | 17442 | 15920 / 21141 | 51.3 | 172.9 | 16.7 | 8.94 | yes, 0 words differ |
| D2b S_star predicated | 4699 | 3765 | 67 | 20 | 0.893 | 84048 | 84048 / 84048 | 60.9 | 147.7 | 16.6 | 51.20 | yes, 0 words differ |
| D3 dense int8 twin | 3536 | 3301 | 59.5 | 30 | 1.887 | 44958 | 44958 / 44958 | 89.5 | 146.5 | 16.4 | 40.22 | yes, 0 words differ |
| D2 on flat healthy | 4622 | 3846 | 68.5 | 20 | 1.022 | 16517 | 15545 / 17647 | 50.3 | 172.9 | 16.7 | 8.31 | yes, 0 words differ |
| D2 on ice (mu 0.15) | 4622 | 3846 | 68.5 | 20 | 1.022 | 16870 | 15609 / 18439 | 50.6 | 172.9 | 16.7 | 8.54 | yes, 0 words differ |
| D2 on weak RL leg (x0.6) | 4622 | 3846 | 68.5 | 20 | 1.022 | 16665 | 15956 / 17857 | 50.6 | 172.9 | 16.7 | 8.44 | yes, 0 words differ |

Power breakdown, SAIF window (mW):

| design | clocks | signals | logic | BRAM | DSP | dynamic | static | confidence | nets matched |
|---|---|---|---|---|---|---|---|---|---|
| D1 S_star clock-driven | 16.7 | 5.8 | 3.1 | 35.8 | 0.4 | 61.9 | 107.3 | High | 85% (11417/13463) |
| D2 S_star event-driven (gated) | 17.4 | 5.7 | 3.1 | 23.1 | 2.0 | 51.3 | 107.3 | High | 84% (11504/13763) |
| D2b S_star predicated | 16.9 | 5.6 | 3.2 | 34.9 | 0.4 | 60.9 | 107.3 | High | 85% (11459/13468) |
| D3 dense int8 twin | 16.7 | 12.3 | 7.1 | 43.4 | 9.8 | 89.5 | 107.2 | High | 84% (9093/10844) |
| D2 on flat healthy | 17.4 | 5.6 | 3.1 | 22.1 | 2.1 | 50.3 | 107.3 | High | 84% (11504/13763) |
| D2 on ice (mu 0.15) | 17.4 | 5.6 | 3.1 | 22.5 | 2.0 | 50.6 | 107.3 | High | 84% (11504/13763) |
| D2 on weak RL leg (x0.6) | 17.4 | 5.7 | 3.1 | 22.4 | 2.1 | 50.6 | 107.3 | High | 84% (11504/13763) |

Energy per control step, FPGA (SAIF) vs 45 nm analytic (E1-v2 SC_REGS, window spike rates):

| quantity | FPGA | analytic 45 nm |
|---|---|---|
| D1 S_star clock-driven | 52.02 uJ | 1811 nJ |
| D2 S_star event-driven (gated) | 8.94 uJ | 334 nJ |
| D2b S_star predicated | 51.20 uJ | 1811 nJ |
| D3 dense int8 twin | 40.22 uJ | 1015 nJ |
| R_gated = E(D3)/E(D2) | 4.50x | 3.04x (dense / S_star) |
| R_clk = E(D3)/E(D1) | 0.77x | 0.56x (dense / S_star at rate 1) |
| E(D1)/E(D2) (gain from event-driven skip) | 5.82x | 5.42x |

Verdict (PLAN rules): SURVIVES (R_gated >= 2.0); R_gated / analytic = 1.48 -> agrees
