# L-C analysis (pre-registered; `preregistration.json` sha256 937b97fe…)

Units: 3 nets × 40 blocks of 25 env seeds = 120 units / arm (3000 episodes / arm), paired by env seed. Mean [95 % bootstrap CI over units].

## Descriptive

| arm | success % | collision % | static / dynamic % | fall % | timeout % | time to goal s (succ.) | path m (succ.) | path / (d0 − 0.6) |
|---|---|---|---|---|---|---|---|---|
| (a) kinematic unicycle | 81.8 [80.5, 83.0] | 18.2 [16.9, 19.5] | 1.8 / 16.4 | 0.0 [0.0, 0.0] | 0.0 | 11.39 [11.27, 11.51] | 6.00 [5.95, 6.06] | 1.147 |
| (b) MLP teacher walker | 80.9 [79.5, 82.3] | 18.5 [17.2, 19.9] | 1.2 / 17.3 | 0.5 [0.3, 0.8] | 0.0 | 12.70 [12.57, 12.83] | 5.96 [5.90, 6.02] | 1.136 |
| (c) spiking t2c_sp float | 75.1 [73.6, 76.5] | 22.3 [20.8, 23.7] | 2.2 / 20.1 | 2.7 [2.1, 3.3] | 0.0 | 15.23 [15.04, 15.41] | 6.15 [6.08, 6.22] | 1.179 |
| (d) spiking t2c_sp int8 | 75.7 [74.2, 77.2] | 20.2 [18.8, 21.6] | 1.9 / 18.3 | 4.1 [3.5, 4.8] | 0.0 | 15.01 [14.82, 15.20] | 6.13 [6.06, 6.20] | 1.175 |

## Energy and tracking

| arm | nav nJ/decision | walker nJ/step (regs) | **µJ/m headline** | nav part µJ/m | walker part µJ/m | µJ/m both SRAM | µJ/m both regs | track xy m/s | track wz rad/s | settled xy | settled wz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) kinematic unicycle | 882 | 0.0 | **42.3 [42.0, 42.7]** | 42.3 | 0.0 | 42.3 | 39.4 | 0.000 | 0.000 | 0.000 | 0.000 |
| (b) MLP teacher walker | 871 | 1143.2 | **170.2 [169.5, 170.9]** | 47.0 | 123.2 | 170.2 | 167.0 | 0.126 | 0.163 | 0.106 | 0.131 |
| (c) spiking t2c_sp float | 877 | 32.9 | **59.2 [58.8, 59.6]** | 55.0 | 4.1 | 60.4 | 55.4 | 0.194 | 0.365 | 0.175 | 0.289 |
| (d) spiking t2c_sp int8 | 879 | 33.0 | **58.6 [58.2, 59.0]** | 54.5 | 4.1 | 59.8 | 54.9 | 0.193 | 0.370 | 0.173 | 0.292 |

Per-net success %: (a) kinematic unicycle 83.5 / 80.7 / 81.1; (b) MLP teacher walker 82.9 / 79.8 / 80.1; (c) spiking t2c_sp float 75.6 / 75.0 / 74.6; (d) spiking t2c_sp int8 76.4 / 76.5 / 74.2

Falls per net (of 1000): (a) kinematic unicycle 0 / 0 / 0; (b) MLP teacher walker 5 / 5 / 6; (c) spiking t2c_sp float 24 / 34 / 23; (d) spiking t2c_sp int8 40 / 40 / 44

## Primary family (Holm over H1–H3)

| hypothesis | Δ pts [95 % CI] | test p | Holm p | verdict |
|---|---|---|---|---|
| H1 (c) − (b) success, TOST ±5 | -5.9 [-7.4, -4.3] | TOST 0.86 (diff p 1.8e-11) | 0.86 | not shown equivalent |
| H2 (c) − (a) success > −10 | -6.7 [-8.3, -5.1] | non-inf 4.5e-05 (diff p 2.6e-13) | 8.9e-05 | **within 10 pts** |
| H3 (d) − (a) success > −10 | -6.1 [-7.7, -4.5] | non-inf 1.5e-06 (diff p 9e-12) | 4.5e-06 | **within 10 pts** |

## Secondary family (Holm over all rows)

| contrast | a | b | Δ [95 % CI] | p | Holm p |
|---|---|---|---|---|---|
| d_vs_c_success_TOST5 (TOST ±5: ≡) | 75.700 | 75.067 | +0.6 [-0.8, +2.1] | 2.4e-08 | 7.1e-08 |
| b_vs_a_success | 80.933 | 81.767 | -0.8 [-2.0, +0.3] | 0.17 | 0.17 |
| c_vs_b_fall | 2.700 | 0.533 | +2.2 [+1.5, +2.8] | 1.1e-09 | 4.5e-09 |
| c_vs_b_collision | 22.267 | 18.533 | +3.7 [+2.2, +5.2] | 5e-06 | 9.9e-06 |
| c_vs_b_uJ_per_m | 59.169 | 170.166 | -111.0 [-111.5, -110.5] | 1e-192 | 8e-192 |
| c_vs_b_track_xy | 0.194 | 0.126 | +0.067 [+0.066, +0.068] | 2.6e-136 | 1.8e-135 |
| c_vs_b_time_to_goal | 14.915 | 12.486 | +2.43 [+2.35, +2.51] | 2.3e-91 | 1.4e-90 |
| c_vs_b_path_length | 6.053 | 5.864 | +0.19 [+0.17, +0.21] | 2.5e-36 | 1.2e-35 |

## Other paired contrasts (descriptive, no family)

| contrast | Δ [95 % CI] | p (t) |
|---|---|---|
| c_snn_vs_a_kin_collision | +4.07 [+2.53, +5.63] | 1.2e-06 |
| c_snn_vs_a_kin_fall | +2.70 [+2.13, +3.30] | 2.3e-15 |
| c_snn_vs_a_kin_uJ_per_m_headline | +16.87 [+16.61, +17.13] | 9.7e-128 |
| d_snn8_vs_a_kin_collision | +2.00 [+0.47, +3.57] | 0.013 |
| d_snn8_vs_a_kin_fall | +4.13 [+3.47, +4.83] | 3.1e-22 |
| d_snn8_vs_a_kin_uJ_per_m_headline | +16.29 [+16.01, +16.55] | 5e-125 |
| d_snn8_vs_b_teacher_collision | +1.67 [+0.17, +3.13] | 0.032 |
| d_snn8_vs_b_teacher_fall | +3.60 [+2.90, +4.37] | 3.8e-17 |
| d_snn8_vs_b_teacher_uJ_per_m_headline | -111.58 [-112.07, -111.10] | 3.8e-193 |
| d_snn8_vs_b_teacher_track_xy | +0.066 [+0.065, +0.067] | 2.8e-124 |
| b_teacher_vs_a_kin_collision | +0.33 [-0.80, +1.47] | 0.56 |
| b_teacher_vs_a_kin_fall | +0.53 [+0.30, +0.80] | 0.00011 |
| b_teacher_vs_a_kin_uJ_per_m_headline | +127.87 [+127.36, +128.40] | 2.9e-198 |
| d_snn8_vs_b_teacher_time_to_goal | +2.17 [+2.08, +2.25] | 3.1e-81 |
| d_snn8_vs_b_teacher_path_length | +0.15 [+0.13, +0.18] | 2.3e-24 |
| b_teacher_vs_a_kin_time_to_goal | +1.23 [+1.18, +1.28] | 8.3e-78 |
| b_teacher_vs_a_kin_path_length | -0.06 [-0.07, -0.04] | 6e-09 |
| c_snn_vs_a_kin_time_to_goal | +3.64 [+3.56, +3.74] | 4.1e-105 |
| c_snn_vs_a_kin_path_length | +0.12 [+0.10, +0.14] | 8.4e-17 |

Episode-level outcome concordance (c) vs (b): both reach 2079, only (c) 173, only (b) 349, neither 399.

Wall time per episode (s): a_kin 0.32, b_teacher 0.42, c_snn 0.52, d_snn8 0.51
