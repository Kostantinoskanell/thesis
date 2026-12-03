# L-C2 full-stack analysis (pre-registered)

12000 episodes; units: 3 nets × 40 blocks of 25 env seeds = 120 units per arm, paired by env seed. Mean [95 % bootstrap CI over units].

| arm | success % | collision % | static / dynamic % | fall % | timeout % | time to goal s | µJ/m | walker nJ/step | track xy | track wz | hidden rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (b) MLP teacher walker | 81.4 [80.0, 82.8] | 18.0 [16.6, 19.3] | 1.4 / 16.5 | 0.6 [0.3, 0.9] | 0.00 | 12.67 | 170.0 [169.4, 170.6] | 1143.2 | 0.127 | 0.163 | – |
| (c) original spiking t2c_sp, float | 74.9 [73.4, 76.3] | 21.6 [20.2, 22.9] | 2.2 / 19.3 | 3.6 [2.9, 4.3] | 0.00 | 15.05 | 59.0 [58.6, 59.4] | 32.9 | 0.194 | 0.366 | 3.59 % |
| (e) L-C2 spiking walker, float | 76.4 [75.0, 77.9] | 21.8 [20.3, 23.2] | 1.9 / 19.9 | 1.9 [1.5, 2.3] | 0.00 | 14.40 | 55.5 [55.1, 55.9] | 30.4 | 0.170 | 0.305 | 3.41 % |
| (f) L-C2 spiking walker, int8 | 75.8 [74.4, 77.1] | 21.9 [20.5, 23.3] | 2.2 / 19.7 | 2.3 [1.9, 2.8] | 0.03 | 14.69 | 56.5 [56.2, 56.9] | 30.5 | 0.174 | 0.307 | 3.45 % |

Per-net success %: b_teacher 82.0 / 81.1 / 81.2; c_snn 74.8 / 74.5 / 75.4; e_lc2 78.1 / 74.6 / 76.6; f_lc2q8 77.4 / 74.5 / 75.4

## Primary family (Holm over P1, P2)

| hypothesis | Δ pts [95 % CI] | test | p | Holm p | verdict |
|---|---|---|---|---|---|
| P1 (e) − (b) success, TOST ±5 | -5.0 [-6.4, -3.6] (90 % CI -6.2, -3.8) | TOST | 0.5 (diff p 2.9e-10) | 0.5 | not shown equivalent |
| P2 (e) − (c) success | +1.5 [+0.1, +3.0] | paired t | 0.044 | 0.087 | no significant gain |

Gap closure (e − c)/(b − c): 0.23 [0.02, 0.43]

## Energy

* E1 stack µJ/m (e)/(b) = 0.327 [0.325, 0.328] (criterion upper < 0.5): holds
* E2 walker nJ/step (e)/(c) = 0.923 [0.918, 0.929] (criterion upper ≤ 1.25): holds
* stack µJ/m (e)/(c) = 0.941 [0.938216895494565, 0.9443686056951918]

## Secondary family (Holm over all rows)

| contrast | a | b | Δ [95 % CI] | p | Holm p |
|---|---|---|---|---|---|
| e_vs_c_coll_dynamic | 19.867 | 19.333 | +0.5 [-0.7, +1.8] | 0.42 | 0.58 |
| e_vs_c_coll_static | 1.900 | 2.233 | -0.3 [-0.9, +0.3] | 0.29 | 0.58 |
| e_vs_c_fall | 1.900 | 3.567 | -1.7 [-2.4, -0.9] | 4.8e-05 | 0.00014 |
| e_vs_c_track_wz | 0.305 | 0.366 | -0.061 [-0.064, -0.059] | 1.6e-79 | 1.5e-78 |
| e_vs_c_track_xy | 0.170 | 0.194 | -0.025 [-0.026, -0.024] | 1e-71 | 8.2e-71 |
| e_vs_c_uJ_per_m | 55.516 | 58.979 | -3.46 [-3.65, -3.28] | 2.5e-66 | 1.7e-65 |
| e_vs_c_time_to_goal | 14.095 | 14.740 | -0.65 [-0.72, -0.57] | 3.3e-31 | 2e-30 |
| e_vs_b_coll_dynamic | 19.867 | 16.533 | +3.3 [+2.0, +4.6] | 1.6e-06 | 6.4e-06 |
| f_vs_e_success_TOST5 | 75.767 | 76.433 | -0.7 [-2.0, +0.7] | 1.7e-09 | 8.5e-09 |

## Descriptive contrasts (no family)

| contrast | Δ [95 % CI] | p (t) |
|---|---|---|
| c_vs_b_success | -6.53 [-7.83, -5.20] | 1.2e-16 |
| f_vs_b_success | -5.67 [-7.07, -4.30] | 4.5e-13 |
| e_vs_b_track_wz | +0.142 [+0.140, +0.144] | 8.2e-136 |
| e_vs_b_track_xy | +0.043 [+0.042, +0.044] | 4.7e-111 |
| e_vs_c_track_wz_settled | -0.056 [-0.059, -0.053] | 1.9e-71 |
| e_vs_c_track_xy_settled | -0.026 [-0.027, -0.024] | 2e-57 |
| e_vs_b_time_to_goal | +1.69 [+1.62, +1.76] | 4.5e-78 |
| f_vs_e_fall | +0.43 [-0.30, +1.20] | 0.26 |

## Outcome concordance (episode level)

* e_lc2_vs_b_teacher: b-side reached / a-side not 301 (dynamic 220, static 34, fall only 47, timeout 0); a-side reached / b-side not 151
* e_lc2_vs_c_snn: b-side reached / a-side not 215 (dynamic 136, static 34, fall only 45, timeout 0); a-side reached / b-side not 261
* c_snn_vs_b_teacher: b-side reached / a-side not 382 (dynamic 248, static 45, fall only 89, timeout 0); a-side reached / b-side not 186
