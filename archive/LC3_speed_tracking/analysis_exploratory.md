# L-C3 exploratory teacher-speed arms (amendment 1; EXPLORATORY, not part of the confirmatory families)

| arm | success % | static / moving coll. % | fall % | speed m/s | moving coll. /100 s | time to goal s | µJ/m | walker nJ/step |
|---|---|---|---|---|---|---|---|---|
| (x) S2a PPO speed walker [exploratory] | 76.8 [75.2, 78.3] | 2.7 / 17.2 | 3.4 [2.8, 3.9] | 0.464 [0.462, 0.466] | 1.46 | 13.14 | 51.0 | 32.8 |
| (x) S1 gain walker [exploratory] | 78.0 [76.5, 79.4] | 2.3 / 16.8 | 3.0 [2.4, 3.6] | 0.460 [0.458, 0.463] | 1.41 | 12.98 | 51.2 | 31.5 |

5-way split: x_s2a 76.8 / 17.2 / 2.7 / 3.3 / 0.0; x_s1 78.0 / 16.8 / 2.3 / 2.9 / 0.0 (reached / moving / static / fall only / timeout)

## Family X (Holm over 6 rows, exploratory)

| contrast | Δ pts [95 % CI] | p | Holm p |
|---|---|---|---|
| x_s2a_vs_c_success | +0.3 [-1.3, +1.8] | 0.74 | 1 |
| x_s2a_vs_b_success_TOST5 | -5.5 [-6.9, -4.1] (90 % CI -6.7, -4.3) | 0.76 | 1 |
| x_s2a_vs_e_success | -1.7 [-3.1, -0.3] | 0.023 | 0.14 |
| x_s1_vs_c_success | +1.5 [-0.2, +3.1] | 0.084 | 0.42 |
| x_s1_vs_b_success_TOST5 | -4.3 [-5.5, -3.1] (90 % CI -5.3, -3.3) | 0.13 | 0.52 |
| x_s1_vs_e_success | -0.5 [-1.8, +0.8] | 0.46 | 1 |

## Descriptive contrasts

| contrast | Δ [95 % CI] | p (t) |
|---|---|---|
| x_s2a_vs_e_lc2_speed | +0.047 [+0.045, +0.049] | 5.5e-85 |
| x_s2a_vs_e_lc2_hazard_dyn_100s | +0.09 [-0.02, +0.20] | 0.11 |
| x_s2a_vs_e_lc2_coll_dynamic | -0.87 [-2.13, +0.37] | 0.18 |
| x_s2a_vs_e_lc2_coll_static | +0.93 [+0.27, +1.60] | 0.0082 |
| x_s2a_vs_e_lc2_fall | +1.63 [+0.83, +2.43] | 0.0001 |
| x_s2a_vs_e_lc2_uJ_per_m | -4.77 [-4.95, -4.60] | 7.2e-84 |
| x_s2a_vs_e_lc2_track_wz | +0.009 [+0.006, +0.012] | 6e-10 |
| x_s2a_vs_e_lc2_track_xy | -0.022 [-0.023, -0.021] | 1e-73 |
| x_s2a_vs_b_teacher_speed | +0.001 [-0.001, +0.003] | 0.43 |
| x_s2a_vs_b_teacher_hazard_dyn_100s | +0.09 [-0.03, +0.22] | 0.17 |
| x_s2a_vs_b_teacher_coll_dynamic | +0.97 [-0.37, +2.27] | 0.16 |
| x_s2a_vs_b_teacher_coll_static | +1.77 [+1.17, +2.40] | 8.7e-08 |
| x_s2a_vs_b_teacher_fall | +2.83 [+2.27, +3.40] | 1.2e-16 |
| x_s2a_vs_b_teacher_uJ_per_m | -119.65 [-120.49, -118.94] | 4.1e-173 |
| x_s2a_vs_b_teacher_track_wz | +0.151 [+0.149, +0.154] | 5.5e-135 |
| x_s2a_vs_b_teacher_track_xy | +0.021 [+0.020, +0.022] | 1.5e-74 |
| x_s2a_vs_c_snn_speed | +0.064 [+0.063, +0.066] | 6.8e-103 |
| x_s2a_vs_c_snn_hazard_dyn_100s | +0.17 [+0.05, +0.29] | 0.0086 |
| x_s2a_vs_c_snn_coll_dynamic | -0.57 [-1.97, +0.87] | 0.42 |
| x_s2a_vs_c_snn_coll_static | +0.63 [-0.07, +1.37] | 0.089 |
| x_s2a_vs_c_snn_fall | -0.27 [-1.20, +0.67] | 0.58 |
| x_s2a_vs_c_snn_uJ_per_m | -8.07 [-8.27, -7.87] | 1.9e-103 |
| x_s2a_vs_c_snn_track_wz | -0.052 [-0.055, -0.050] | 2.3e-71 |
| x_s2a_vs_c_snn_track_xy | -0.046 [-0.047, -0.045] | 9.4e-106 |
| x_s2a_vs_b_time_to_goal | +0.51 [+0.44, +0.58] | 2.5e-26 |
| x_s2a_vs_e_time_to_goal | -1.14 [-1.22, -1.06] | 3.1e-54 |
| x_s1_vs_e_lc2_speed | +0.044 [+0.042, +0.045] | 1.6e-79 |
| x_s1_vs_e_lc2_hazard_dyn_100s | +0.04 [-0.06, +0.15] | 0.43 |
| x_s1_vs_e_lc2_coll_dynamic | -1.30 [-2.53, -0.13] | 0.037 |
| x_s1_vs_e_lc2_coll_static | +0.53 [-0.07, +1.17] | 0.099 |
| x_s1_vs_e_lc2_fall | +1.23 [+0.57, +1.93] | 0.00092 |
| x_s1_vs_e_lc2_uJ_per_m | -4.52 [-4.71, -4.33] | 2.7e-78 |
| x_s1_vs_e_lc2_track_wz | +0.006 [+0.004, +0.009] | 4e-06 |
| x_s1_vs_e_lc2_track_xy | -0.019 [-0.020, -0.018] | 1.5e-64 |
| x_s1_vs_b_teacher_speed | -0.003 [-0.004, -0.001] | 0.01 |
| x_s1_vs_b_teacher_hazard_dyn_100s | +0.04 [-0.06, +0.14] | 0.43 |
| x_s1_vs_b_teacher_coll_dynamic | +0.53 [-0.57, +1.60] | 0.34 |
| x_s1_vs_b_teacher_coll_static | +1.37 [+0.77, +2.00] | 3.8e-05 |
| x_s1_vs_b_teacher_fall | +2.43 [+1.87, +3.03] | 2.5e-12 |
| x_s1_vs_b_teacher_uJ_per_m | -119.39 [-120.18, -118.74] | 3.2e-176 |
| x_s1_vs_b_teacher_track_wz | +0.149 [+0.147, +0.151] | 1.4e-138 |
| x_s1_vs_b_teacher_track_xy | +0.025 [+0.024, +0.026] | 2.9e-78 |
| x_s1_vs_c_snn_speed | +0.061 [+0.059, +0.063] | 4.2e-102 |
| x_s1_vs_c_snn_hazard_dyn_100s | +0.12 [-0.01, +0.24] | 0.063 |
| x_s1_vs_c_snn_coll_dynamic | -1.00 [-2.47, +0.43] | 0.17 |
| x_s1_vs_c_snn_coll_static | +0.23 [-0.43, +0.87] | 0.49 |
| x_s1_vs_c_snn_fall | -0.67 [-1.63, +0.33] | 0.19 |
| x_s1_vs_c_snn_uJ_per_m | -7.82 [-8.01, -7.63] | 3.8e-105 |
| x_s1_vs_c_snn_track_wz | -0.055 [-0.058, -0.052] | 1.2e-69 |
| x_s1_vs_c_snn_track_xy | -0.043 [-0.044, -0.042] | 3.6e-94 |
| x_s1_vs_b_time_to_goal | +0.33 [+0.27, +0.39] | 6.2e-18 |
| x_s1_vs_e_time_to_goal | -1.31 [-1.39, -1.23] | 6.2e-61 |

## Concordance

* x_s2a_vs_e_lc2: lost 285 {'coll_dynamic': 152, 'coll_static': 48, 'fall_only': 85, 'timeout': 0}; rescued 234 {'coll_dynamic': 170, 'coll_static': 25, 'fall_only': 39, 'timeout': 0}
* x_s2a_vs_b_teacher: lost 303 {'coll_dynamic': 160, 'coll_static': 51, 'fall_only': 92, 'timeout': 0}; rescued 138 {'coll_dynamic': 113, 'coll_static': 12, 'fall_only': 12, 'timeout': 1}
* x_s1_vs_e_lc2: lost 244 {'coll_dynamic': 139, 'coll_static': 37, 'fall_only': 68, 'timeout': 0}; rescued 229 {'coll_dynamic': 163, 'coll_static': 31, 'fall_only': 35, 'timeout': 0}
* x_s1_vs_b_teacher: lost 260 {'coll_dynamic': 148, 'coll_static': 42, 'fall_only': 70, 'timeout': 0}; rescued 131 {'coll_dynamic': 109, 'coll_static': 13, 'fall_only': 8, 'timeout': 1}
