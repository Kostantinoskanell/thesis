# L-C4 full-stack analysis (pre-registered)

15000 episodes; 120 units per arm (net x 40 blocks of 25 seeds), paired by env seed. Mean [95 % CI].

| arm | success % | moving / static coll. % | fall % | speed | moving coll./100 s | turn yaw → cmd rad/s | onset yaw 0–1 / 2–4 ticks | turn vx | fwd vx | µJ/m | walker nJ/step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (b) MLP teacher walker | 81.4 [80.0, 82.8] | 16.5 / 1.5 | 0.6 [0.3, 0.8] | 0.463 | 1.39 | 1.024 [1.021, 1.027] | 0.53 / 1.05 | 0.284 | 0.510 | 170.6 | 1143.2 |
| (c) original spiking t2c_sp | 75.5 [73.8, 77.2] | 18.5 / 2.6 | 3.4 [2.8, 4.1] | 0.399 | 1.35 | 0.806 [0.801, 0.811] | 0.29 / 0.58 | 0.262 | 0.427 | 59.0 | 32.9 |
| (e) L-C2 spiking walker | 78.1 [76.5, 79.7] | 18.1 / 2.1 | 1.7 [1.2, 2.2] | 0.417 | 1.37 | 0.732 [0.724, 0.740] | 0.23 / 0.56 | 0.283 | 0.450 | 55.6 | 30.4 |
| (y) L-C4 chosen walker | 77.2 [75.6, 78.7] | 20.1 / 1.5 | 1.3 [0.9, 1.7] | 0.396 | 1.46 | 0.863 [0.858, 0.867] | 0.35 / 0.87 | 0.265 | 0.423 | 58.7 | 29.2 |
| (g) speed-matched teacher (L-C3, x0.874) | 80.4 [78.7, 82.0] | 18.4 / 0.9 | 0.3 [0.1, 0.5] | 0.400 | 1.36 | 1.020 [1.017, 1.023] | 0.52 / 1.06 | 0.245 | 0.435 | 196.5 | 1143.2 |

5-way split (reached / moving / static / fall only / timeout): b_teacher 81.4 / 16.5 / 1.5 / 0.6 / 0.0; c_snn 75.5 / 18.5 / 2.6 / 3.4 / 0.0; e_lc2 78.1 / 18.1 / 2.1 / 1.7 / 0.0; y_lc4 77.2 / 20.1 / 1.5 / 1.3 / 0.0; g_tslow 80.4 / 18.4 / 0.9 / 0.3 / 0.0

Per-net success: b_teacher 82.6 / 80.1 / 81.5; c_snn 74.1 / 75.0 / 77.4; e_lc2 79.4 / 75.1 / 79.8; y_lc4 76.9 / 75.4 / 79.2; g_tslow 79.9 / 78.7 / 82.5

## Primary (Holm over 2)

| hypothesis | Δ pts [95 % CI] | p | Holm p | supported |
|---|---|---|---|---|
| P1 (y) − (e) success | -0.9 [-2.4, +0.5] | t 0.21 (Wilcoxon 0.22) | 0.29 | False |
| P2 (y) − (b) success, TOST ±5 | -4.2 [-5.6, -2.8] (90 % CI -5.4, -3.0) | TOST 0.15 | 0.29 | False |

Verdict: **does not improve on LC2**

## Secondary (Holm over 9)

| contrast | Δ [95 % CI] | p | Holm p |
|---|---|---|---|
| y_vs_e_turn_wz_signed | +0.130 [+0.123, +0.139] | 1.1e-60 | 8.8e-60 |
| y_vs_e_onset_wz_2_4 | +0.305 [+0.295, +0.316] | 5.8e-88 | 5.2e-87 |
| y_vs_e_track_wz | +0.009 [+0.006, +0.011] | 1.1e-12 | 6.7e-12 |
| y_vs_e_fall | -0.400 [-1.000, +0.200] | 0.21 | 0.24 |
| y_vs_e_hazard_dyn_100s | +0.094 [-0.002, +0.193] | 0.066 | 0.2 |
| y_vs_e_coll_static | -0.633 [-1.233, -0.067] | 0.034 | 0.15 |
| y_vs_e_uJ_per_m | +3.019 [+2.692, +3.334] | 1.1e-36 | 7.7e-36 |
| y_vs_c_success | +1.667 [+0.167, +3.133] | 0.031 | 0.15 |
| g_vs_b_success | -1.033 [-2.333, +0.267] | 0.12 | 0.24 |

## Descriptive contrasts

| contrast | Δ [95 % CI] | p |
|---|---|---|
| y_lc4_vs_b_teacher_success | -4.233 [-5.633, -2.833] | 4.3e-08 |
| y_lc4_vs_b_teacher_turn_wz_signed | -0.161 [-0.166, -0.157] | 3.9e-100 |
| y_lc4_vs_b_teacher_onset_wz_0_1 | -0.187 [-0.195, -0.179] | 1.5e-77 |
| y_lc4_vs_b_teacher_onset_wz_2_4 | -0.181 [-0.190, -0.172] | 5.5e-71 |
| y_lc4_vs_b_teacher_turn_vx | -0.020 [-0.021, -0.017] | 6.1e-38 |
| y_lc4_vs_b_teacher_fwd_vx | -0.087 [-0.089, -0.085] | 9.1e-107 |
| y_lc4_vs_b_teacher_speed | -0.067 [-0.069, -0.065] | 7.7e-86 |
| y_lc4_vs_b_teacher_fall | +0.733 [+0.267, +1.233] | 0.0041 |
| y_lc4_vs_b_teacher_coll_dynamic | +3.533 [+2.267, +4.833] | 4.8e-07 |
| y_lc4_vs_b_teacher_coll_static | -0.067 [-0.633, +0.467] | 0.81 |
| y_lc4_vs_b_teacher_hazard_dyn_100s | +0.072 [-0.035, +0.184] | 0.2 |
| y_lc4_vs_b_teacher_track_wz | +0.150 [+0.149, +0.152] | 6e-143 |
| y_lc4_vs_b_teacher_track_xy | +0.059 [+0.058, +0.061] | 3.3e-103 |
| e_lc2_vs_b_teacher_success | -3.300 [-4.767, -1.800] | 2.5e-05 |
| e_lc2_vs_b_teacher_turn_wz_signed | -0.292 [-0.299, -0.285] | 1.7e-107 |
| e_lc2_vs_b_teacher_onset_wz_0_1 | -0.302 [-0.309, -0.296] | 1.8e-110 |
| e_lc2_vs_b_teacher_onset_wz_2_4 | -0.486 [-0.493, -0.479] | 6.8e-131 |
| e_lc2_vs_b_teacher_turn_vx | -0.001 [-0.004, +0.001] | 0.39 |
| e_lc2_vs_b_teacher_fwd_vx | -0.060 [-0.061, -0.059] | 2.8e-129 |
| e_lc2_vs_b_teacher_speed | -0.046 [-0.047, -0.044] | 6.3e-79 |
| e_lc2_vs_b_teacher_fall | +1.133 [+0.567, +1.700] | 0.00015 |
| e_lc2_vs_b_teacher_coll_dynamic | +1.567 [+0.200, +2.900] | 0.024 |
| e_lc2_vs_b_teacher_coll_static | +0.567 [+0.000, +1.133] | 0.049 |
| e_lc2_vs_b_teacher_hazard_dyn_100s | -0.022 [-0.136, +0.088] | 0.7 |
| e_lc2_vs_b_teacher_track_wz | +0.142 [+0.140, +0.144] | 5.4e-140 |
| e_lc2_vs_b_teacher_track_xy | +0.044 [+0.043, +0.044] | 7.7e-114 |
| c_snn_vs_b_teacher_success | -5.900 [-7.367, -4.367] | 3.8e-12 |
| c_snn_vs_b_teacher_turn_wz_signed | -0.218 [-0.223, -0.214] | 8.4e-114 |
| c_snn_vs_b_teacher_onset_wz_0_1 | -0.247 [-0.255, -0.239] | 1.5e-93 |
| c_snn_vs_b_teacher_onset_wz_2_4 | -0.463 [-0.471, -0.454] | 6.1e-121 |
| c_snn_vs_b_teacher_turn_vx | -0.022 [-0.024, -0.020] | 1.3e-42 |
| c_snn_vs_b_teacher_fwd_vx | -0.083 [-0.084, -0.081] | 1.5e-115 |
| c_snn_vs_b_teacher_speed | -0.064 [-0.065, -0.062] | 3.3e-95 |
| c_snn_vs_b_teacher_fall | +2.867 [+2.133, +3.633] | 1.3e-11 |
| c_snn_vs_b_teacher_coll_dynamic | +1.967 [+0.699, +3.233] | 0.0028 |
| c_snn_vs_b_teacher_coll_static | +1.067 [+0.400, +1.767] | 0.0029 |
| c_snn_vs_b_teacher_hazard_dyn_100s | -0.044 [-0.150, +0.061] | 0.42 |
| c_snn_vs_b_teacher_track_wz | +0.203 [+0.201, +0.205] | 1e-148 |
| c_snn_vs_b_teacher_track_xy | +0.068 [+0.067, +0.069] | 2.1e-123 |
| y_lc4_vs_c_snn_success | +1.667 [+0.167, +3.133] | 0.031 |
| y_lc4_vs_c_snn_turn_wz_signed | +0.057 [+0.052, +0.062] | 5.8e-45 |
| y_lc4_vs_c_snn_onset_wz_0_1 | +0.059 [+0.052, +0.067] | 2.3e-30 |
| y_lc4_vs_c_snn_onset_wz_2_4 | +0.282 [+0.272, +0.292] | 9.9e-86 |
| y_lc4_vs_c_snn_turn_vx | +0.002 [-0.000, +0.005] | 0.074 |
| y_lc4_vs_c_snn_fwd_vx | -0.004 [-0.006, -0.003] | 4e-06 |
| y_lc4_vs_c_snn_speed | -0.003 [-0.005, -0.002] | 0.00014 |
| y_lc4_vs_c_snn_fall | -2.133 [-2.933, -1.333] | 9.5e-07 |
| y_lc4_vs_c_snn_coll_dynamic | +1.567 [+0.400, +2.767] | 0.011 |
| y_lc4_vs_c_snn_coll_static | -1.133 [-1.800, -0.467] | 0.0011 |
| y_lc4_vs_c_snn_hazard_dyn_100s | +0.116 [+0.021, +0.213] | 0.019 |
| y_lc4_vs_c_snn_track_wz | -0.053 [-0.055, -0.050] | 1.4e-76 |
| y_lc4_vs_c_snn_track_xy | -0.009 [-0.010, -0.007] | 8.4e-22 |
| y_vs_e_time_to_goal | +0.636 [+0.536, +0.739] | 5.3e-23 |
| y_vs_e_speed | -0.021 [-0.023, -0.019] | 1.5e-40 |
| y_vs_e_walk_nj_step | -1.185 [-1.266, -1.109] | 2.3e-56 |

## Concordance

* y_lc4_vs_e_lc2: lost 231 {'coll_dynamic': 175, 'coll_static': 21, 'fall_only': 35, 'timeout': 0}; rescued 203 {'coll_dynamic': 127, 'coll_static': 37, 'fall_only': 38, 'timeout': 1}
* y_lc4_vs_b_teacher: lost 312 {'coll_dynamic': 256, 'coll_static': 21, 'fall_only': 35, 'timeout': 0}; rescued 185 {'coll_dynamic': 148, 'coll_static': 23, 'fall_only': 14, 'timeout': 0}
* y_lc4_vs_c_snn: lost 202 {'coll_dynamic': 152, 'coll_static': 18, 'fall_only': 32, 'timeout': 0}; rescued 252 {'coll_dynamic': 128, 'coll_static': 45, 'fall_only': 79, 'timeout': 0}
