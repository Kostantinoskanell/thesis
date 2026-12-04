# L-C3 full-stack analysis (pre-registered)

15000 episodes; units: 3 nets × 40 blocks of 25 env seeds = 120 units per arm, paired by env seed. Mean [95 % bootstrap CI over units].

| arm | success % | static / moving coll. % | fall % | timeout % | speed m/s | moving coll. /100 s | time to goal s | µJ/m | walker nJ/step | track xy | track wz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (b) MLP teacher walker | 82.3 [81.0, 83.7] | 0.9 / 16.2 | 0.5 [0.3, 0.8] | 0.03 | 0.463 [0.461, 0.465] | 1.37 [1.25, 1.49] | 12.67 | 170.6 [169.8, 171.6] | 1143.2 | 0.127 | 0.162 |
| (c) original spiking t2c_sp | 76.5 [75.1, 77.9] | 2.1 / 17.8 | 3.6 [3.0, 4.3] | 0.00 | 0.399 [0.398, 0.401] | 1.30 [1.20, 1.39] | 15.07 | 59.1 [58.7, 59.5] | 32.9 | 0.194 | 0.366 |
| (e) L-C2 spiking walker | 78.5 [77.0, 79.9] | 1.8 / 18.1 | 1.7 [1.3, 2.2] | 0.00 | 0.417 [0.416, 0.418] | 1.37 [1.26, 1.49] | 14.40 | 55.8 [55.4, 56.1] | 30.4 | 0.170 | 0.304 |
| (n) L-C3 speed-tracking walker | 75.4 [73.7, 77.1] | 3.6 / 19.6 | 1.5 [1.0, 2.0] | 0.00 | 0.422 [0.421, 0.424] | 1.49 [1.36, 1.62] | 14.59 | 54.7 [54.3, 55.1] | 29.4 | 0.163 | 0.315 |
| (g) speed-matched teacher | 80.2 [78.7, 81.7] | 1.0 / 18.6 | 0.2 [0.1, 0.4] | 0.00 | 0.400 [0.399, 0.402] | 1.38 [1.26, 1.50] | 14.72 | 196.3 [195.6, 197.1] | 1143.2 | 0.121 | 0.157 |

5-way outcome split (mutually exclusive; % of episodes, unit mean):

| arm | reached | moving collision | static collision | fall only | timeout |
|---|---|---|---|---|---|
| (b) MLP teacher walker | 82.3 | 16.2 | 0.9 | 0.5 | 0.0 |
| (c) original spiking t2c_sp | 76.5 | 17.8 | 2.1 | 3.6 | 0.0 |
| (e) L-C2 spiking walker | 78.5 | 18.0 | 1.8 | 1.7 | 0.0 |
| (n) L-C3 speed-tracking walker | 75.4 | 19.5 | 3.6 | 1.5 | 0.0 |
| (g) speed-matched teacher | 80.2 | 18.6 | 1.0 | 0.2 | 0.0 |

Pooled speed (Σpath/Σt) and moving-collision hazard: b_teacher 0.463 m/s, 1.35/100 s, 2.91/100 m; c_snn 0.399 m/s, 1.28/100 s, 3.22/100 m; e_lc2 0.417 m/s, 1.35/100 s, 3.23/100 m; n_lc3 0.422 m/s, 1.46/100 s, 3.47/100 m; g_tslow 0.400 m/s, 1.35/100 s, 3.37/100 m

Per-net success %: b_teacher 83.5 / 82.4 / 81.0; c_snn 75.8 / 77.1 / 76.7; e_lc2 79.2 / 79.1 / 77.2; n_lc3 76.6 / 74.3 / 75.3; g_tslow 80.5 / 80.5 / 79.6

## Primary family (Holm over P1–P3)

| hypothesis | Δ pts [95 % CI] | test | p | Holm p | verdict |
|---|---|---|---|---|---|
| P1 (n) − (b) success, TOST ±5 | -6.9 [-8.6, -5.2] (90 % CI -8.4, -5.4) | TOST | 0.98 (diff p 2.1e-12) | 0.98 | not shown equivalent |
| P2 (n) − (c) success | -1.1 [-2.7, +0.5] | paired t | 0.16 | 0.33 | no significant gain |
| P3 (g) − (b) success | -2.1 [-3.3, -0.9] | paired t | 0.0011 | 0.0034 | **slowed teacher worse** |

* Verdict (speed fix): **does not help**. Gap closure (n − c)/(b − c): -0.20 [-0.55, 0.07]; L-C2 walker (e − c)/(b − c): 0.34 [0.14, 0.52]
* Reproduction ratio (g − b)/(c − b): 0.36 [0.17, 0.54] → slowing the teacher reproduces part of the gap

## Secondary family (Holm over all rows)

| contrast | a | b | Δ [95 % CI] | p | Holm p |
|---|---|---|---|---|---|
| n_vs_c_speed | 0.422 | 0.399 | +0.023 [+0.021, +0.025] | 8.1e-46 | 5.7e-45 |
| n_vs_b_speed_TOST0.02 | 0.422 | 0.463 | -0.041 [-0.043, -0.039] | 1 | 1 |
| g_vs_c_speed_TOST0.02 | 0.400 | 0.399 | +0.001 [-0.000, +0.002] | 4e-57 | 3.2e-56 |
| n_vs_c_fall | 1.500 | 3.633 | -2.1 [-3.0, -1.3] | 1.5e-06 | 8.8e-06 |
| n_vs_c_hazard_dyn_100s | 1.492 | 1.295 | +0.20 [+0.09, +0.31] | 0.00071 | 0.0028 |
| g_vs_b_hazard_dyn_100s | 1.377 | 1.372 | +0.00 [-0.10, +0.11] | 0.93 | 1 |
| n_vs_c_uJ_per_m | 54.689 | 59.050 | -4.36 [-4.60, -4.12] | 1.7e-64 | 1.5e-63 |
| n_vs_e_success | 75.400 | 78.500 | -3.1 [-4.7, -1.6] | 0.00023 | 0.0011 |
| g_vs_c_success_TOST5 | 80.200 | 76.533 | +3.7 [+2.4, +5.0] | 0.023 | 0.07 |

## Descriptive contrasts (no family)

| contrast | Δ [95 % CI] | p (t) |
|---|---|---|
| c_vs_b_success | -5.77 [-7.30, -4.30] | 1.4e-11 |
| e_vs_b_success | -3.80 [-5.07, -2.53] | 3.7e-08 |
| e_vs_c_success | +1.97 [+0.70, +3.27] | 0.004 |
| n_vs_b_fall | +0.97 [+0.50, +1.47] | 0.00014 |
| n_vs_c_coll_dynamic | +1.80 [+0.40, +3.20] | 0.013 |
| n_vs_b_coll_dynamic | +3.33 [+1.80, +4.90] | 4.5e-05 |
| g_vs_b_coll_dynamic | +2.40 [+1.23, +3.60] | 0.00013 |
| g_vs_b_fall | -0.30 [-0.60, +0.00] | 0.06 |
| c_vs_b_hazard_dyn_100s | -0.08 [-0.19, +0.04] | 0.19 |
| n_vs_b_hazard_dyn_100s | +0.12 [-0.01, +0.25] | 0.072 |
| n_vs_c_track_wz | -0.050 [-0.053, -0.048] | 1.2e-73 |
| n_vs_c_track_xy | -0.031 [-0.033, -0.029] | 1.2e-65 |
| n_vs_c_walk_nj_step | -3.48 [-3.59, -3.37] | 8.5e-93 |
| n_vs_c_time_to_goal | -0.35 [-0.49, -0.21] | 2.3e-06 |
| n_vs_b_time_to_goal | +1.90 [+1.79, +2.00] | 5.2e-65 |
| g_vs_b_time_to_goal | +1.90 [+1.83, +1.98] | 2.6e-83 |

Energy: stack µJ/m (n)/(b) = 0.321 [0.318, 0.323]; walker nJ/step (n)/(c) = 0.894 [0.891, 0.897]

## Outcome concordance (episode level)

* n_lc3_vs_c_snn: lost 304 ({'coll_dynamic': 198, 'coll_static': 66, 'fall_only': 40, 'timeout': 0}); rescued 270 ({'coll_dynamic': 154, 'coll_static': 35, 'fall_only': 81, 'timeout': 0})
* n_lc3_vs_b_teacher: lost 345 ({'coll_dynamic': 239, 'coll_static': 68, 'fall_only': 38, 'timeout': 0}); rescued 138 ({'coll_dynamic': 118, 'coll_static': 10, 'fall_only': 9, 'timeout': 1})
* g_tslow_vs_b_teacher: lost 226 ({'coll_dynamic': 202, 'coll_static': 18, 'fall_only': 6, 'timeout': 0}); rescued 163 ({'coll_dynamic': 133, 'coll_static': 18, 'fall_only': 11, 'timeout': 1})
* c_snn_vs_b_teacher: lost 351 ({'coll_dynamic': 229, 'coll_static': 36, 'fall_only': 86, 'timeout': 0}); rescued 178 ({'coll_dynamic': 157, 'coll_static': 11, 'fall_only': 9, 'timeout': 1})
* n_lc3_vs_e_lc2: lost 281 ({'coll_dynamic': 184, 'coll_static': 58, 'fall_only': 39, 'timeout': 0}); rescued 188 ({'coll_dynamic': 121, 'coll_static': 27, 'fall_only': 40, 'timeout': 0})
