# SNN stop-rule check `gateB` (DAgger iteration 325, seed 0)

| arm | sf/se last 50 it | (a) ≤ 20 % | flat succ (fwd m, t_cross) | rough_04 succ (fwd m, t_cross) | slope_up_20 succ (fwd m, t_cross) | stairs_up_10 succ (fwd m, t_cross) | (b) all ≥ 0.75 | numbers pass | MSE last 50 |
|---|---|---|---|---|---|---|---|---|---|
| p_snn+h256-256-256 | 689/1118 = 0.62 | False | 1.00 (3.26, 6.380000000000001) | 1.00 (3.26, 6.51) | 1.00 (3.25, 6.85) | 0.69 (3.00, 13.24) | False | False | 0.535 |
| p_mlp | 29/813 = 0.04 | True | 1.00 (3.26, 5.380000000000001) | 1.00 (3.26, 5.38) | 1.00 (3.25, 5.59) | 0.88 (3.11, 7.67) | True | True | 0.030 |
| b_snn+h256-256-256 | 712/1119 = 0.64 | False | 1.00 (3.26, 5.63) | 1.00 (3.26, 5.8100000000000005) | 1.00 (3.26, 6.13) | 0.38 (2.55, 15.219999999999999) | False | False | 0.532 |
| b_mlp | 1/767 = 0.00 | True | 1.00 (3.26, 5.4399999999999995) | 1.00 (3.26, 5.36) | 1.00 (3.25, 5.77) | 0.25 (2.21, 9.989999999999998) | False | False | 0.012 |
| b_gru | 1/773 = 0.00 | True | 1.00 (3.26, 5.32) | 1.00 (3.26, 5.34) | 1.00 (3.25, 5.44) | 0.44 (2.43, 12.24) | False | False | 0.017 |

Clips (rule fixed in advance: first recorded episode + lowest-progress recorded episode per cell):

| clip | forward / commanded (m) | t_cross | speed | base h | diag / lateral agree | stance slip |
|---|---|---|---|---|---|---|
| gateB_p_snn+h256-256-256_flat_first.gif | 3.672 / 4.224 | 7.04 | 0.462 | 0.343 | 0.78 / 0.59 | 0.045 |
| gateB_p_snn+h256-256-256_flat_minprog.gif | 3.672 / 4.224 | 7.04 | 0.462 | 0.343 | 0.78 / 0.59 | 0.045 |
| gateB_p_snn+h256-256-256_rough_04_first.gif | 3.783 / 4.032 | 6.72 | 0.484 | 0.334 | 0.81 / 0.61 | 0.047 |
| gateB_p_snn+h256-256-256_rough_04_minprog.gif | 3.719 / 4.224 | 7.04 | 0.462 | 0.335 | 0.78 / 0.6 | 0.049 |
| gateB_p_snn+h256-256-256_slope_up_20_first.gif | 3.661 / 3.684 | 6.14 | 0.529 | 0.337 | 0.82 / 0.61 | 0.048 |
| gateB_p_snn+h256-256-256_slope_up_20_minprog.gif | 3.602 / 4.752 | 7.92 | 0.41 | 0.332 | 0.79 / 0.67 | 0.044 |
| gateB_p_snn+h256-256-256_stairs_up_10_first.gif | 3.326 / 6.696 | 11.16 | 0.291 | 0.282 | 0.73 / 0.47 | 0.046 |
| gateB_p_snn+h256-256-256_stairs_up_10_minprog.gif | 2.079 / 4.668 | -1.0 | 0.267 | 0.285 | 0.65 / 0.52 | 0.048 |
| gateB_p_mlp_flat_first.gif | 3.878 / 3.36 | 5.6 | 0.58 | 0.336 | 0.8 / 0.64 | 0.05 |
| gateB_p_mlp_flat_minprog.gif | 3.863 / 3.3 | 5.5 | 0.591 | 0.342 | 0.82 / 0.81 | 0.05 |
| gateB_p_mlp_rough_04_first.gif | 3.882 / 3.228 | 5.38 | 0.604 | 0.335 | 0.8 / 0.64 | 0.048 |
| gateB_p_mlp_rough_04_minprog.gif | 3.877 / 3.588 | 5.98 | 0.543 | 0.337 | 0.81 / 0.65 | 0.048 |
| gateB_p_mlp_slope_up_20_first.gif | 3.87 / 3.336 | 5.56 | 0.585 | 0.339 | 0.81 / 0.66 | 0.052 |
| gateB_p_mlp_slope_up_20_minprog.gif | 3.873 / 3.648 | 6.08 | 0.535 | 0.337 | 0.81 / 0.61 | 0.051 |
| gateB_p_mlp_stairs_up_10_first.gif | 3.424 / 4.548 | 7.58 | 0.429 | 0.301 | 0.78 / 0.48 | 0.052 |
| gateB_p_mlp_stairs_up_10_minprog.gif | 1.818 / 11.988 | -1.0 | 0.091 | 0.248 | 0.96 / 0.91 | 0.0 |
| gateB_b_snn+h256-256-256_flat_first.gif | 3.869 / 3.6 | 6.0 | 0.542 | 0.33 | 0.77 / 0.51 | 0.05 |
| gateB_b_snn+h256-256-256_flat_minprog.gif | 3.812 / 3.732 | 6.22 | 0.523 | 0.325 | 0.74 / 0.49 | 0.051 |
| gateB_b_snn+h256-256-256_rough_04_first.gif | 3.836 / 3.504 | 5.84 | 0.557 | 0.327 | 0.77 / 0.53 | 0.05 |
| gateB_b_snn+h256-256-256_rough_04_minprog.gif | 3.834 / 3.708 | 6.18 | 0.526 | 0.334 | 0.79 / 0.56 | 0.05 |
| gateB_b_snn+h256-256-256_slope_up_20_first.gif | 3.725 / 3.624 | 6.04 | 0.538 | 0.308 | 0.7 / 0.55 | 0.051 |
| gateB_b_snn+h256-256-256_slope_up_20_minprog.gif | 3.801 / 4.152 | 6.92 | 0.47 | 0.31 | 0.71 / 0.61 | 0.052 |
| gateB_b_snn+h256-256-256_stairs_up_10_first.gif | 1.485 / 2.988 | -1.0 | 0.298 | 0.286 | 0.73 / 0.56 | 0.05 |
| gateB_b_snn+h256-256-256_stairs_up_10_minprog.gif | 1.485 / 2.988 | -1.0 | 0.298 | 0.286 | 0.73 / 0.56 | 0.05 |
| gateB_b_mlp_flat_first.gif | 3.862 / 3.42 | 5.7 | 0.57 | 0.332 | 0.73 / 0.62 | 0.049 |
| gateB_b_mlp_flat_minprog.gif | 3.872 / 3.468 | 5.78 | 0.562 | 0.333 | 0.75 / 0.63 | 0.049 |
| gateB_b_mlp_rough_04_first.gif | 3.886 / 3.228 | 5.38 | 0.604 | 0.337 | 0.81 / 0.63 | 0.048 |
| gateB_b_mlp_rough_04_minprog.gif | 3.876 / 3.492 | 5.82 | 0.558 | 0.336 | 0.8 / 0.65 | 0.048 |
| gateB_b_mlp_slope_up_20_first.gif | 3.796 / 3.396 | 5.66 | 0.574 | 0.316 | 0.72 / 0.68 | 0.048 |
| gateB_b_mlp_slope_up_20_minprog.gif | 3.791 / 3.696 | 6.16 | 0.528 | 0.319 | 0.72 / 0.68 | 0.048 |
| gateB_b_mlp_stairs_up_10_first.gif | 1.472 / 11.988 | -1.0 | 0.074 | 0.272 | 0.98 / 0.95 | 0.0 |
| gateB_b_mlp_stairs_up_10_minprog.gif | 1.472 / 11.988 | -1.0 | 0.074 | 0.272 | 0.98 / 0.95 | 0.0 |
