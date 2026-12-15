# SNN stop-rule check `gateA` (DAgger iteration 325, seed 0)

| arm | sf/se last 50 it | (a) ≤ 20 % | flat succ (fwd m, t_cross) | rough_04 succ (fwd m, t_cross) | slope_up_20 succ (fwd m, t_cross) | stairs_up_10 succ (fwd m, t_cross) | (b) all ≥ 0.75 | numbers pass | MSE last 50 |
|---|---|---|---|---|---|---|---|---|---|
| p_snn | 738/1127 = 0.65 | False | 1.00 (3.25, 7.3) | 0.88 (3.16, 7.300000000000001) | 1.00 (3.25, 7.4) | 0.75 (3.07, 14.030000000000001) | True | False | 0.569 |
| p_mlp | 31/793 = 0.04 | True | 1.00 (3.26, 5.51) | 1.00 (3.25, 5.48) | 1.00 (3.26, 5.609999999999999) | 1.00 (3.26, 6.550000000000001) | True | True | 0.029 |
| b_snn | 798/1180 = 0.68 | False | 1.00 (3.25, 5.51) | 1.00 (3.26, 6.0600000000000005) | 1.00 (3.25, 6.49) | 0.31 (2.61, 15.88) | False | False | 0.537 |
| b_mlp | 3/762 = 0.00 | True | 1.00 (3.26, 5.32) | 1.00 (3.26, 5.3) | 1.00 (3.25, 5.64) | 0.69 (2.89, 11.06) | False | False | 0.013 |
| b_gru | 5/777 = 0.01 | True | 1.00 (3.26, 5.300000000000001) | 1.00 (3.26, 5.34) | 1.00 (3.26, 5.53) | 0.31 (2.52, 14.48) | False | False | 0.017 |

Clips (rule fixed in advance: first recorded episode + lowest-progress recorded episode per cell):

| clip | forward / commanded (m) | t_cross | speed | base h | diag / lateral agree | stance slip |
|---|---|---|---|---|---|---|
| gateA_p_snn_flat_first.gif | 3.727 / 4.944 | 8.24 | 0.394 | 0.322 | 0.74 / 0.66 | 0.041 |
| gateA_p_snn_flat_minprog.gif | 3.634 / 4.236 | 7.06 | 0.46 | 0.322 | 0.77 / 0.65 | 0.044 |
| gateA_p_snn_rough_04_first.gif | 3.733 / 4.632 | 7.72 | 0.421 | 0.321 | 0.8 / 0.67 | 0.043 |
| gateA_p_snn_rough_04_minprog.gif | 2.59 / 3.18 | -1.0 | 0.489 | 0.298 | 0.64 / 0.58 | 0.068 |
| gateA_p_snn_slope_up_20_first.gif | 3.661 / 4.476 | 7.46 | 0.436 | 0.32 | 0.73 / 0.56 | 0.047 |
| gateA_p_snn_slope_up_20_minprog.gif | 3.697 / 4.584 | 7.64 | 0.425 | 0.326 | 0.77 / 0.62 | 0.044 |
| gateA_p_snn_stairs_up_10_first.gif | 3.687 / 5.616 | 9.36 | 0.347 | 0.311 | 0.78 / 0.49 | 0.046 |
| gateA_p_snn_stairs_up_10_minprog.gif | 2.069 / 7.416 | -1.0 | 0.167 | 0.323 | 0.81 / 0.52 | 0.043 |
| gateA_p_mlp_flat_first.gif | 3.871 / 3.48 | 5.8 | 0.56 | 0.337 | 0.74 / 0.62 | 0.049 |
| gateA_p_mlp_flat_minprog.gif | 3.877 / 3.516 | 5.86 | 0.555 | 0.337 | 0.74 / 0.61 | 0.049 |
| gateA_p_mlp_rough_04_first.gif | 3.864 / 3.276 | 5.46 | 0.595 | 0.337 | 0.81 / 0.63 | 0.047 |
| gateA_p_mlp_rough_04_minprog.gif | 3.818 / 3.564 | 5.94 | 0.547 | 0.339 | 0.8 / 0.65 | 0.046 |
| gateA_p_mlp_slope_up_20_first.gif | 3.847 / 3.276 | 5.46 | 0.595 | 0.346 | 0.79 / 0.63 | 0.05 |
| gateA_p_mlp_slope_up_20_minprog.gif | 3.842 / 3.576 | 5.96 | 0.545 | 0.345 | 0.82 / 0.67 | 0.049 |
| gateA_p_mlp_stairs_up_10_first.gif | 3.671 / 3.66 | 6.1 | 0.533 | 0.307 | 0.87 / 0.39 | 0.048 |
| gateA_p_mlp_stairs_up_10_minprog.gif | 3.832 / 5.796 | 9.66 | 0.336 | 0.288 | 0.82 / 0.51 | 0.045 |
| gateA_b_snn_flat_first.gif | 3.878 / 3.84 | 6.4 | 0.508 | 0.331 | 0.83 / 0.65 | 0.051 |
| gateA_b_snn_flat_minprog.gif | 3.878 / 3.84 | 6.4 | 0.508 | 0.331 | 0.83 / 0.65 | 0.051 |
| gateA_b_snn_rough_04_first.gif | 3.831 / 3.312 | 5.52 | 0.589 | 0.337 | 0.78 / 0.61 | 0.05 |
| gateA_b_snn_rough_04_minprog.gif | 3.775 / 3.624 | 6.04 | 0.538 | 0.325 | 0.83 / 0.64 | 0.052 |
| gateA_b_snn_slope_up_20_first.gif | 3.743 / 3.516 | 5.86 | 0.555 | 0.32 | 0.78 / 0.66 | 0.056 |
| gateA_b_snn_slope_up_20_minprog.gif | 3.72 / 4.272 | 7.12 | 0.456 | 0.319 | 0.77 / 0.66 | 0.047 |
| gateA_b_snn_stairs_up_10_first.gif | 2.3 / 6.636 | -1.0 | 0.208 | 0.287 | 0.65 / 0.49 | 0.052 |
| gateA_b_snn_stairs_up_10_minprog.gif | 1.464 / 3.84 | -1.0 | 0.229 | 0.293 | 0.66 / 0.57 | 0.059 |
| gateA_b_mlp_flat_first.gif | 3.885 / 3.348 | 5.58 | 0.582 | 0.339 | 0.81 / 0.58 | 0.05 |
| gateA_b_mlp_flat_minprog.gif | 3.88 / 3.384 | 5.64 | 0.576 | 0.339 | 0.81 / 0.57 | 0.05 |
| gateA_b_mlp_rough_04_first.gif | 3.908 / 3.18 | 5.3 | 0.613 | 0.339 | 0.83 / 0.54 | 0.048 |
| gateA_b_mlp_rough_04_minprog.gif | 3.896 / 3.456 | 5.76 | 0.564 | 0.34 | 0.83 / 0.55 | 0.048 |
| gateA_b_mlp_slope_up_20_first.gif | 3.798 / 3.312 | 5.52 | 0.589 | 0.322 | 0.74 / 0.66 | 0.049 |
| gateA_b_mlp_slope_up_20_minprog.gif | 3.805 / 3.636 | 6.06 | 0.536 | 0.326 | 0.75 / 0.66 | 0.049 |
| gateA_b_mlp_stairs_up_10_first.gif | 3.638 / 7.644 | 12.74 | 0.255 | 0.286 | 0.82 / 0.62 | 0.028 |
| gateA_b_mlp_stairs_up_10_minprog.gif | 1.783 / 11.988 | -1.0 | 0.089 | 0.242 | 0.94 / 0.89 | 0.0 |
