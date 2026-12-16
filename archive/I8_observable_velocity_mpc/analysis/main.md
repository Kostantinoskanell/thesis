# I8 main analysis — 40 seeds (113000–113039)

**Decision rule outcome:** CONTINUE: the information is in the scan (H1 supported in >= 3 of 4 conditions)

## 5-way outcomes (% of episodes: success / moving / static / fall / timeout)

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| Frozen SNNv2 | 80.0 / 17.9 / 1.6 / 0.5 / 0.0 | 45.1 / 53.4 / 1.0 / 0.5 / 0.0 | 54.0 / 44.1 / 1.6 / 0.3 / 0.0 | 55.5 / 40.6 / 3.3 / 0.6 / 0.0 |
| Frozen SNNv2+loom | 81.4 / 15.5 / 2.6 / 0.4 / 0.0 | 43.5 / 52.8 / 3.2 / 0.5 / 0.0 | 53.8 / 42.4 / 3.3 / 0.5 / 0.0 | 57.1 / 37.1 / 4.8 / 0.9 / 0.0 |
| MPC-pos | 72.0 / 16.7 / 10.7 / 0.7 / 0.0 | 44.1 / 48.7 / 7.0 / 0.2 / 0.0 | 51.2 / 38.8 / 9.4 / 0.6 / 0.0 | 49.7 / 36.9 / 13.1 / 0.3 / 0.0 |
| MPC-obs | 98.1 / 1.1 / 0.2 / 0.6 / 0.0 | 64.0 / 35.2 / 0.2 / 0.7 / 0.0 | 63.3 / 34.5 / 1.8 / 0.4 / 0.0 | 86.8 / 11.5 / 1.1 / 0.5 / 0.1 |
| MPC-PA | 98.5 / 0.8 / 0.1 / 0.7 / 0.0 | 65.0 / 34.2 / 0.2 / 0.5 / 0.0 | 64.4 / 34.0 / 1.1 / 0.5 / 0.0 | 92.9 / 5.8 / 0.7 / 0.6 / 0.1 |
| MPC-vis | 98.7 / 0.7 / 0.1 / 0.5 / 0.1 | 82.9 / 16.2 / 0.1 / 0.8 / 0.0 | 65.4 / 32.7 / 1.5 / 0.4 / 0.0 | 95.2 / 3.6 / 0.6 / 0.5 / 0.1 |
| MPC-exact | 98.6 / 0.7 / 0.1 / 0.5 / 0.2 | 86.2 / 13.1 / 0.1 / 0.7 / 0.0 | 66.3 / 12.9 / 20.2 / 0.2 / 0.2 | 96.3 / 2.8 / 0.5 / 0.4 / 0.0 |
| MPC-T1 | – | – | 65.4 / 32.9 / 1.3 / 0.3 / 0.0 | – |

## R = relative moving-collision reduction vs Frozen SNN v2 (%, seed-bootstrap 95 % CI)

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| Frozen SNNv2+loom | 13.1 [9.7, 16.4] | 1.1 [-0.9, 3.0] | 3.9 [1.6, 6.1] | 8.5 [6.2, 11.2] |
| MPC-pos | 6.7 [-2.8, 15.5] | 8.9 [4.5, 13.1] | 12.0 [7.5, 16.5] | 9.1 [3.2, 14.5] |
| MPC-obs | 93.9 [89.8, 97.2] | 34.2 [29.4, 38.4] | 21.8 [17.4, 26.3] | 71.7 [67.6, 75.6] |
| MPC-PA | 95.8 [93.1, 98.1] | 35.9 [31.2, 40.2] | 23.0 [18.8, 27.0] | 85.8 [82.9, 88.5] |
| MPC-vis | 96.3 [93.6, 98.5] | 69.6 [66.2, 72.8] | 26.0 [21.1, 30.8] | 91.2 [88.8, 93.4] |
| MPC-exact | 96.3 [93.6, 98.6] | 75.5 [71.8, 79.1] | 70.7 [65.7, 75.4] | 93.2 [90.9, 95.4] |
| MPC-T1 | – | – | 25.4 [20.6, 30.4] | – |

## rho = R(arm) / R(privileged ref) (ref: MPC-exact; pursuer: MPC-T1). H1: rho(MPC-obs) >= 0.5

| test | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| **H1** MPC-obs | 0.98 [0.93, 1.02] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.45 [0.40, 0.50] Holm p_sup 0.97 / p_rej 0.11 → **inconclusive** | 0.86 [0.74, 1.00] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.77 [0.72, 0.81] Holm p_sup 0.0004 / p_rej 1 → **supported** |
| S1 MPC-PA | 1.00 [0.96, 1.03] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.48 [0.42, 0.52] Holm p_sup 0.84 / p_rej 0.64 → **inconclusive** | 0.90 [0.78, 1.05] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.92 [0.89, 0.95] Holm p_sup 0.0004 / p_rej 1 → **supported** |
| X MPC-vis | 1.00 [0.98, 1.02] | 0.92 [0.90, 0.95] | 1.02 [0.95, 1.09] | 0.98 [0.96, 1.00] |
| X MPC-pos | 0.07 [-0.03, 0.16] | 0.12 [0.06, 0.17] | 0.47 [0.31, 0.65] | 0.10 [0.03, 0.15] |
| X Frozen+loom | 0.14 [0.10, 0.17] | 0.01 [-0.01, 0.04] | 0.15 [0.06, 0.25] | 0.09 [0.07, 0.12] |
| X MPC-obs vs MPC-exact | – | – | 0.31 [0.25, 0.36] | – |
| X MPC-PA vs MPC-exact | – | – | 0.32 [0.27, 0.37] | – |

## Paired differences (pts, seed means, bootstrap CI; Holm over 4 conditions)

| contrast | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| S2 moving: obs − pos | -15.6 [-18.0, -13.4] Holm 2.2e-15 → velocity estimate helps | -13.5 [-16.0, -11.0] Holm 1.8e-12 → velocity estimate helps | -4.3 [-6.6, -2.0] Holm 0.00086 → velocity estimate helps | -25.4 [-28.1, -22.6] Holm 8.5e-20 → velocity estimate helps |
| S3 moving: obs − PA | +0.3 [-0.1, +0.8] Holm 0.48, TOST Holm 9.4e-14 → equivalent (+-3 pts) | +0.9 [-0.3, +2.2] Holm 0.48, TOST Holm 0.0037 → equivalent (+-3 pts) | +0.5 [-0.5, +1.5] Holm 0.48, TOST Holm 2.9e-05 → equivalent (+-3 pts) | +5.8 [+4.0, +7.6] Holm 8.7e-07, TOST Holm 1 → hand tracker worse |
| success: MPC-obs-Frozen SNNv2 (descr.) | +18.1 [+15.9, +20.0] | +18.9 [+16.1, +21.5] | +9.3 [+7.4, +11.2] | +31.4 [+28.7, +34.0] |
| success: MPC-obs-ref (descr.) | -0.5 [-1.4, +0.3] | -22.2 [-24.6, -19.8] | -2.1 [-3.3, -0.8] | -9.5 [-11.3, -7.7] |
| success: MPC-PA-ref (descr.) | -0.1 [-0.7, +0.6] | -21.2 [-23.5, -18.9] | -1.0 [-2.3, +0.3] | -3.4 [-4.8, -2.0] |
| success: MPC-obs-MPC-pos (descr.) | +26.1 [+23.8, +28.3] | +19.9 [+17.4, +22.2] | +12.2 [+10.0, +14.3] | +37.2 [+34.3, +39.9] |

## Tracker quality (medians of per-episode medians; movers within 4 m unless noted)

| arm | metric | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|---|
| MPC-obs | recall < 2 m | 1 | 1 | 1 | 0.995 |
| MPC-obs | pos err (m) | 0.0033 | 0.0079 | 0.0037 | 0.0148 |
| MPC-obs | vel err, confirmed (m/s) | 0.0166 | 0.0426 | 0.0272 | 0.0546 |
| MPC-obs | abs closing err < 2 m (m/s) | 0 | 0.0002 | 0 | 0 |
| MPC-obs | ms / decision | 14.3 | 14.3 | 14.7 | 16.7 |
| MPC-obs | max abs(recast − obs) (m) | 0 | 0 | 0 | 0 |
| MPC-PA | recall < 2 m | 1 | 1 | 1 | 0.997 |
| MPC-PA | pos err (m) | 0.0026 | 0.0061 | 0.0028 | 0.0071 |
| MPC-PA | vel err, confirmed (m/s) | 0.0132 | 0.0337 | 0.0229 | 0.0311 |
| MPC-PA | abs closing err < 2 m (m/s) | 0 | 0.0001 | 0 | 0 |
| MPC-PA | ms / decision | 14 | 14.1 | 14.5 | 16 |
| MPC-PA | max abs(recast − obs) (m) | 0 | 0 | 0 | 0 |

## Episode level (descriptive): of the env episodes where Frozen (any net) hit a mover, % where the arm did not end in a moving collision

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| MPC-exact | 97 (n 303) | 80 (n 758) | 77 (n 633) | 95 (n 656) |
| MPC-T1 | – | – | 41 (n 633) | – |
| MPC-pos | 49 (n 303) | 27 (n 758) | 33 (n 633) | 40 (n 656) |
| MPC-obs | 96 (n 303) | 48 (n 758) | 40 (n 633) | 82 (n 656) |
| MPC-PA | 97 (n 303) | 49 (n 758) | 40 (n 633) | 91 (n 656) |
| MPC-vis | 97 (n 303) | 75 (n 758) | 42 (n 633) | 94 (n 656) |
