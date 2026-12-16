# I8 INTERIM analysis — 18 seeds (113000–113017)

**Decision rule outcome:** CONTINUE: the information is in the scan (H1 supported in >= 3 of 4 conditions)

## 5-way outcomes (% of episodes: success / moving / static / fall / timeout)

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| Frozen SNNv2 | 79.8 / 18.3 / 1.6 / 0.2 / 0.0 | 46.1 / 52.2 / 1.3 / 0.4 / 0.0 | 52.7 / 45.3 / 1.9 / 0.2 / 0.0 | 57.0 / 38.8 / 3.9 / 0.4 / 0.0 |
| Frozen SNNv2+loom | 81.6 / 15.6 / 2.6 / 0.2 / 0.0 | 44.1 / 51.9 / 3.7 / 0.3 / 0.0 | 53.5 / 42.7 / 3.5 / 0.3 / 0.0 | 58.1 / 35.7 / 5.2 / 0.9 / 0.0 |
| MPC-pos | 72.4 / 15.9 / 11.5 / 0.2 / 0.0 | 45.0 / 47.8 / 7.2 / 0.0 / 0.0 | 50.0 / 40.2 / 9.6 / 0.2 / 0.0 | 49.8 / 36.7 / 13.5 / 0.0 / 0.0 |
| MPC-obs | 98.3 / 0.9 / 0.4 / 0.4 / 0.0 | 65.2 / 34.1 / 0.2 / 0.6 / 0.0 | 61.9 / 35.9 / 2.0 / 0.2 / 0.0 | 88.1 / 10.4 / 0.9 / 0.6 / 0.0 |
| MPC-PA | 98.9 / 0.4 / 0.2 / 0.6 / 0.0 | 66.9 / 32.2 / 0.2 / 0.7 / 0.0 | 62.6 / 35.7 / 1.3 / 0.4 / 0.0 | 93.5 / 5.6 / 0.7 / 0.2 / 0.0 |
| MPC-vis | – | – | – | – |
| MPC-exact | 98.7 / 0.7 / 0.2 / 0.4 / 0.0 | 87.2 / 11.7 / 0.2 / 0.9 / 0.0 | 64.6 / 15.0 / 20.2 / 0.2 / 0.0 | 95.0 / 4.1 / 0.9 / 0.0 / 0.0 |
| MPC-T1 | – | – | 62.6 / 36.3 / 0.7 / 0.4 / 0.0 | – |

## R = relative moving-collision reduction vs Frozen SNN v2 (%, seed-bootstrap 95 % CI)

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| Frozen SNNv2+loom | 14.8 [9.3, 19.7] | 0.6 [-2.2, 3.3] | 5.9 [3.2, 8.7] | 8.0 [3.6, 12.6] |
| MPC-pos | 13.1 [3.1, 23.1] | 8.4 [2.8, 13.5] | 11.3 [5.9, 17.4] | 5.4 [-4.2, 13.6] |
| MPC-obs | 94.9 [89.1, 99.0] | 34.7 [26.6, 41.4] | 20.7 [13.6, 27.5] | 73.2 [67.1, 79.0] |
| MPC-PA | 98.0 [94.4, 100.0] | 38.2 [31.2, 44.3] | 21.1 [15.0, 27.3] | 85.7 [81.7, 89.5] |
| MPC-vis | – | – | – | – |
| MPC-exact | 96.0 [91.1, 99.1] | 77.6 [72.6, 82.4] | 66.9 [59.0, 73.9] | 89.5 [85.6, 93.1] |
| MPC-T1 | – | – | 19.9 [13.5, 26.9] | – |

## rho = R(arm) / R(privileged ref) (ref: MPC-exact; pursuer: MPC-T1). H1: rho(MPC-obs) >= 0.5

| test | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| **H1** MPC-obs | 0.99 [0.94, 1.04] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.45 [0.35, 0.52] Holm p_sup 0.9 / p_rej 0.4 → **inconclusive** | 1.04 [0.78, 1.39] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.82 [0.74, 0.89] Holm p_sup 0.0004 / p_rej 1 → **supported** |
| S1 MPC-PA | 1.02 [1.00, 1.06] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.49 [0.41, 0.56] Holm p_sup 0.56 / p_rej 1 → **inconclusive** | 1.06 [0.85, 1.39] Holm p_sup 0.0004 / p_rej 1 → **supported** | 0.96 [0.90, 1.01] Holm p_sup 0.0004 / p_rej 1 → **supported** |
| X MPC-vis | – | – | – | – |
| X MPC-pos | 0.14 [0.03, 0.24] | 0.11 [0.04, 0.17] | 0.57 [0.29, 1.00] | 0.06 [-0.05, 0.15] |
| X Frozen+loom | 0.15 [0.10, 0.20] | 0.01 [-0.03, 0.04] | 0.29 [0.14, 0.53] | 0.09 [0.04, 0.14] |
| X MPC-obs vs MPC-exact | – | – | 0.31 [0.22, 0.38] | – |
| X MPC-PA vs MPC-exact | – | – | 0.32 [0.24, 0.38] | – |

## Paired differences (pts, seed means, bootstrap CI; Holm over 4 conditions)

| contrast | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| S2 moving: obs − pos | -15.0 [-18.0, -12.0] Holm 7.8e-08 → velocity estimate helps | -13.7 [-17.8, -9.6] Holm 1.1e-05 → velocity estimate helps | -4.3 [-8.0, -0.6] Holm 0.044 → velocity estimate helps | -26.3 [-30.0, -22.2] Holm 1.7e-09 → velocity estimate helps |
| S3 moving: obs − PA | +0.6 [-0.2, +1.3] Holm 0.37, TOST Holm 2.6e-05 → equivalent (+-3 pts) | +1.9 [+0.2, +3.7] Holm 0.2, TOST Holm 0.24 → inconclusive | +0.2 [-1.5, +1.9] Holm 0.83, TOST Holm 0.0074 → equivalent (+-3 pts) | +4.8 [+2.2, +7.4] Holm 0.011, TOST Holm 0.9 → hand tracker worse |
| success: MPC-obs-Frozen SNNv2 (descr.) | +18.5 [+15.5, +21.2] | +19.1 [+14.7, +23.0] | +9.2 [+6.3, +12.1] | +31.2 [+27.6, +34.4] |
| success: MPC-obs-ref (descr.) | -0.4 [-1.3, +0.6] | -22.0 [-25.0, -19.4] | -0.7 [-2.8, +1.3] | -6.9 [-9.6, -4.3] |
| success: MPC-PA-ref (descr.) | +0.2 [+0.0, +0.6] | -20.4 [-22.8, -17.8] | +0.0 [-1.9, +1.9] | -1.5 [-3.3, +0.4] |
| success: MPC-obs-MPC-pos (descr.) | +25.9 [+23.0, +28.7] | +20.2 [+15.4, +24.4] | +11.9 [+8.7, +15.0] | +38.3 [+33.7, +42.8] |

## Tracker quality (medians of per-episode medians; movers within 4 m unless noted)

| arm | metric | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|---|
| MPC-obs | recall < 2 m | 1 | 1 | 1 | 0.995 |
| MPC-obs | pos err (m) | 0.0032 | 0.00735 | 0.0034 | 0.0136 |
| MPC-obs | vel err, confirmed (m/s) | 0.0166 | 0.0393 | 0.0255 | 0.0521 |
| MPC-obs | abs closing err < 2 m (m/s) | 0 | 0.0002 | 0 | 0 |
| MPC-obs | ms / decision | 17.5 | 17.9 | 18.1 | 20.7 |
| MPC-obs | max abs(recast − obs) (m) | 0 | 0 | 0 | 0 |
| MPC-PA | recall < 2 m | 1 | 1 | 1 | 0.997 |
| MPC-PA | pos err (m) | 0.0024 | 0.0057 | 0.0026 | 0.0068 |
| MPC-PA | vel err, confirmed (m/s) | 0.012 | 0.0328 | 0.0216 | 0.0302 |
| MPC-PA | abs closing err < 2 m (m/s) | 0 | 0.0001 | 0 | 0 |
| MPC-PA | ms / decision | 17.2 | 17.4 | 17.8 | 19.5 |
| MPC-PA | max abs(recast − obs) (m) | 0 | 0 | 0 | 0 |

## Episode level (descriptive): of the env episodes where Frozen (any net) hit a mover, % where the arm did not end in a moving collision

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| MPC-exact | 97 (n 141) | 82 (n 336) | 74 (n 295) | 93 (n 288) |
| MPC-T1 | – | – | 38 (n 295) | – |
| MPC-pos | 52 (n 141) | 27 (n 336) | 33 (n 295) | 40 (n 288) |
| MPC-obs | 97 (n 141) | 48 (n 336) | 38 (n 295) | 84 (n 288) |
| MPC-PA | 99 (n 141) | 51 (n 336) | 38 (n 295) | 92 (n 288) |
| MPC-vis | – | – | – | – |
