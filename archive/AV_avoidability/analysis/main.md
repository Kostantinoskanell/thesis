# AV analysis (pre-registered; `scripts/av_analysis.py`)

prereg sha256 `90b8b00aeb1054eecf8f526749d527f563d8d206ffa6e08e1cbadff270d684ec`

## 5-way outcome split (% of episodes)

| arm | condition | n | success | moving | static | fall | timeout |
|---|---|---|---|---|---|---|---|
| Frozen SNNv2 | none | 3600 | 82.4 | 15.5 | 1.7 | 0.5 | 0.0 |
| MPC-exact | none | 1200 | 98.8 | 0.7 | 0.2 | 0.4 | 0.0 |
| MPC-pos | none | 1200 | 74.0 | 14.8 | 10.5 | 0.7 | 0.0 |
| T1 teacher | none | 1200 | 98.8 | 0.7 | 0.2 | 0.4 | 0.0 |
| A*-teacher | none | 1200 | 72.9 | 15.1 | 10.2 | 1.0 | 0.8 |
| Frozen SNNv2+loom | none | 3600 | 83.6 | 13.6 | 2.2 | 0.6 | 0.0 |
| Frozen SNNv2 | fast_movers | 3600 | 43.1 | 55.9 | 0.7 | 0.4 | 0.0 |
| MPC-exact | fast_movers | 1200 | 87.2 | 12.2 | 0.3 | 0.2 | 0.0 |
| MPC-pos | fast_movers | 1200 | 42.2 | 49.4 | 8.0 | 0.3 | 0.0 |
| T1 teacher | fast_movers | 1200 | 87.2 | 12.2 | 0.3 | 0.2 | 0.0 |
| A*-teacher | fast_movers | 1200 | 29.4 | 63.4 | 6.1 | 1.1 | 0.0 |
| Frozen SNNv2+loom | fast_movers | 3600 | 42.3 | 54.0 | 3.1 | 0.6 | 0.0 |
| Frozen SNNv2 | pursuer | 3600 | 55.0 | 43.2 | 1.5 | 0.3 | 0.0 |
| MPC-exact | pursuer | 1200 | 66.6 | 12.2 | 20.5 | 0.8 | 0.0 |
| MPC-pos | pursuer | 1200 | 52.8 | 37.8 | 8.8 | 0.6 | 0.0 |
| T1 teacher | pursuer | 1200 | 65.9 | 31.7 | 1.9 | 0.5 | 0.0 |
| A*-teacher | pursuer | 1200 | 27.2 | 64.2 | 7.8 | 0.8 | 0.0 |
| Frozen SNNv2+loom | pursuer | 3600 | 55.4 | 40.8 | 3.4 | 0.4 | 0.0 |
| MPC-T1 | pursuer | 1200 | 65.9 | 31.7 | 1.9 | 0.5 | 0.0 |
| Frozen SNNv2 | crowd | 3600 | 59.1 | 37.3 | 3.2 | 0.3 | 0.0 |
| MPC-exact | crowd | 1200 | 95.6 | 3.7 | 0.4 | 0.2 | 0.1 |
| MPC-pos | crowd | 1200 | 53.0 | 35.3 | 11.0 | 0.7 | 0.0 |
| T1 teacher | crowd | 1200 | 95.6 | 3.7 | 0.4 | 0.2 | 0.1 |
| A*-teacher | crowd | 1200 | 33.7 | 52.7 | 12.8 | 0.8 | 0.1 |
| Frozen SNNv2+loom | crowd | 3600 | 60.1 | 35.2 | 4.2 | 0.5 | 0.0 |

## Avoidable fraction R = 1 − moving(arm)/moving(Frozen) (%, seed bootstrap 95% CI)

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| MPC-exact | 95.7 [92.7, 98.3] | 78.1 [75.1, 80.9] | 71.8 [68.0, 75.5] | 90.2 [87.6, 92.6] |
| MPC-pos | 4.1 [-7.0, 14.4] | 11.6 [8.2, 15.0] | 12.4 [7.1, 17.5] | 5.3 [-1.2, 11.4] |
| T1 teacher | 95.7 [92.7, 98.3] | 78.1 [75.2, 80.9] | 26.6 [22.0, 31.2] | 90.2 [87.6, 92.6] |
| A*-teacher | 2.5 [-14.9, 18.6] | -13.5 [-18.6, -8.5] | -48.8 [-56.0, -42.2] | -41.2 [-50.6, -32.4] |
| Frozen SNNv2+loom | 12.0 [7.7, 16.4] | 3.4 [1.5, 5.3] | 5.5 [3.3, 7.6] | 5.7 [3.0, 8.5] |
| MPC-T1 | – | – | 26.6 [21.9, 31.3] | – |

## H1 — MPC-exact cuts moving collisions by ≥ 50 % relative (one-sided bootstrap, Holm over 4)

| condition | Frozen − exact Δ moving (pts) | R % [CI] | p(R ≤ 50 %) | Holm | supported |
|---|---|---|---|---|---|
| none | +14.8 [12.91, 16.7] | 95.7 [92.7, 98.3] | < 1e-4 | 0.0004 | yes |
| fast_movers | +43.6 [41.05, 46.23] | 78.1 [75.2, 80.9] | < 1e-4 | 0.0004 | yes |
| pursuer | +31.0 [28.68, 33.32] | 71.8 [68.0, 75.5] | < 1e-4 | 0.0004 | yes |
| crowd | +33.6 [31.07, 36.21] | 90.2 [87.6, 92.6] | < 1e-4 | 0.0004 | yes |

## H2 — velocity information (MPC-pos − MPC-exact, moving pts; paired t, TOST ±3, Holm over 4)

| condition | Δ [CI] | p Holm | TOST Holm | label | share of avoidability needing velocity |
|---|---|---|---|---|---|
| none | +14.2 [12.09, 16.24] | < 1e-4 | 1 | velocity helps | 95.7 % |
| fast_movers | +37.2 [34.48, 39.85] | < 1e-4 | 1 | velocity helps | 85.1 % |
| pursuer | +25.7 [22.49, 28.84] | < 1e-4 | 1 | velocity helps | 82.7 % |
| crowd | +31.7 [28.91, 34.42] | < 1e-4 | 1 | velocity helps | 94.1 % |

## H3 — teachers vs Frozen (moving pts; paired t over 40 seeds, Holm over 8)

| teacher | condition | Δ vs Frozen [CI] | p Holm | label |
|---|---|---|---|---|
| T1 teacher | none | -14.8 [-16.7, -12.91] | < 1e-4 | helps |
| T1 teacher | fast_movers | -43.6 [-46.23, -41.05] | < 1e-4 | helps |
| T1 teacher | pursuer | -11.5 [-13.79, -9.21] | < 1e-4 | helps |
| T1 teacher | crowd | -33.6 [-36.21, -31.07] | < 1e-4 | helps |
| A*-teacher | none | -0.4 [-3.13, 2.35] | 0.775 | inconclusive |
| A*-teacher | fast_movers | +7.5 [4.75, 10.31] | < 1e-4 | hurts |
| A*-teacher | pursuer | +21.1 [18.71, 23.45] | < 1e-4 | hurts |
| A*-teacher | crowd | +15.4 [12.56, 18.16] | < 1e-4 | hurts |

Pursuer: MPC-T1 (constant-velocity pursuer) − MPC-exact (pursuit law) = +19.5 [16.54, 22.46] pts moving (p < 1e-4, unadjusted).

A* − MPC-exact (moving pts): none +14.4 [11.78, 17.05]; fast_movers +51.2 [48.41, 53.93]; pursuer +52.1 [49.17, 55.0]; crowd +49.0 [46.12, 51.88]

Student gap Frozen − T1 teacher (moving pts): none +14.8 [12.91, 16.7]; fast_movers +43.6 [41.05, 46.23]; pursuer +11.5 [9.21, 13.79]; crowd +33.6 [31.07, 36.21]

## H4 (EXPLORATORY) — LiDAR looming reflex on Frozen SNN v2 (120 paired units, Holm over 8)

| outcome | condition | Δ vs Frozen [CI] | p Holm | TOST Holm | label |
|---|---|---|---|---|---|
| moving | none | -1.9 [-2.6, -1.13] | < 1e-4 | 0.00541 | helps |
| moving | fast_movers | -1.9 [-2.96, -0.81] | 0.00355 | 0.0646 | helps |
| moving | pursuer | -2.4 [-3.3, -1.42] | < 1e-4 | 0.1 | helps |
| moving | crowd | -2.1 [-3.17, -1.11] | 0.000434 | 0.1 | helps |
| success | none | +1.2 [0.53, 1.97] | 0.00355 | < 1e-4 | helps |
| success | fast_movers | -0.7 [-1.7, 0.26] | 0.296 | < 1e-4 | equivalent |
| success | pursuer | +0.4 [-0.33, 1.17] | 0.296 | < 1e-4 | equivalent |
| success | crowd | +1.0 [0.03, 2.02] | 0.13 | 0.000373 | equivalent |

Recovered share of the MPC-exact gap: none 12.6 %; fast_movers 4.3 %; pursuer 7.6 %; crowd 6.4 %

Triggers / episode: {'none': 3.59, 'fast_movers': 3.66, 'pursuer': 4.42, 'crowd': 5.31}; override fraction of decisions: {'none': 0.012, 'fast_movers': 0.047, 'pursuer': 0.025, 'crowd': 0.024}

## Success Δ vs Frozen (pts, paired)

| arm | none | fast_movers | pursuer | crowd |
|---|---|---|---|---|
| MPC-exact | +16.4 [14.43, 18.35] | +44.1 [41.32, 46.9] | +11.6 [8.98, 14.13] | +36.5 [33.98, 38.96] |
| MPC-pos | -8.4 [-10.58, -6.15] | -0.8 [-2.61, 1.0] | -2.2 [-4.92, 0.53] | -6.1 [-8.66, -3.56] |
| T1 teacher | +16.4 [14.43, 18.35] | +44.1 [41.32, 46.9] | +10.9 [8.53, 13.25] | +36.5 [33.98, 38.96] |
| A*-teacher | -9.4 [-12.23, -6.65] | -13.6 [-16.2, -11.08] | -27.8 [-29.85, -25.71] | -25.4 [-27.79, -23.1] |
| Frozen SNNv2+loom | +1.2 [0.53, 1.97] | -0.7 [-1.7, 0.26] | +0.4 [-0.33, 1.17] | +1.0 [0.03, 2.02] |

## Episode level: outcome of the arm in the env episodes where Frozen hit a mover (%)

| arm | condition | n Frozen moving | success | moving | static | fall | timeout |
|---|---|---|---|---|---|---|---|
| MPC-exact | none | 557 | 96.8 | 2.7 | 0.0 | 0.5 | 0.0 |
| MPC-pos | none | 557 | 27.6 | 58.3 | 12.9 | 1.1 | 0.0 |
| T1 teacher | none | 557 | 96.8 | 2.7 | 0.0 | 0.5 | 0.0 |
| A*-teacher | none | 557 | 58.5 | 25.1 | 14.9 | 0.4 | 1.1 |
| MPC-exact | fast_movers | 2012 | 79.5 | 19.8 | 0.6 | 0.1 | 0.0 |
| MPC-pos | fast_movers | 2012 | 14.8 | 77.6 | 7.4 | 0.3 | 0.0 |
| T1 teacher | fast_movers | 2012 | 79.5 | 19.8 | 0.6 | 0.1 | 0.0 |
| A*-teacher | fast_movers | 2012 | 15.8 | 76.2 | 6.7 | 1.3 | 0.0 |
| MPC-exact | pursuer | 1554 | 40.3 | 25.0 | 33.8 | 1.0 | 0.0 |
| MPC-pos | pursuer | 1554 | 17.2 | 74.0 | 8.2 | 0.6 | 0.0 |
| T1 teacher | pursuer | 1554 | 32.7 | 63.0 | 3.5 | 0.8 | 0.0 |
| A*-teacher | pursuer | 1554 | 4.3 | 85.6 | 9.6 | 0.5 | 0.0 |
| MPC-exact | crowd | 1343 | 93.5 | 5.5 | 0.6 | 0.2 | 0.1 |
| MPC-pos | crowd | 1343 | 22.0 | 64.6 | 12.9 | 0.5 | 0.0 |
| T1 teacher | crowd | 1343 | 93.5 | 5.5 | 0.6 | 0.2 | 0.1 |
| A*-teacher | crowd | 1343 | 17.0 | 64.8 | 17.1 | 1.2 | 0.0 |

## Anatomy of moving collisions

| arm | condition | n | side % | rear % | robot not moving toward % | source | median t |
|---|---|---|---|---|---|---|---|
| Frozen SNNv2 | none | 557 | 87.3 | 1.8 | 86.9 | {'base_mover': 557} | 8.44 |
| Frozen SNNv2 | fast_movers | 2012 | 64.6 | 16.1 | 93.8 | {'base_mover': 2012} | 7.2 |
| Frozen SNNv2 | pursuer | 1554 | 84.2 | 9.8 | 93.8 | {'pursuer': 1082, 'base_mover': 472} | 8.96 |
| Frozen SNNv2 | crowd | 1343 | 81.5 | 1.9 | 85.8 | {'shift_mover': 862, 'base_mover': 481} | 9.12 |
| MPC-exact | none | 8 | 87.5 | 0.0 | 100.0 | {'base_mover': 8} | 8.88 |
| MPC-exact | fast_movers | 147 | 60.5 | 36.1 | 91.8 | {'base_mover': 147} | 4.44 |
| MPC-exact | pursuer | 146 | 82.9 | 15.8 | 98.6 | {'pursuer': 136, 'base_mover': 10} | 18.52 |
| MPC-exact | crowd | 44 | 79.5 | 4.5 | 86.4 | {'shift_mover': 30, 'base_mover': 14} | 14.72 |
| MPC-pos | none | 178 | 95.5 | 1.7 | 94.9 | {'base_mover': 178} | 8.34 |
| MPC-pos | fast_movers | 593 | 72.7 | 15.7 | 92.9 | {'base_mover': 593} | 6.68 |
| MPC-pos | pursuer | 454 | 92.3 | 5.7 | 97.6 | {'pursuer': 307, 'base_mover': 147} | 8.52 |
| MPC-pos | crowd | 424 | 93.9 | 1.9 | 94.6 | {'shift_mover': 261, 'base_mover': 163} | 9.36 |
| A*-teacher | none | 181 | 69.1 | 8.8 | 98.3 | {'base_mover': 181} | 11.88 |
| A*-teacher | fast_movers | 761 | 53.7 | 23.5 | 94.7 | {'base_mover': 761} | 8.52 |
| A*-teacher | pursuer | 771 | 74.1 | 14.7 | 99.2 | {'pursuer': 669, 'base_mover': 102} | 11.4 |
| A*-teacher | crowd | 632 | 66.1 | 10.3 | 99.7 | {'shift_mover': 425, 'base_mover': 207} | 12.6 |
| MPC-T1 | pursuer | 380 | 93.7 | 5.0 | 98.7 | {'pursuer': 367, 'base_mover': 13} | 10.46 |

## Timing / behaviour

| arm | condition | ms / decision (median) | brake fraction | mean t to goal (s) |
|---|---|---|---|---|
| MPC-exact | none | 6.0 | 0.006 | 13.05 |
| MPC-pos | none | 5.22 | 0.003 | 11.99 |
| A*-teacher | none | 0.53 | 0.053 | 17.37 |
| Frozen SNNv2+loom | none | 0.78 | 0.005 | 12.83 |
| MPC-exact | fast_movers | 6.47 | 0.012 | 13.85 |
| MPC-pos | fast_movers | 5.53 | 0.002 | 11.41 |
| A*-teacher | fast_movers | 0.8 | 0.099 | 14.61 |
| Frozen SNNv2+loom | fast_movers | 0.79 | 0.001 | 12.14 |
| MPC-exact | pursuer | 7.8 | 0.006 | 12.34 |
| MPC-pos | pursuer | 5.83 | 0.003 | 11.28 |
| A*-teacher | pursuer | 0.77 | 0.106 | 12.23 |
| Frozen SNNv2+loom | pursuer | 0.78 | 0.002 | 11.82 |
| MPC-T1 | pursuer | 6.56 | 0.007 | 11.99 |
| MPC-exact | crowd | 6.3 | 0.023 | 14.47 |
| MPC-pos | crowd | 7.2 | 0.012 | 12.0 |
| A*-teacher | crowd | 1.14 | 0.266 | 16.4 |
| Frozen SNNv2+loom | crowd | 0.79 | 0.002 | 12.42 |
