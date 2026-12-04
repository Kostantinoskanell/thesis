# M12p main analysis (n = 20 seeds x 3 nets x 30 eps per SNN arm; T1 20 x 30)

## 5-way outcome split (% of episodes: success / moving / static / fall / timeout)

| arm | none | fast_movers | crowd | pursuer |
|---|---|---|---|---|
| Frozen SNNv2 | 82.7 / 14.9 / 1.8 / 0.6 / 0.0 | 43.0 / 55.7 / 1.1 / 0.2 / 0.0 | 60.3 / 36.3 / 3.1 / 0.3 / 0.0 | 54.5 / 43.8 / 1.4 / 0.3 / 0.0 |
| Motion SNNv2@M12p | 80.3 / 16.1 / 2.8 / 0.7 / 0.0 | 43.9 / 53.9 / 1.8 / 0.3 / 0.0 | 58.2 / 36.4 / 4.8 / 0.6 / 0.0 | 55.2 / 41.5 / 2.9 / 0.4 / 0.0 |
| Frozen SNNv2@M12p-ctrl | 81.6 / 15.9 / 1.9 / 0.6 / 0.1 | 43.4 / 54.9 / 0.9 / 0.8 / 0.0 | 59.2 / 37.1 / 3.2 / 0.5 / 0.0 | 54.8 / 42.8 / 2.1 / 0.3 / 0.0 |
| T1 | 98.3 / 1.2 / 0.0 / 0.5 / 0.0 | 88.3 / 10.8 / 0.5 / 0.3 / 0.0 | 95.5 / 4.0 / 0.2 / 0.3 / 0.0 | 63.7 / 33.5 / 2.2 / 0.7 / 0.0 |

## Gap closed on moving % (Frozen -> T1), seed bootstrap 95 % CI

| cond | Frozen - T1 (pts) | motion G % | control G % |
|---|---|---|---|
| none | 13.7 | -8.9 [-22.8, 1.3] | -7.3 [-16.4, 0.8] |
| fast_movers | 44.9 | 4.1 [0.8, 7.0] | 1.9 [-1.2, 4.8] |
| crowd | 32.3 | -0.2 [-6.9, 5.8] | -2.2 [-7.6, 3.0] |
| pursuer | 10.3 | 22.6 [8.4, 39.3] | 10.2 [-4.2, 24.5] |

## Primary contrasts (Holm within family)

| cond | contrast | metric | delta (pts) [95 % CI] | p | p Holm | verdict |
|---|---|---|---|---|---|---|
| none | motion - Frozen | moving | +1.22 [-0.22, +2.78] | 0.14 | 0.82 | n.s. |
| none | motion - Frozen | success | -2.39 [-3.83, -1.00] | 0.005 | 0.045 | hurts |
| none | motion - control | moving | +0.22 [-1.33, +1.78] | 0.79 | 1 | n.s. |
| fast_movers | motion - Frozen | moving | -1.83 [-3.17, -0.39] | 0.021 | 0.15 | n.s. |
| fast_movers | motion - Frozen | success | +0.94 [-0.44, +2.28] | 0.21 | 1 | n.s. |
| fast_movers | motion - control | moving | -1.00 [-2.67, +0.72] | 0.27 | 1 | n.s. |
| crowd | motion - Frozen | moving | +0.06 [-1.94, +2.22] | 0.96 | 1 | n.s. |
| crowd | motion - Frozen | success | -2.06 [-3.56, -0.56] | 0.017 | 0.14 | n.s. |
| crowd | motion - control | moving | -0.67 [-3.00, +1.72] | 0.6 | 1 | n.s. |

## Secondary contrasts (Holm within family)

| cond | contrast | metric | delta (pts) [95 % CI] | p | p Holm | verdict |
|---|---|---|---|---|---|---|
| none | motion - Frozen | static | +1.06 [+0.44, +1.72] | 0.0055 | 0.066 | n.s. |
| none | motion - control | static | +0.94 [+0.22, +1.67] | 0.023 | 0.17 | n.s. |
| none | motion - control | success | -1.22 [-3.00, +0.50] | 0.2 | 1 | n.s. |
| fast_movers | motion - Frozen | static | +0.78 [+0.17, +1.33] | 0.019 | 0.17 | n.s. |
| fast_movers | motion - control | static | +0.89 [+0.33, +1.50] | 0.0075 | 0.083 | n.s. |
| fast_movers | motion - control | success | +0.56 [-1.11, +2.17] | 0.53 | 1 | n.s. |
| crowd | motion - Frozen | static | +1.72 [+0.72, +2.67] | 0.003 | 0.039 | hurts |
| crowd | motion - control | static | +1.61 [+0.39, +2.78] | 0.019 | 0.17 | n.s. |
| crowd | motion - control | success | -1.00 [-3.17, +1.22] | 0.4 | 1 | n.s. |
| pursuer | motion - Frozen | moving | -2.33 [-3.72, -0.78] | 0.0078 | 0.083 | n.s. |
| pursuer | motion - Frozen | success | +0.67 [-0.61, +1.83] | 0.31 | 1 | n.s. |
| pursuer | motion - control | moving | -1.28 [-3.22, +0.67] | 0.22 | 1 | n.s. |
| pursuer | motion - control | success | +0.33 [-1.22, +1.89] | 0.68 | 1 | n.s. |

## Descriptive contrasts

| cond | contrast | metric | delta [95 % CI] | p |
|---|---|---|---|---|
| none | control - Frozen | moving | +1.00 [-0.11, +2.06] | 0.095 |
| none | control - Frozen | success | -1.17 [-2.72, +0.44] | 0.18 |
| none | control - Frozen | static | +0.11 [-0.61, +0.89] | 0.78 |
| none | motion - T1 | moving | +14.94 [+12.44, +17.72] | 1.4e-09 |
| none | motion - T1 | success | -18.00 [-20.78, -15.56] | 4.6e-11 |
| fast_movers | control - Frozen | moving | -0.83 [-2.17, +0.50] | 0.25 |
| fast_movers | control - Frozen | success | +0.39 [-1.11, +1.83] | 0.61 |
| fast_movers | control - Frozen | static | -0.11 [-0.61, +0.39] | 0.68 |
| fast_movers | motion - T1 | moving | +43.06 [+39.67, +46.83] | 1.9e-15 |
| fast_movers | motion - T1 | success | -44.39 [-48.06, -41.00] | 1.1e-15 |
| crowd | control - Frozen | moving | +0.72 [-0.94, +2.44] | 0.43 |
| crowd | control - Frozen | success | -1.06 [-3.06, +0.78] | 0.31 |
| crowd | control - Frozen | static | +0.11 [-0.50, +0.72] | 0.73 |
| crowd | motion - T1 | moving | +32.39 [+28.78, +36.11] | 4e-13 |
| crowd | motion - T1 | success | -37.28 [-40.56, -34.06] | 5.2e-15 |
| pursuer | control - Frozen | moving | -1.06 [-2.44, +0.39] | 0.17 |
| pursuer | control - Frozen | success | +0.33 [-0.83, +1.50] | 0.59 |
| pursuer | control - Frozen | static | +0.67 [-0.06, +1.33] | 0.09 |
| pursuer | motion - T1 | moving | +8.00 [+4.67, +11.28] | 0.00017 |
| pursuer | motion - T1 | success | -8.50 [-11.33, -5.61] | 1.8e-05 |

## No-shift non-inferiority on success (margin -3 pts, one-sided alpha 0.05)

* motion - Frozen: delta -2.39, 90 % lower bound -3.69, p 0.21 -> not shown non-inferior
* control - Frozen: delta -1.17, 90 % lower bound -2.62, p 0.021 -> NON-INFERIOR

## Per net (success / moving / static %)

| cond | net | Frozen | motion | control |
|---|---|---|---|---|
| none | 0 | 83.8 / 14.7 / 1.0 | 80.2 / 16.3 / 3.2 | 80.7 / 17.3 / 1.8 |
| none | 1 | 81.8 / 15.8 / 1.8 | 82.2 / 15.7 / 1.2 | 81.7 / 15.5 / 2.2 |
| none | 2 | 82.5 / 14.2 / 2.5 | 78.7 / 16.3 / 4.2 | 82.3 / 14.8 / 1.7 |
| fast_movers | 0 | 42.8 / 56.2 / 0.5 | 44.0 / 54.0 / 1.3 | 43.0 / 56.0 / 0.5 |
| fast_movers | 1 | 44.0 / 54.3 / 1.5 | 44.2 / 53.7 / 1.8 | 44.5 / 54.2 / 1.0 |
| fast_movers | 2 | 42.2 / 56.7 / 1.2 | 43.7 / 54.0 / 2.3 | 42.7 / 54.5 / 1.3 |
| crowd | 0 | 60.5 / 37.7 / 1.3 | 59.0 / 35.2 / 4.8 | 59.0 / 37.5 / 3.0 |
| crowd | 1 | 60.0 / 36.2 / 3.7 | 59.2 / 37.5 / 3.2 | 59.3 / 36.8 / 3.5 |
| crowd | 2 | 60.3 / 35.2 / 4.3 | 56.5 / 36.5 / 6.5 | 59.3 / 36.8 / 3.2 |
| pursuer | 0 | 55.2 / 43.5 / 1.2 | 54.3 / 43.3 / 1.8 | 53.5 / 44.3 / 2.0 |
| pursuer | 1 | 53.7 / 45.0 / 1.3 | 57.7 / 39.7 / 2.3 | 56.0 / 41.0 / 2.5 |
| pursuer | 2 | 54.7 / 43.0 / 1.7 | 53.5 / 41.5 / 4.7 | 55.0 / 43.0 / 1.7 |

## Mean hidden spike rate (last weightlog row per unit, cumulative over the unit)

* none: Motion SNNv2@M12p 0.0448 (60 units), Frozen SNNv2@M12p-ctrl 0.0461 (60 units)
* fast_movers: Motion SNNv2@M12p 0.0445 (60 units), Frozen SNNv2@M12p-ctrl 0.0459 (60 units)
* crowd: Motion SNNv2@M12p 0.0477 (60 units), Frozen SNNv2@M12p-ctrl 0.0496 (60 units)
* pursuer: Motion SNNv2@M12p 0.0456 (60 units), Frozen SNNv2@M12p-ctrl 0.0470 (60 units)
