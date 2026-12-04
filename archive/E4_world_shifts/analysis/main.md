# E4 analysis

prereg sha256 `c5b478af01998830290405a517b1b21d82d1837381d2b0acba3f904d1c20db09`, choice sha256 `43c38c05f9876c2f98ebe0f6445e5dfd4151286858df4ee4723b239ae1eb3532`; 100800 episodes. Chosen severities: fast_movers = 5 (screen 46.1 %), pursuer = 0.45 (screen 55.8 %), crowd = 9 (screen 57.9 %)

## 5-way outcome split (% of episodes, unit means; complete units)

| condition | arm | units | success | static | moving | fall | timeout (deadlock) | moving / 100 s exposed | escapes/ep |
|---|---|---|---|---|---|---|---|---|---|
| crowd | Frozen (old nets) | 60 | 23.3 | 3.6 | 70.8 | 1.4 | 0.9 (0.4) | 4.80 | 0.00 |
| crowd | Frozen | 120 | 59.1 | 3.2 | 37.3 | 0.3 | 0.0 (0.0) | 4.64 | 0.00 |
| crowd | Frozen+escape | 120 | 58.9 | 3.4 | 37.3 | 0.4 | 0.0 (0.0) | 4.65 | 0.01 |
| crowd | DR-frozen | 120 | 55.9 | 5.4 | 38.1 | 0.6 | 0.0 (0.0) | 5.03 | 0.00 |
| crowd | ThreshAdapt | 120 | 58.3 | 3.2 | 37.8 | 0.7 | 0.0 (0.0) | 4.65 | 0.00 |
| crowd | D30 gated | 120 | 59.1 | 3.1 | 37.1 | 0.6 | 0.0 (0.0) | 4.58 | 0.00 |
| crowd | D34 integral | 120 | 57.7 | 4.0 | 37.8 | 0.6 | 0.0 (0.0) | 4.39 | 0.00 |
| crowd | e-prop (old nets) | 60 | 17.3 | 13.7 | 65.4 | 2.4 | 1.2 (0.4) | 4.89 | 0.00 |
| fast_movers | Frozen (old nets) | 60 | 15.1 | 0.5 | 82.4 | 1.8 | 0.2 (0.1) | 8.26 | 0.00 |
| fast_movers | Frozen | 120 | 43.1 | 0.7 | 55.9 | 0.4 | 0.0 (0.0) | 8.82 | 0.00 |
| fast_movers | Frozen+escape | 120 | 43.1 | 0.6 | 55.9 | 0.4 | 0.0 (0.0) | 8.83 | 0.00 |
| fast_movers | DR-frozen | 120 | 43.4 | 1.6 | 54.6 | 0.3 | 0.0 (0.0) | 8.87 | 0.00 |
| fast_movers | ThreshAdapt | 120 | 44.1 | 1.0 | 54.6 | 0.3 | 0.0 (0.0) | 8.30 | 0.00 |
| fast_movers | D30 gated | 120 | 43.4 | 1.0 | 55.3 | 0.3 | 0.0 (0.0) | 8.49 | 0.00 |
| fast_movers | D34 integral | 120 | 42.5 | 1.2 | 55.8 | 0.5 | 0.0 (0.0) | 8.40 | 0.00 |
| fast_movers | e-prop (old nets) | 60 | 13.7 | 8.6 | 76.1 | 1.2 | 0.4 (0.2) | 7.63 | 0.00 |
| none | Frozen (old nets) | 60 | 48.3 | 4.2 | 32.1 | 2.7 | 12.7 (5.9) | 1.32 | 0.00 |
| none | Frozen | 120 | 82.4 | 1.7 | 15.5 | 0.5 | 0.0 (0.0) | 1.74 | 0.00 |
| none | Frozen+escape | 120 | 82.4 | 1.7 | 15.3 | 0.5 | 0.0 (0.0) | 1.73 | 0.01 |
| none | DR-frozen | 120 | 79.5 | 2.9 | 17.1 | 0.5 | 0.0 (0.0) | 2.00 | 0.00 |
| none | ThreshAdapt | 120 | 81.6 | 2.1 | 16.0 | 0.3 | 0.0 (0.0) | 1.79 | 0.00 |
| none | D30 gated | 120 | 82.2 | 1.6 | 15.8 | 0.4 | 0.0 (0.0) | 1.78 | 0.00 |
| none | D34 integral | 120 | 81.6 | 2.1 | 15.6 | 0.5 | 0.1 (0.0) | 1.65 | 0.00 |
| none | e-prop (old nets) | 60 | 48.9 | 10.9 | 29.0 | 3.3 | 7.9 (2.3) | 1.36 | 0.00 |
| pursuer | Frozen (old nets) | 60 | 11.8 | 1.7 | 85.4 | 1.1 | 0.0 (0.0) | 9.42 | 0.00 |
| pursuer | Frozen | 120 | 55.0 | 1.5 | 43.2 | 0.3 | 0.0 (0.0) | 5.87 | 0.00 |
| pursuer | Frozen+escape | 120 | 55.1 | 1.6 | 43.0 | 0.4 | 0.0 (0.0) | 5.86 | 0.00 |
| pursuer | DR-frozen | 120 | 54.2 | 3.2 | 42.1 | 0.4 | 0.0 (0.0) | 5.85 | 0.00 |
| pursuer | ThreshAdapt | 120 | 55.3 | 1.6 | 42.7 | 0.4 | 0.0 (0.0) | 5.67 | 0.00 |
| pursuer | D30 gated | 120 | 55.4 | 1.5 | 42.9 | 0.3 | 0.0 (0.0) | 5.75 | 0.00 |
| pursuer | D34 integral | 120 | 53.4 | 1.8 | 44.5 | 0.3 | 0.0 (0.0) | 5.84 | 0.00 |
| pursuer | e-prop (old nets) | 60 | 11.1 | 11.0 | 76.4 | 1.5 | 0.0 (0.0) | 8.55 | 0.00 |

## Primary: Δ success vs Frozen (Holm over 18; TOST ±5 Holm over the same)

| shift | arm | n | Δ success [95 % CI] | p (Holm) | TOST p (Holm) | Wilcoxon p | vs DR-frozen | MDE80 | label | adapts (R4) |
|---|---|---|---|---|---|---|---|---|---|---|
| fast_movers | ThreshAdapt | 120 | +1.1 [-0.1, +2.2] | 0.082 (1.000) | <1e-4 (<1e-4) | 0.146 | +0.7 | 2.3 | **equivalent** | no |
| fast_movers | D30 gated | 120 | +0.4 [-0.6, +1.4] | 0.479 (1.000) | <1e-4 (<1e-4) | 0.685 | +0.0 | 1.9 | **equivalent** | no |
| fast_movers | D34 integral | 120 | -0.6 [-1.7, +0.6] | 0.328 (1.000) | <1e-4 (<1e-4) | 0.400 | -0.9 | 2.3 | **equivalent** | no |
| fast_movers | Frozen+escape | 120 | +0.0 [+0.0, +0.0] | 1.000 (1.000) | <1e-4 (<1e-4) | 1.000 | — | 0.0 | **equivalent** | — |
| fast_movers | DR-frozen | 120 | +0.4 [-0.8, +1.6] | 0.559 (1.000) | <1e-4 (<1e-4) | 0.534 | — | 2.4 | **equivalent** | — |
| fast_movers | e-prop (old nets) | 60 | -1.4 [-3.4, +0.6] | 0.175 (1.000) | 0.0006 (0.0019) | 0.171 | — | 4.0 | **equivalent** | no |
| pursuer | ThreshAdapt | 120 | +0.3 [-0.9, +1.3] | 0.655 (1.000) | <1e-4 (<1e-4) | 0.757 | +1.1 | 2.1 | **equivalent** | no |
| pursuer | D30 gated | 120 | +0.3 [-0.7, +1.3] | 0.512 (1.000) | <1e-4 (<1e-4) | 0.328 | +1.1 | 1.9 | **equivalent** | no |
| pursuer | D34 integral | 120 | -1.7 [-3.1, -0.4] | 0.017 (0.253) | <1e-4 (<1e-4) | 0.023 | -0.9 | 2.6 | **equivalent** | no |
| pursuer | Frozen+escape | 120 | +0.0 [-0.1, +0.1] | 0.566 (1.000) | <1e-4 (<1e-4) | 0.564 | — | 0.2 | **equivalent** | — |
| pursuer | DR-frozen | 120 | -0.8 [-2.0, +0.4] | 0.190 (1.000) | <1e-4 (<1e-4) | 0.237 | — | 2.3 | **equivalent** | — |
| pursuer | e-prop (old nets) | 60 | -0.7 [-2.9, +1.4] | 0.511 (1.000) | 0.0001 (0.0005) | 0.632 | — | 4.2 | **equivalent** | no |
| crowd | ThreshAdapt | 120 | -0.8 [-2.0, +0.5] | 0.226 (1.000) | <1e-4 (<1e-4) | 0.193 | +2.4 | 2.5 | **equivalent** | no |
| crowd | D30 gated | 120 | -0.0 [-1.2, +1.2] | 1.000 (1.000) | <1e-4 (<1e-4) | 0.997 | +3.2 | 2.3 | **equivalent** | no |
| crowd | D34 integral | 120 | -1.4 [-2.8, -0.1] | 0.044 (0.621) | <1e-4 (<1e-4) | 0.037 | +1.8 | 2.7 | **equivalent** | no |
| crowd | Frozen+escape | 120 | -0.2 [-0.3, -0.1] | 0.014 (0.219) | <1e-4 (<1e-4) | 0.024 | — | 0.3 | **equivalent** | — |
| crowd | DR-frozen | 120 | -3.2 [-4.6, -1.7] | <1e-4 (0.0008) | 0.0093 (0.019) | <1e-4 | — | 2.9 | **hurts** | — |
| crowd | e-prop (old nets) | 60 | -5.9 [-8.0, -3.8] | <1e-4 (<1e-4) | 0.806 (0.806) | <1e-4 | — | 4.2 | **hurts** | no |

**H1′ (E4) verdict: STRONGLY SUPPORTED**

## HB1: Frozen moving collisions, shift − none (Holm over 3 per measure)

| shift | measure | Frozen shift | Frozen none | Δ [95 % CI] | p (Holm) |
|---|---|---|---|---|---|
| fast_movers | moving | 55.89 | 15.47 | +40.42 [+38.69, +42.17] | <1e-4 (<1e-4) |
| fast_movers | moving_per100s | 8.82 | 1.74 | +7.08 [+6.71, +7.47] | <1e-4 (<1e-4) |
| pursuer | moving | 43.17 | 15.47 | +27.69 [+26.39, +28.97] | <1e-4 (<1e-4) |
| pursuer | moving_per100s | 5.87 | 1.74 | +4.13 [+3.92, +4.34] | <1e-4 (<1e-4) |
| crowd | moving | 37.31 | 15.47 | +21.83 [+20.25, +23.47] | <1e-4 (<1e-4) |
| crowd | moving_per100s | 4.64 | 1.74 | +2.90 [+2.68, +3.12] | <1e-4 (<1e-4) |

**HB1 verdict: SUPPORTED**

## HB2: Δ moving-collision % vs Frozen (TOST ±5 and t, Holm over 24)

| condition | arm | Δ moving [95 % CI] | p (Holm) | TOST p (Holm) | label |
|---|---|---|---|---|---|
| fast_movers | ThreshAdapt | -1.3 [-2.5, -0.2] | 0.028 (0.479) | <1e-4 (<1e-4) | equivalent |
| fast_movers | D30 gated | -0.6 [-1.6, +0.4] | 0.240 (1.000) | <1e-4 (<1e-4) | equivalent |
| fast_movers | D34 integral | -0.1 [-1.2, +1.0] | 0.883 (1.000) | <1e-4 (<1e-4) | equivalent |
| fast_movers | Frozen+escape | +0.0 [+0.0, +0.1] | 0.319 (1.000) | <1e-4 (<1e-4) | equivalent |
| fast_movers | DR-frozen | -1.2 [-2.4, -0.0] | 0.049 (0.730) | <1e-4 (<1e-4) | equivalent |
| fast_movers | e-prop (old nets) | -6.3 [-8.8, -3.8] | <1e-4 (0.0003) | 0.834 (1.000) | moves floor (fewer) |
| pursuer | ThreshAdapt | -0.4 [-1.5, +0.6] | 0.400 (1.000) | <1e-4 (<1e-4) | equivalent |
| pursuer | D30 gated | -0.3 [-1.2, +0.7] | 0.530 (1.000) | <1e-4 (<1e-4) | equivalent |
| pursuer | D34 integral | +1.4 [+0.1, +2.7] | 0.036 (0.570) | <1e-4 (<1e-4) | equivalent |
| pursuer | Frozen+escape | -0.2 [-0.3, -0.1] | 0.014 (0.260) | <1e-4 (<1e-4) | equivalent |
| pursuer | DR-frozen | -1.0 [-2.1, +0.1] | 0.083 (1.000) | <1e-4 (<1e-4) | equivalent |
| pursuer | e-prop (old nets) | -9.0 [-11.7, -6.3] | <1e-4 (<1e-4) | 0.997 (1.000) | moves floor (fewer) |
| crowd | ThreshAdapt | +0.4 [-0.9, +1.8] | 0.529 (1.000) | <1e-4 (<1e-4) | equivalent |
| crowd | D30 gated | -0.2 [-1.4, +1.1] | 0.788 (1.000) | <1e-4 (<1e-4) | equivalent |
| crowd | D34 integral | +0.5 [-0.9, +1.9] | 0.508 (1.000) | <1e-4 (<1e-4) | equivalent |
| crowd | Frozen+escape | +0.0 [-0.1, +0.1] | 0.566 (1.000) | <1e-4 (<1e-4) | equivalent |
| crowd | DR-frozen | +0.8 [-0.7, +2.3] | 0.285 (1.000) | <1e-4 (<1e-4) | equivalent |
| crowd | e-prop (old nets) | -5.4 [-8.1, -2.9] | 0.0002 (0.0036) | 0.628 (1.000) | moves floor (fewer) |
| none | ThreshAdapt | +0.5 [-0.5, +1.5] | 0.311 (1.000) | <1e-4 (<1e-4) | equivalent |
| none | D30 gated | +0.3 [-0.6, +1.3] | 0.501 (1.000) | <1e-4 (<1e-4) | equivalent |
| none | D34 integral | +0.1 [-0.8, +1.1] | 0.783 (1.000) | <1e-4 (<1e-4) | equivalent |
| none | Frozen+escape | -0.2 [-0.3, -0.1] | 0.014 (0.260) | <1e-4 (<1e-4) | equivalent |
| none | DR-frozen | +1.6 [+0.6, +2.7] | 0.0020 (0.042) | <1e-4 (<1e-4) | moves floor (more) |
| none | e-prop (old nets) | -3.1 [-5.4, -0.8] | 0.012 (0.238) | 0.060 (0.241) | inconclusive |

**HB2 verdict: NOT SUPPORTED: e-prop (old nets) fast_movers moves floor (fewer); e-prop (old nets) pursuer moves floor (fewer); e-prop (old nets) crowd moves floor (fewer); e-prop (old nets) none inconclusive**

## Secondary: 5-way Δ vs Frozen (pts; unadjusted)

| condition | arm | Δ success | Δ static | Δ moving | Δ fall | Δ timeout | Δ deadlock TO | Δ wandering TO |
|---|---|---|---|---|---|---|---|---|
| fast_movers | ThreshAdapt | +1.1 | +0.3 | -1.3 | -0.1 | +0.0 | +0.0 | +0.0 |
| fast_movers | D30 gated | +0.4 | +0.3 | -0.6 | -0.1 | +0.0 | +0.0 | +0.0 |
| fast_movers | D34 integral | -0.6 | +0.6 | -0.1 | +0.1 | +0.0 | +0.0 | +0.0 |
| fast_movers | Frozen+escape | +0.0 | -0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| fast_movers | DR-frozen | +0.4 | +0.9 | -1.2 | -0.1 | +0.0 | +0.0 | +0.0 |
| fast_movers | e-prop (old nets) | -1.4 | +8.1 | -6.3 | -0.6 | +0.3 | +0.1 | +0.2 |
| pursuer | ThreshAdapt | +0.3 | +0.1 | -0.4 | +0.1 | +0.0 | +0.0 | +0.0 |
| pursuer | D30 gated | +0.3 | -0.0 | -0.3 | +0.0 | +0.0 | +0.0 | +0.0 |
| pursuer | D34 integral | -1.7 | +0.3 | +1.4 | -0.0 | +0.0 | +0.0 | +0.0 |
| pursuer | Frozen+escape | +0.0 | +0.1 | -0.2 | +0.1 | +0.0 | +0.0 | +0.0 |
| pursuer | DR-frozen | -0.8 | +1.8 | -1.0 | +0.1 | +0.0 | +0.0 | +0.0 |
| pursuer | e-prop (old nets) | -0.7 | +9.3 | -9.0 | +0.4 | +0.0 | +0.0 | +0.0 |
| crowd | ThreshAdapt | -0.8 | -0.0 | +0.4 | +0.4 | +0.0 | +0.0 | +0.0 |
| crowd | D30 gated | -0.0 | -0.1 | -0.2 | +0.3 | +0.0 | +0.0 | +0.0 |
| crowd | D34 integral | -1.4 | +0.7 | +0.5 | +0.2 | +0.0 | +0.0 | +0.0 |
| crowd | Frozen+escape | -0.2 | +0.1 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| crowd | DR-frozen | -3.2 | +2.1 | +0.8 | +0.2 | +0.0 | +0.0 | +0.0 |
| crowd | e-prop (old nets) | -5.9 | +10.1 | -5.4 | +0.9 | +0.3 | -0.1 | +0.4 |
| none | ThreshAdapt | -0.8 | +0.4 | +0.5 | -0.2 | +0.0 | +0.0 | +0.0 |
| none | D30 gated | -0.1 | -0.1 | +0.3 | -0.1 | +0.0 | +0.0 | +0.0 |
| none | D34 integral | -0.8 | +0.5 | +0.1 | +0.0 | +0.1 | +0.0 | +0.1 |
| none | Frozen+escape | +0.1 | +0.1 | -0.2 | +0.0 | +0.0 | +0.0 | +0.0 |
| none | DR-frozen | -2.9 | +1.2 | +1.6 | +0.0 | +0.0 | +0.0 | +0.0 |
| none | e-prop (old nets) | +0.6 | +6.7 | -3.1 | +0.6 | -4.7 | -3.7 | -1.1 |

## Secondary: shift-specific effect (arm − Frozen | shift) − (arm − Frozen | none), unadjusted

| shift | arm | n | Δ [95 % CI] | p |
|---|---|---|---|---|
| fast_movers | ThreshAdapt | 120 | +1.8 [+0.2, +3.6] | 0.036 |
| fast_movers | D30 gated | 120 | +0.5 [-0.9, +1.8] | 0.468 |
| fast_movers | D34 integral | 120 | +0.2 [-1.4, +1.7] | 0.809 |
| fast_movers | Frozen+escape | 120 | -0.1 [-0.2, +0.1] | 0.319 |
| fast_movers | DR-frozen | 120 | +3.3 [+1.7, +4.8] | <1e-4 |
| fast_movers | e-prop (old nets) | 60 | -2.1 [-5.0, +0.9] | 0.183 |
| pursuer | ThreshAdapt | 120 | +1.0 [-0.5, +2.5] | 0.186 |
| pursuer | D30 gated | 120 | +0.5 [-0.9, +1.7] | 0.485 |
| pursuer | D34 integral | 120 | -0.9 [-2.6, +0.8] | 0.305 |
| pursuer | Frozen+escape | 120 | -0.1 [-0.2, +0.1] | 0.529 |
| pursuer | DR-frozen | 120 | +2.1 [+0.7, +3.4] | 0.0033 |
| pursuer | e-prop (old nets) | 60 | -1.3 [-4.7, +2.3] | 0.454 |
| crowd | ThreshAdapt | 120 | -0.0 [-1.7, +1.6] | 1.000 |
| crowd | D30 gated | 120 | +0.1 [-1.5, +1.7] | 0.866 |
| crowd | D34 integral | 120 | -0.7 [-2.5, +1.1] | 0.462 |
| crowd | Frozen+escape | 120 | -0.2 [-0.5, -0.1] | 0.019 |
| crowd | DR-frozen | 120 | -0.3 [-2.0, +1.5] | 0.732 |
| crowd | e-prop (old nets) | 60 | -6.6 [-10.1, -3.1] | 0.0006 |

## Problem B anatomy (moving collisions; descriptive)

| condition | arm | n | share of failures | source | side / front / rear | mover ran into robot | median t after onset (s) |
|---|---|---|---|---|---|---|---|
| crowd | Frozen (old nets) | 1275 | 92 % | shift_mover 911, base_mover 364 | 65 / 26 / 9 % | 94 % | 10.8 |
| crowd | Frozen | 1343 | 91 % | shift_mover 862, base_mover 481 | 82 / 17 / 2 % | 83 % | 6.1 |
| crowd | Frozen+escape | 1344 | 91 % | shift_mover 862, base_mover 482 | 82 / 17 / 2 % | 83 % | 6.1 |
| crowd | DR-frozen | 1373 | 87 % | shift_mover 830, base_mover 543 | 76 / 22 / 2 % | 80 % | 5.7 |
| crowd | ThreshAdapt | 1359 | 91 % | shift_mover 885, base_mover 474 | 84 / 15 / 2 % | 83 % | 6.3 |
| crowd | D30 gated | 1337 | 91 % | shift_mover 851, base_mover 486 | 81 / 17 / 2 % | 83 % | 6.3 |
| crowd | D34 integral | 1360 | 89 % | shift_mover 871, base_mover 489 | 81 / 15 / 4 % | 86 % | 6.6 |
| crowd | e-prop (old nets) | 1177 | 79 % | shift_mover 820, base_mover 357 | 68 / 24 / 8 % | 90 % | 10.3 |
| fast_movers | Frozen (old nets) | 1483 | 97 % | base_mover 1483 | 56 / 22 / 22 % | 93 % | 6.2 |
| fast_movers | Frozen | 2012 | 98 % | base_mover 2012 | 65 / 19 / 16 % | 92 % | 4.2 |
| fast_movers | Frozen+escape | 2013 | 98 % | base_mover 2013 | 65 / 19 / 16 % | 92 % | 4.2 |
| fast_movers | DR-frozen | 1967 | 97 % | base_mover 1967 | 63 / 21 / 16 % | 91 % | 4.0 |
| fast_movers | ThreshAdapt | 1964 | 98 % | base_mover 1964 | 66 / 17 / 16 % | 92 % | 4.2 |
| fast_movers | D30 gated | 1990 | 98 % | base_mover 1990 | 65 / 18 / 17 % | 91 % | 4.3 |
| fast_movers | D34 integral | 2009 | 97 % | base_mover 2009 | 66 / 18 / 16 % | 92 % | 4.3 |
| fast_movers | e-prop (old nets) | 1370 | 88 % | base_mover 1370 | 54 / 25 / 21 % | 92 % | 6.7 |
| none | Frozen (old nets) | 578 | 62 % | base_mover 578 | 68 / 20 / 12 % | 93 % | 14.7 |
| none | Frozen | 557 | 88 % | base_mover 557 | 87 / 11 / 2 % | 85 % | 5.4 |
| none | Frozen+escape | 551 | 87 % | base_mover 551 | 87 / 11 / 2 % | 85 % | 5.4 |
| none | DR-frozen | 616 | 83 % | base_mover 616 | 82 / 16 / 1 % | 85 % | 5.3 |
| none | ThreshAdapt | 576 | 87 % | base_mover 576 | 86 / 12 / 2 % | 84 % | 5.6 |
| none | D30 gated | 569 | 89 % | base_mover 569 | 86 / 12 / 2 % | 85 % | 5.4 |
| none | D34 integral | 562 | 85 % | base_mover 562 | 86 / 12 / 2 % | 87 % | 5.7 |
| none | e-prop (old nets) | 522 | 57 % | base_mover 522 | 73 / 17 / 9 % | 94 % | 13.0 |
| pursuer | Frozen (old nets) | 1538 | 97 % | pursuer 1341, base_mover 197 | 67 / 13 / 20 % | 98 % | 8.2 |
| pursuer | Frozen | 1554 | 96 % | pursuer 1082, base_mover 472 | 84 / 6 / 10 % | 93 % | 6.0 |
| pursuer | Frozen+escape | 1548 | 96 % | pursuer 1078, base_mover 470 | 84 / 6 / 10 % | 93 % | 5.9 |
| pursuer | DR-frozen | 1517 | 92 % | pursuer 1004, base_mover 513 | 81 / 11 / 8 % | 92 % | 5.7 |
| pursuer | ThreshAdapt | 1538 | 96 % | pursuer 1080, base_mover 458 | 85 / 5 / 9 % | 93 % | 6.0 |
| pursuer | D30 gated | 1543 | 96 % | pursuer 1071, base_mover 472 | 83 / 6 / 11 % | 93 % | 5.9 |
| pursuer | D34 integral | 1603 | 95 % | pursuer 1145, base_mover 458 | 82 / 7 / 11 % | 94 % | 6.0 |
| pursuer | e-prop (old nets) | 1376 | 86 % | pursuer 1152, base_mover 224 | 67 / 13 / 20 % | 96 % | 8.1 |

## Per-net Δ success (sign check)

| shift | arm | net 0 | net 1 | net 2 |
|---|---|---|---|---|
| fast_movers | ThreshAdapt | -0.2 | +1.9 | +1.5 |
| fast_movers | D30 gated | +0.2 | +0.6 | +0.3 |
| fast_movers | D34 integral | -0.6 | -0.3 | -0.8 |
| fast_movers | Frozen+escape | +0.0 | +0.0 | +0.0 |
| fast_movers | DR-frozen | +2.1 | +1.2 | -2.2 |
| fast_movers | e-prop (old nets) | +0.3 | -0.7 | -4.0 |
| pursuer | ThreshAdapt | +0.0 | -0.4 | +1.2 |
| pursuer | D30 gated | -0.2 | +0.1 | +1.2 |
| pursuer | D34 integral | -1.8 | -2.3 | -0.8 |
| pursuer | Frozen+escape | +0.0 | +0.1 | +0.0 |
| pursuer | DR-frozen | -0.1 | +0.6 | -2.9 |
| pursuer | e-prop (old nets) | -2.2 | -1.0 | +1.0 |
| crowd | ThreshAdapt | -1.0 | -0.9 | -0.4 |
| crowd | D30 gated | +1.2 | -0.5 | -0.8 |
| crowd | D34 integral | -1.0 | -2.0 | -1.3 |
| crowd | Frozen+escape | -0.2 | +0.0 | -0.3 |
| crowd | DR-frozen | -2.6 | -2.1 | -4.9 |
| crowd | e-prop (old nets) | -6.8 | -4.2 | -6.8 |
