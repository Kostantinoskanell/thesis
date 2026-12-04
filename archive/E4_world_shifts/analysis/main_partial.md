# E4 analysis (PARTIAL, interim)

prereg sha256 `c5b478af01998830290405a517b1b21d82d1837381d2b0acba3f904d1c20db09`, choice sha256 `43c38c05f9876c2f98ebe0f6445e5dfd4151286858df4ee4723b239ae1eb3532`; 1410 episodes. Chosen severities: fast_movers = 5 (screen 46.1 %), pursuer = 0.45 (screen 55.8 %), crowd = 9 (screen 57.9 %)

## 5-way outcome split (% of episodes, unit means; complete units)

| condition | arm | units | success | static | moving | fall | timeout (deadlock) | moving / 100 s exposed | escapes/ep |
|---|---|---|---|---|---|---|---|---|---|
| crowd | Frozen | 2 | 68.3 | 3.3 | 28.3 | 0.0 | 0.0 (0.0) | 3.38 | 0.00 |
| crowd | Frozen+escape | 2 | 68.3 | 3.3 | 28.3 | 0.0 | 0.0 (0.0) | 3.38 | 0.00 |
| crowd | DR-frozen | 1 | 66.7 | 3.3 | 30.0 | 0.0 | 0.0 (0.0) | 3.50 | 0.00 |
| crowd | ThreshAdapt | 2 | 66.7 | 6.7 | 25.0 | 1.7 | 0.0 (0.0) | 2.83 | 0.00 |
| crowd | D30 gated | 2 | 65.0 | 8.3 | 26.7 | 0.0 | 0.0 (0.0) | 3.01 | 0.00 |
| crowd | D34 integral | 2 | 66.7 | 6.7 | 26.7 | 0.0 | 0.0 (0.0) | 3.23 | 0.00 |
| fast_movers | Frozen | 3 | 53.3 | 0.0 | 46.7 | 0.0 | 0.0 (0.0) | 6.97 | 0.00 |
| fast_movers | Frozen+escape | 3 | 53.3 | 0.0 | 46.7 | 0.0 | 0.0 (0.0) | 6.97 | 0.00 |
| fast_movers | DR-frozen | 3 | 46.7 | 2.2 | 51.1 | 0.0 | 0.0 (0.0) | 8.55 | 0.00 |
| fast_movers | ThreshAdapt | 3 | 52.2 | 0.0 | 46.7 | 1.1 | 0.0 (0.0) | 6.60 | 0.00 |
| fast_movers | D30 gated | 3 | 51.1 | 0.0 | 47.8 | 1.1 | 0.0 (0.0) | 7.03 | 0.00 |
| fast_movers | D34 integral | 3 | 52.2 | 0.0 | 47.8 | 0.0 | 0.0 (0.0) | 6.67 | 0.00 |
| pursuer | Frozen | 3 | 60.0 | 1.1 | 38.9 | 0.0 | 0.0 (0.0) | 4.86 | 0.00 |
| pursuer | Frozen+escape | 3 | 60.0 | 1.1 | 38.9 | 0.0 | 0.0 (0.0) | 4.86 | 0.00 |
| pursuer | DR-frozen | 3 | 58.9 | 3.3 | 37.8 | 0.0 | 0.0 (0.0) | 5.01 | 0.00 |
| pursuer | ThreshAdapt | 3 | 61.1 | 1.1 | 37.8 | 0.0 | 0.0 (0.0) | 4.76 | 0.00 |
| pursuer | D30 gated | 3 | 60.0 | 1.1 | 37.8 | 1.1 | 0.0 (0.0) | 4.72 | 0.00 |
| pursuer | D34 integral | 3 | 61.1 | 1.1 | 37.8 | 0.0 | 0.0 (0.0) | 4.54 | 0.00 |

## Primary: Δ success vs Frozen (Holm over 10; TOST ±5 Holm over the same)

| shift | arm | n | Δ success [95 % CI] | p (Holm) | TOST p (Holm) | Wilcoxon p | vs DR-frozen | MDE80 | label | adapts (R4) |
|---|---|---|---|---|---|---|---|---|---|---|
| fast_movers | ThreshAdapt | 3 | -1.1 [-3.3, +3.3] | 0.667 (1.000) | 0.111 (0.556) | 1.000 | +5.6 | 8.1 | **inconclusive** | no |
| fast_movers | D30 gated | 3 | -2.2 [-3.3, +0.0] | 0.184 (1.000) | 0.065 (0.389) | 0.500 | +4.4 | 4.1 | **inconclusive** | no |
| fast_movers | D34 integral | 3 | -1.1 [-6.7, +3.3] | 0.742 (1.000) | 0.158 (0.634) | 1.000 | +5.6 | 10.7 | **inconclusive** | no |
| fast_movers | Frozen+escape | 3 | +0.0 [+0.0, +0.0] | 1.000 (1.000) | <1e-4 (<1e-4) | 1.000 | — | 0.0 | **equivalent** | — |
| fast_movers | DR-frozen | 3 | -6.7 [-13.3, +0.0] | 0.225 (1.000) | 0.646 (0.651) | 0.500 | — | 14.0 | **inconclusive** | — |
| pursuer | ThreshAdapt | 3 | +1.1 [+0.0, +3.3] | 0.423 (1.000) | 0.036 (0.255) | 1.000 | +2.2 | 4.1 | **inconclusive** | no |
| pursuer | D30 gated | 3 | +0.0 [+0.0, +0.0] | 1.000 (1.000) | <1e-4 (<1e-4) | 1.000 | +1.1 | 0.0 | **equivalent** | no |
| pursuer | D34 integral | 3 | +1.1 [-6.7, +10.0] | 0.840 (1.000) | 0.253 (0.651) | 1.000 | +2.2 | 17.7 | **inconclusive** | no |
| pursuer | Frozen+escape | 3 | +0.0 [+0.0, +0.0] | 1.000 (1.000) | <1e-4 (<1e-4) | 1.000 | — | 0.0 | **equivalent** | — |
| pursuer | DR-frozen | 3 | -1.1 [-6.7, +6.7] | 0.808 (1.000) | 0.217 (0.651) | 0.750 | — | 14.6 | **inconclusive** | — |

**H1′ (E4) verdict: SUPPORTED (INCOMPLETE: 6/12 plastic cells)**

## HB1: Frozen moving collisions, shift − none (Holm over 3 per measure)

| shift | measure | Frozen shift | Frozen none | Δ [95 % CI] | p (Holm) |
|---|---|---|---|---|---|

**HB1 verdict: NOT SUPPORTED**

## HB2: Δ moving-collision % vs Frozen (TOST ±5 and t, Holm over 10)

| condition | arm | Δ moving [95 % CI] | p (Holm) | TOST p (Holm) | label |
|---|---|---|---|---|---|
| fast_movers | ThreshAdapt | +0.0 [-3.3, +3.3] | 1.000 (1.000) | 0.061 (0.304) | inconclusive |
| fast_movers | D30 gated | +1.1 [+0.0, +3.3] | 0.423 (1.000) | 0.036 (0.291) | inconclusive |
| fast_movers | D34 integral | +1.1 [-3.3, +6.7] | 0.742 (1.000) | 0.158 (0.634) | inconclusive |
| fast_movers | Frozen+escape | +0.0 [+0.0, +0.0] | 1.000 (1.000) | <1e-4 (<1e-4) | equivalent |
| fast_movers | DR-frozen | +4.4 [-3.3, +13.3] | 0.456 (1.000) | 0.460 (0.634) | inconclusive |
| pursuer | ThreshAdapt | -1.1 [-3.3, +0.0] | 0.423 (1.000) | 0.036 (0.291) | inconclusive |
| pursuer | D30 gated | -1.1 [-3.3, +0.0] | 0.423 (1.000) | 0.036 (0.291) | inconclusive |
| pursuer | D34 integral | -1.1 [-6.7, +3.3] | 0.742 (1.000) | 0.158 (0.634) | inconclusive |
| pursuer | Frozen+escape | +0.0 [+0.0, +0.0] | 1.000 (1.000) | <1e-4 (<1e-4) | equivalent |
| pursuer | DR-frozen | -1.1 [-6.7, +3.3] | 0.742 (1.000) | 0.158 (0.634) | inconclusive |

**HB2 verdict: NOT SUPPORTED: ThreshAdapt fast_movers inconclusive; D30 gated fast_movers inconclusive; D34 integral fast_movers inconclusive; DR-frozen fast_movers inconclusive; ThreshAdapt pursuer inconclusive; D30 gated pursuer inconclusive; D34 integral pursuer inconclusive; DR-frozen pursuer inconclusive**

## Secondary: 5-way Δ vs Frozen (pts; unadjusted)

| condition | arm | Δ success | Δ static | Δ moving | Δ fall | Δ timeout | Δ deadlock TO | Δ wandering TO |
|---|---|---|---|---|---|---|---|---|
| fast_movers | ThreshAdapt | -1.1 | +0.0 | +0.0 | +1.1 | +0.0 | +0.0 | +0.0 |
| fast_movers | D30 gated | -2.2 | +0.0 | +1.1 | +1.1 | +0.0 | +0.0 | +0.0 |
| fast_movers | D34 integral | -1.1 | +0.0 | +1.1 | +0.0 | +0.0 | +0.0 | +0.0 |
| fast_movers | Frozen+escape | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| fast_movers | DR-frozen | -6.7 | +2.2 | +4.4 | +0.0 | +0.0 | +0.0 | +0.0 |
| fast_movers | e-prop (old nets) | — | — | — | — | — | — | — |
| pursuer | ThreshAdapt | +1.1 | +0.0 | -1.1 | +0.0 | +0.0 | +0.0 | +0.0 |
| pursuer | D30 gated | +0.0 | +0.0 | -1.1 | +1.1 | +0.0 | +0.0 | +0.0 |
| pursuer | D34 integral | +1.1 | +0.0 | -1.1 | +0.0 | +0.0 | +0.0 | +0.0 |
| pursuer | Frozen+escape | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| pursuer | DR-frozen | -1.1 | +2.2 | -1.1 | +0.0 | +0.0 | +0.0 | +0.0 |
| pursuer | e-prop (old nets) | — | — | — | — | — | — | — |
| crowd | ThreshAdapt | — | — | — | — | — | — | — |
| crowd | D30 gated | — | — | — | — | — | — | — |
| crowd | D34 integral | — | — | — | — | — | — | — |
| crowd | Frozen+escape | — | — | — | — | — | — | — |
| crowd | DR-frozen | — | — | — | — | — | — | — |
| crowd | e-prop (old nets) | — | — | — | — | — | — | — |
| none | ThreshAdapt | — | — | — | — | — | — | — |
| none | D30 gated | — | — | — | — | — | — | — |
| none | D34 integral | — | — | — | — | — | — | — |
| none | Frozen+escape | — | — | — | — | — | — | — |
| none | DR-frozen | — | — | — | — | — | — | — |
| none | e-prop (old nets) | — | — | — | — | — | — | — |

## Secondary: shift-specific effect (arm − Frozen | shift) − (arm − Frozen | none), unadjusted

| shift | arm | n | Δ [95 % CI] | p |
|---|---|---|---|---|

## Problem B anatomy (moving collisions; descriptive)

| condition | arm | n | share of failures | source | side / front / rear | mover ran into robot | median t after onset (s) |
|---|---|---|---|---|---|---|---|
| crowd | Frozen | 17 | 89 % | shift_mover 14, base_mover 3 | 71 / 29 / 0 % | 71 % | 9.7 |
| crowd | Frozen+escape | 17 | 89 % | shift_mover 14, base_mover 3 | 71 / 29 / 0 % | 71 % | 9.7 |
| crowd | DR-frozen | 9 | 90 % | shift_mover 6, base_mover 3 | 67 / 22 / 11 % | 100 % | 10.4 |
| crowd | ThreshAdapt | 15 | 75 % | shift_mover 10, base_mover 5 | 73 / 27 / 0 % | 93 % | 10.0 |
| crowd | D30 gated | 16 | 76 % | shift_mover 16 | 94 / 6 / 0 % | 94 % | 9.7 |
| crowd | D34 integral | 16 | 80 % | shift_mover 12, base_mover 4 | 75 / 25 / 0 % | 69 % | 8.7 |
| fast_movers | Frozen | 42 | 100 % | base_mover 42 | 76 / 17 / 7 % | 90 % | 4.4 |
| fast_movers | Frozen+escape | 42 | 100 % | base_mover 42 | 76 / 17 / 7 % | 90 % | 4.4 |
| fast_movers | DR-frozen | 46 | 96 % | base_mover 46 | 65 / 22 / 13 % | 93 % | 3.6 |
| fast_movers | ThreshAdapt | 42 | 98 % | base_mover 42 | 76 / 12 / 12 % | 86 % | 4.5 |
| fast_movers | D30 gated | 43 | 98 % | base_mover 43 | 77 / 16 / 7 % | 93 % | 4.6 |
| fast_movers | D34 integral | 43 | 100 % | base_mover 43 | 67 / 26 / 7 % | 91 % | 4.9 |
| pursuer | Frozen | 35 | 97 % | pursuer 28, base_mover 7 | 83 / 9 / 9 % | 94 % | 5.8 |
| pursuer | Frozen+escape | 35 | 97 % | pursuer 28, base_mover 7 | 83 / 9 / 9 % | 94 % | 5.8 |
| pursuer | DR-frozen | 34 | 92 % | pursuer 25, base_mover 9 | 79 / 15 / 6 % | 91 % | 5.4 |
| pursuer | ThreshAdapt | 34 | 97 % | pursuer 31, base_mover 3 | 74 / 9 / 18 % | 100 % | 5.9 |
| pursuer | D30 gated | 34 | 94 % | pursuer 27, base_mover 7 | 62 / 18 / 21 % | 82 % | 5.7 |
| pursuer | D34 integral | 34 | 97 % | pursuer 28, base_mover 6 | 82 / 12 / 6 % | 94 % | 5.7 |

## Per-net Δ success (sign check)

| shift | arm | net 0 | net 1 | net 2 |
|---|---|---|---|---|
