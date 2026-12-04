# E7b results (scripts/e7b_analysis.py)

units 120

| arm | success | timeout | static | moving | fall |
|---|---|---|---|---|---|
| Meta7b SNNv2@DR3 shufmod | 37.7 [36.0, 39.5] | 0.6 [0.3, 0.8] | 35.5 [33.8, 37.2] | 25.2 [24.0, 26.5] | 1.1 [0.8, 1.4] |
| Meta7b SNNv2@DR3 | 37.8 [36.0, 39.5] | 0.5 [0.3, 0.7] | 34.3 [32.6, 36.1] | 26.5 [25.1, 28.0] | 0.9 [0.7, 1.2] |
| Frozen SNNv2@DR3 | 40.5 [38.6, 42.3] | 0.5 [0.3, 0.8] | 32.2 [30.5, 33.9] | 26.0 [24.6, 27.4] | 0.8 [0.6, 1.1] |
| Frozen SNNv2 | 46.4 [44.6, 48.2] | 0.1 [0.0, 0.3] | 26.9 [25.3, 28.4] | 25.6 [24.2, 27.1] | 1.0 [0.6, 1.3] |
| Meta SNNv2@DR3 | 43.9 [42.1, 45.6] | 0.8 [0.5, 1.1] | 28.5 [26.8, 30.1] | 25.9 [24.6, 27.3] | 0.9 [0.6, 1.3] |
| Frozen SNNv2@ceil | 69.9 [68.3, 71.4] | 0.1 [0.0, 0.2] | 5.5 [4.8, 6.2] | 23.7 [22.2, 25.1] | 0.9 [0.6, 1.1] |

| contrast | diff [CI] | p | p Holm | TOST p (Holm for primary) | MDE80 | d static | d moving | d timeout |
|---|---|---|---|---|---|---|---|---|
| Meta7b SNNv2@DR3 - Meta7b SNNv2@DR3 shufmod (primary) | +0.1 [-1.0, +1.2] | 0.88 | 0.88 | 1.3e-14 | 1.6 | -1.2 | +1.3 | -0.1 |
| Meta7b SNNv2@DR3 - Frozen SNNv2 (primary) | -8.6 [-10.2, -7.1] | 3.4e-20 | 1e-19 | 1 | 2.2 | +7.4 | +0.9 | +0.3 |
| Meta7b SNNv2@DR3 - Frozen SNNv2@DR3 (primary) | -2.7 [-4.0, -1.4] | 7.1e-05 | 0.00014 | 0.00061 | 1.8 | +2.1 | +0.5 | -0.0 |
| Meta7b SNNv2@DR3 shufmod - Frozen SNNv2@DR3 (exploratory) | -2.8 [-4.0, -1.6] | 3.1e-05 | nan | 0.00037 | 1.8 | +3.3 | -0.8 | +0.1 |
| Meta7b SNNv2@DR3 - Meta SNNv2@DR3 (exploratory) | -6.1 [-7.4, -4.8] | 1.1e-14 | nan | 0.94 | 2.0 | +5.8 | +0.6 | -0.3 |
| Meta SNNv2@DR3 - Frozen SNNv2@DR3 (exploratory) | +3.4 [+2.1, +4.8] | 2.8e-06 | nan | 0.012 | 2.0 | -3.7 | -0.1 | +0.3 |

reward-dependent gain: False; R4 adapts: False; % ceiling -37 [-45, -29]
episode-1 success: Meta7b SNNv2@DR3 shufmod 38.3, Meta7b SNNv2@DR3 36.7, Frozen SNNv2@DR3 35.0, Frozen SNNv2 46.7, Meta SNNv2@DR3 45.0, Frozen SNNv2@ceil 71.7
per net: Meta7b SNNv2@DR3 shufmod 37.5/31.5/44.1; Meta7b SNNv2@DR3 37.7/30.9/44.8; Frozen SNNv2@DR3 40.3/33.4/47.7; Frozen SNNv2 48.0/40.9/50.2; Meta SNNv2@DR3 42.8/38.4/50.5; Frozen SNNv2@ceil 69.2/69.6/70.8
