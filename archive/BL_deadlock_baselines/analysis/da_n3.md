# D-A tier 1, noiseless linear device arms re-analysed with net as the unit (n = 3) — analysis-only, BL

Each linear arm holds 3 deterministic programmed networks (AU problem D). Per-net Δ = mean over the net's 40 seeds × 30 episodes. t-test over the 3 per-net Δs (df = 2); 'sign' = nets with Δ > 0. Realistic noisy arms (per-unit device draws) shown for comparison with the same n = 3 aggregation.

| contrast | net 0 | net 1 | net 2 | mean | 95 % t-CI (df 2) | p (df 2) | sign | 120-unit CI (original) | Δ timeout per net | retained (per net) |
|---|---|---|---|---|---|---|---|---|---|---|
| e-prop SNN − Frozen SNN | +9.1 | +12.2 | +9.2 | +10.2 | [+5.8, +14.6] | 0.01 | 3/3 | +10.2 [+8.5, +11.9] | -7.4 / -8.1 / -5.4 |  |
| e-prop dev L64 SNN − Frozen dev L64 SNN | +9.3 | +7.7 | +5.6 | +7.5 | [+2.9, +12.2] | 0.02 | 3/3 | +7.5 [+5.8, +9.2] | -6.9 / -8.1 / -0.7 | 103 % / 63 % / 60 % |
| Frozen dev L64 SNN − Frozen SNN | +1.2 | +3.2 | +1.0 | +1.8 | [-1.2, +4.8] | 0.13 | 3/3 | +1.8 [+0.6, +2.9] | -2.8 / -1.9 / -4.3 |  |
| e-prop dev L64 SNN − Frozen SNN | +10.5 | +10.8 | +6.6 | +9.3 | [+3.4, +15.2] | 0.021 | 3/3 | +9.3 [+7.6, +11.1] | -9.8 / -10.0 / -5.0 |  |
| e-prop dev L32 SNN − Frozen dev L32 SNN | +2.8 | +14.3 | +13.8 | +10.3 | [-5.9, +26.5] | 0.11 | 3/3 | +10.3 [+8.4, +12.2] | -3.8 / -6.6 / -8.6 | 30 % / 117 % / 149 % |
| Frozen dev L32 SNN − Frozen SNN | +5.2 | -2.8 | -7.4 | -1.6 | [-17.6, +14.3] | 0.7 | 1/3 | -1.6 [-3.3, +0.1] | -6.0 / -3.4 / +4.4 |  |
| e-prop dev L32 SNN − Frozen SNN | +8.0 | +11.6 | +6.3 | +8.6 | [+2.0, +15.3] | 0.031 | 3/3 | +8.6 [+7.0, +10.3] | -9.8 / -10.0 / -4.2 |  |
| e-prop dev L16 SNN − Frozen dev L16 SNN | +3.4 | -1.3 | +4.8 | +2.3 | [-5.5, +10.1] | 0.33 | 2/3 | +2.3 [+0.5, +4.1] | -1.9 / +6.2 / +4.7 | 38 % / -10 % / 51 % |
| Frozen dev L16 SNN − Frozen SNN | -0.0 | +6.3 | +0.4 | +2.2 | [-6.5, +11.0] | 0.39 | 2/3 | +2.2 [+0.6, +3.9] | -8.0 / -16.9 / -9.8 |  |
| e-prop dev L16 SNN − Frozen SNN | +3.4 | +5.1 | +5.2 | +4.6 | [+2.1, +7.0] | 0.015 | 3/3 | +4.6 [+2.8, +6.3] | -9.9 / -10.8 / -5.1 |  |
| e-prop dev L8 SNN − Frozen dev L8 SNN | -1.8 | -13.1 | -35.3 | -16.7 | [-59.2, +25.7] | 0.23 | 0/3 | -16.7 [-19.8, -13.7] | -10.2 / +3.1 / +12.3 | -19 % / -107 % / -382 % |
| Frozen dev L8 SNN − Frozen SNN | -0.9 | +8.1 | +34.3 | +13.8 | [-31.7, +59.3] | 0.32 | 2/3 | +13.8 [+10.8, +16.9] | +3.1 / -12.5 / -16.5 |  |
| e-prop dev L8 SNN − Frozen SNN | -2.7 | -5.0 | -1.0 | -2.9 | [-7.9, +2.1] | 0.13 | 0/3 | -2.9 [-4.7, -1.1] | -7.1 / -9.4 / -4.2 |  |
| e-prop dev L32 nl2 s2 d5 SNN − Frozen dev L32 nl2 s2 d5 SNN | +4.6 | +12.8 | +10.4 | +9.3 | [-1.3, +19.8] | 0.063 | 3/3 | +9.3 [+7.1, +11.4] | +1.8 / -2.2 / -3.8 | 50 % / 105 % / 113 % |
| e-prop dev L16 nl2 s2 d5 SNN − Frozen dev L16 nl2 s2 d5 SNN | +2.9 | +2.0 | +2.4 | +2.4 | [+1.3, +3.6] | 0.012 | 3/3 | +2.4 [+0.3, +4.6] | +0.5 / +5.6 / +4.2 | 32 % / 16 % / 26 % |
| e-prop dev L8 nl3 s5 d5 SNN − Frozen dev L8 nl3 s5 d5 SNN | -6.8 | -17.3 | -14.1 | -12.8 | [-26.1, +0.6] | 0.054 | 0/3 | -12.8 [-15.5, -10.0] | -5.8 / +4.4 / +8.6 | -75 % / -141 % / -152 % |
| Anchor dev L16 nl2 s2 d5 SNN − Frozen dev L16 nl2 s2 d5 SNN | -1.3 | -1.9 | +0.0 | -1.1 | [-3.5, +1.4] | 0.2 | 1/3 | -1.1 [-3.1, +0.9] | +3.0 / +6.2 / +0.7 |  |
