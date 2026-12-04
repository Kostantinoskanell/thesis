# S4' adaptive-threshold sigma-delta encoder — evaluation

| shift | units | fixed θ (a = 1) | adaptive θ | Δ [95% CI] | p one-sided (Holm) | TOST ±5 p | events/decision fixed → adaptive (ratio [95% CI]) |
|---|---|---|---|---|---|---|---|
| lidar_yaw | 120 | 53.9% | 55.3% | +1.3 [-0.0, +2.7] | 0.086 | 2.9e-07 |  |
| sensor_bias | 60 | 66.1% | 65.7% | -0.4 [-2.2, +1.3] | 1 | 2.3e-06 | 11.7 → 7.0 (0.60 [0.59, 0.60]) |
| range_noise | 60 | 71.0% | 75.5% | +4.5 [+3.0, +6.0] | 1.2e-07 | 0.26 | 64.3 → 46.2 (0.72 [0.71, 0.72]) |
| trained_faults | 450 | 81.8% | 79.6% | -2.2 [-5.8, +1.3] | 1 | 0.068 | 12.5 → 7.4 (0.60 [0.59, 0.61]) |
