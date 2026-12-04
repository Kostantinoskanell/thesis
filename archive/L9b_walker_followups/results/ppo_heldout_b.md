# Follow-up 1 — pre-registered PPO + fall penalty vs distilled `t2c_sp` (heldout_b; 3 seeds × 140 episodes)

| policy | falls (per seed) | planar err m/s | yaw err rad/s | height m | CoT (transl.) | P W | jitter | min-foot Hz | E int8 nJ |
|---|---|---|---|---|---|---|---|---|---|
| teacher | 0/140 (0) | 0.083 | 0.059 | 0.306 | 2.151 | 131 | 0.081 | 1.94 | 1143.2 (1143.2–1143.2) |
| distilled t2c_sp | 1/420 (0/0/1) | 0.130 | 0.131 | 0.304 | 2.243 | 119 | 0.105 | 1.97 | 26.2 (25.7–27.0) |
| PPO-fp (final iterate) | 5/420 (4/1/0) | 0.104 | 0.125 | 0.304 | 2.046 | 123 | 0.095 | 1.98 | 33.0 (32.7–33.2) |
| L9 exploratory PPO (no fall penalty, 300×128) | 4/420 (2/0/2) | 0.119 | 0.125 | 0.304 | 2.144 | 120 | 0.102 | 1.90 | 28.6 (28.3–29.0) |

## Pre-registered criteria (PPO-fp − distilled, paired by seed × episode; 95 % CI)

| criterion | Δ (95 % CI) | rule | pass |
|---|---|---|---|
| C1 CoT (transl.) | -0.202 [-0.249, -0.150] | upper < 0 | yes |
| C2 falls (pts) | +1.0 [-1.0, +3.6] | upper ≤ +2 pts | **no** |
| C3 planar err (m/s) | -0.026 [-0.035, -0.018] | upper ≤ +0.010 | yes |

**Verdict (heldout_b): NOT MET** (intersection-union; per-seed Δ CoT -0.244, -0.154, -0.208; per-seed Δ planar -0.018, -0.029, -0.030)

## Descriptive

| metric | Δ PPO-fp − distilled (95 % CI) |
|---|---|
| wz_err | -0.006 [-0.012, +0.001] |
| jitter | -0.010 [-0.013, -0.007] |
| height | +0.000 [-0.000, +0.001] |
| CoT vs teacher [TOST ±10 %] | -0.107 [-0.122, -0.091] ≡ |
| falls vs L9 exploratory PPO | +0.2 [-1.7, +2.1] |
| CoT vs L9 exploratory PPO | -0.099 [-0.118, -0.076] |
| planar err vs L9 exploratory PPO | -0.016 [-0.026, -0.009] |

PPO-fp falls by command: {'fwd1.0': 4, 'fwd0.8': 1}
