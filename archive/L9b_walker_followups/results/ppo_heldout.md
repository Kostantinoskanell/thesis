# Follow-up 1 — pre-registered PPO + fall penalty vs distilled `t2c_sp` (heldout; 3 seeds × 140 episodes)

| policy | falls (per seed) | planar err m/s | yaw err rad/s | height m | CoT (transl.) | P W | jitter | min-foot Hz | E int8 nJ |
|---|---|---|---|---|---|---|---|---|---|
| teacher | 0/140 (0) | 0.083 | 0.059 | 0.306 | 2.152 | 131 | 0.081 | 1.94 | 1143.2 (1143.2–1143.2) |
| distilled t2c_sp | 0/420 (0/0/0) | 0.129 | 0.132 | 0.304 | 2.240 | 119 | 0.106 | 1.98 | 26.3 (25.8–27.0) |
| PPO-fp (final iterate) | 3/420 (1/1/1) | 0.105 | 0.126 | 0.304 | 2.045 | 123 | 0.095 | 1.99 | 32.9 (32.7–33.1) |
| L9 exploratory PPO (no fall penalty, 300×128) | 3/420 (1/0/2) | 0.121 | 0.125 | 0.304 | 2.137 | 120 | 0.102 | 1.90 | 28.6 (28.3–29.0) |

## Pre-registered criteria (PPO-fp − distilled, paired by seed × episode; 95 % CI)

| criterion | Δ (95 % CI) | rule | pass |
|---|---|---|---|
| C1 CoT (transl.) | -0.199 [-0.244, -0.154] | upper < 0 | yes |
| C2 falls (pts) | +0.7 [+0.0, +1.9] | upper ≤ +2 pts | yes |
| C3 planar err (m/s) | -0.024 [-0.033, -0.016] | upper ≤ +0.010 | yes |

**Verdict (heldout): SUCCESS** (intersection-union; per-seed Δ CoT -0.242, -0.160, -0.194; per-seed Δ planar -0.017, -0.025, -0.029)

## Descriptive

| metric | Δ PPO-fp − distilled (95 % CI) |
|---|---|
| wz_err | -0.006 [-0.013, +0.002] |
| jitter | -0.010 [-0.013, -0.007] |
| height | +0.000 [-0.000, +0.001] |
| CoT vs teacher [TOST ±10 %] | -0.109 [-0.123, -0.093] ≡ |
| falls vs L9 exploratory PPO | +0.0 [-1.7, +1.4] |
| CoT vs L9 exploratory PPO | -0.093 [-0.118, -0.054] |
| planar err vs L9 exploratory PPO | -0.016 [-0.026, -0.009] |

PPO-fp falls by command: {'fwd0.8': 1, 'fwd1.0': 2}
