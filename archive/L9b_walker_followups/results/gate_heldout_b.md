# Follow-up 3 — gate signals under L-B shifts (heldout_b; 3 seeds × 140 episodes)

| shift | Frozen falls | ta falls | tag falls | tagfa falls | tagld falls | tagpe falls | closure tagpe | closure tagfa | closure tagld |
|---|---|---|---|---|---|---|---|---|---|
| none | 1/420 | 0/420 | 0/420 | 0/420 | 0/420 | 0/420 | 0.3 % | 0.1 % | 0.1 % |
| weak_leg_RL | 139/420 | 241/420 | 241/420 | 240/420 | 241/420 | 168/420 | 21.9 % | 0.6 % | 0.5 % |
| payload | 106/420 | 94/420 | 92/420 | 92/420 | 92/420 | 106/420 | 15.1 % | 0.3 % | 0.2 % |
| friction | 107/420 | 78/420 | 78/420 | 78/420 | 78/420 | 92/420 | 2.7 % | 0.1 % | 0.1 % |

## Pre-registered G1–G3 (prereg_gate_pe.json)

| test | Δ (95 % CI) | rule | pass |
|---|---|---|---|
| G1 falls tagpe − ta (weak leg) | -17.4 [-24.5, -10.5] | upper < 0 | yes |
| G2 falls tagpe − Frozen (weak leg) | +6.9 [+3.3, +11.0] | upper ≤ +5 pts | **no** |
| G3 planar err tagpe − Frozen (no shift) | +0.072 [+0.060, +0.084] | reported | – |
| G3 planar err tagpe − ta (no shift) | +0.000 [-0.001, +0.001] | reported | – |

**Verdict (heldout_b): reduces harm (G1 only)**

## Descriptive (no test): Δ falls vs Frozen per shift

| shift | ta | tagpe | tagfa | tagld |
|---|---|---|---|---|
| none | -0.2 [-1.4, +0.0] | -0.2 [-1.4, +0.0] | -0.2 [-1.4, +0.0] | -0.2 [-1.4, +0.0] |
| weak_leg_RL | +24.3 [+17.4, +31.4] | +6.9 [+3.3, +11.0] | +24.0 [+17.4, +31.2] | +24.3 [+17.4, +31.7] |
| payload | -2.9 [-10.2, +5.0] | +0.0 [-5.7, +5.7] | -3.3 [-10.2, +3.8] | -3.3 [-10.2, +3.8] |
| friction | -6.9 [-17.4, +3.6] | -3.6 [-13.8, +6.4] | -6.9 [-17.4, +3.6] | -6.9 [-17.4, +3.6] |
