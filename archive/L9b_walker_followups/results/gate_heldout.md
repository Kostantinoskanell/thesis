# Follow-up 3 — gate signals under L-B shifts (heldout; 3 seeds × 140 episodes)

| shift | Frozen falls | ta falls | tag falls | tagfa falls | tagld falls | tagpe falls | closure tagpe | closure tagfa | closure tagld |
|---|---|---|---|---|---|---|---|---|---|
| none | 0/420 | 0/420 | 0/420 | 0/420 | 0/420 | 0/420 | 0.3 % | 0.1 % | 0.1 % |
| weak_leg_RL | 139/420 | 242/420 | 242/420 | 242/420 | 241/420 | 159/420 | 20.5 % | 0.5 % | 0.4 % |
| payload | 108/420 | 83/420 | 82/420 | 83/420 | 83/420 | 99/420 | 14.9 % | 0.3 % | 0.3 % |
| friction | 104/420 | 99/420 | 101/420 | 102/420 | 100/420 | 70/420 | 2.7 % | 0.0 % | 0.0 % |

## Pre-registered G1–G3 (prereg_gate_pe.json)

| test | Δ (95 % CI) | rule | pass |
|---|---|---|---|
| G1 falls tagpe − ta (weak leg) | -19.8 [-28.6, -11.4] | upper < 0 | yes |
| G2 falls tagpe − Frozen (weak leg) | +4.8 [+0.7, +8.6] | upper ≤ +5 pts | **no** |
| G3 planar err tagpe − Frozen (no shift) | +0.074 [+0.062, +0.087] | reported | – |
| G3 planar err tagpe − ta (no shift) | +0.000 [-0.001, +0.001] | reported | – |

**Verdict (heldout): reduces harm (G1 only)**

## Descriptive (no test): Δ falls vs Frozen per shift

| shift | ta | tagpe | tagfa | tagld |
|---|---|---|---|---|
| none | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| weak_leg_RL | +24.5 [+17.1, +32.9] | +4.8 [+0.7, +8.6] | +24.5 [+17.1, +32.6] | +24.3 [+17.1, +31.7] |
| payload | -6.0 [-13.3, +1.0] | -2.1 [-7.9, +3.8] | -6.0 [-13.3, +1.2] | -6.0 [-13.3, +1.2] |
| friction | -1.2 [-11.4, +9.0] | -8.1 [-15.0, -1.0] | -0.5 [-11.2, +10.0] | -1.0 [-11.4, +9.3] |
