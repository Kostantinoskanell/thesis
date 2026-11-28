# Phase 2c — L-B shifts: Frozen vs ThreshAdapt (ta) vs efference-gated (tag), `t2c_sp` (held-out, shift from step 0)

| shift | teacher falls | Frozen falls | ta falls | tag falls | Δ falls ta − Frozen | Δ falls tag − Frozen | Frozen planar err | Δ planar ta | Δ planar tag |
|---|---|---|---|---|---|---|---|---|---|
| none | – | 0/420 | 0/420 | 0/420 | +0.0 [+0.0, +0.0] ≡ | +0.0 [+0.0, +0.0] ≡ | 0.129 | +0.074 [+0.061, +0.087] | +0.074 [+0.061, +0.087] |
| weak_leg_RL | 0/140 | 139/420 | 242/420 | 242/420 | +24.5 [+17.1, +32.9] | +24.5 [+17.1, +32.6] | 0.241 | +0.136 [+0.105, +0.171] | +0.139 [+0.105, +0.178] |
| payload | 14/140 | 108/420 | 83/420 | 82/420 | -6.0 [-13.3, +1.0] | -6.2 [-13.6, +0.7] | 0.132 | +0.052 [+0.037, +0.066] | +0.052 [+0.036, +0.066] |
| friction | 0/140 | 0/420 | 0/420 | 0/420 | +0.0 [+0.0, +0.0] ≡ | +0.0 [+0.0, +0.0] ≡ | 0.129 | +0.074 [+0.061, +0.087] | +0.074 [+0.061, +0.087] |

Holm (6 tests on falls, shifted families): weak_leg_RL/ta p=0, weak_leg_RL/tag p=0, payload/ta p=0.226, payload/tag p=0.226, friction/ta p=1, friction/tag p=1
≡ = TOST-equivalent (falls ±5 pts, planar ±0.03 m/s). Extra stats (gate closure, |Δθ|) in lb_eval.json `extra`.
