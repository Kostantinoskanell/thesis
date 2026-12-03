# L9c experiment 3 (EXPLORATORY) — on-chip adaptation of dq16 on L16 s2 d5 chips 0–4 (heldout_c)

| policy | device | k | falls | task failures | planar err (survived) | yaw err | height m | CoT (transl.) | min-foot Hz | E int8 nJ |
|---|---|---|---|---|---|---|---|---|---|---|
| dq16, programmed (k0) | L16 s2 d5 | 0 | 334/2100 (15.9 %) | 424/2100 (20.2 %) | 0.197 | 0.256 | 0.298 | 2.112 | 2.34 | 31.7 |
| dq16, write-verify k3 | L16 s2 d5 | 3 | 239/2100 (11.4 %) | 284/2100 (13.5 %) | 0.179 | 0.232 | 0.299 | 2.117 | 2.19 | 30.7 |
| dq16 + on-chip adaptation (from k0) | L16 s2 d5 | 0 | 237/2100 (11.3 %) | 309/2100 (14.7 %) | 0.183 | 0.246 | 0.298 | 2.188 | 2.35 | 33.8 |

## Paired (same seed × chip × episode), exploratory — no pre-registration

| comparison | Δ falls pts (95 % CI) | Δ task failure pts | Δ planar err | Δ CoT | Δ nJ/step |
|---|---|---|---|---|---|
| on-chip − programmed k0 | -4.6 [-10.8, +1.3] | -5.5 [-11.9, +0.6] | -0.013 [-0.025, -0.002] | +0.094 [+0.005, +0.189] | +2.1 [+1.7, +2.5] |
| on-chip − write-verify k3 | -0.1 [-5.6, +5.4] | +1.2 [-4.0, +6.5] | +0.001 [-0.013, +0.014] | +0.089 [-0.006, +0.188] | +3.1 [+2.6, +3.6] |

On-chip BC validation MSE (chip's own DAgger round, 10 % held-out envs): 0.0437 → 0.0412 (per chip change -12.3% … +0.0%); device write pulses per device over the adaptation: mean 0.076
