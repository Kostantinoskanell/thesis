# T1-S gate `pilotBC` (pilot BC actors, it 80, seed 99, teacher-data only)

Isaac quick screen: 16 episodes per cell, terrain seed 1234, spawn seed 100, num-rows 1 (T1 gate protocol).
Clips: rule fixed in advance, i.e. the first recorded episode and the lowest-progress recorded episode per
cell. Rendered by MuJoCo kinematic replay.

| arm | flat success / falls | rough_04 success / falls | slope_up_20 success / falls | stairs_up_10 success / falls | stairs_up_15 success / falls |
|---|---|---|---|---|---|
| dsnn_nc | 1.00 / 0.00 | 0.88 / 0.12 | 0.94 / 0.06 | 0.00 / 1.00 | 0.00 / 0.94 |
| popsan_h256 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |

| clip | forward / commanded (m) | t_cross (s) | speed (m/s) | base h (m) | diag / lateral | slip (m/s) | verdict |
|---|---|---|---|---|---|---|---|
| pilotBC_dsnn_nc_flat_first.gif | 3.867 / 3.348 | 5.58 | 0.582 | 0.335 | 0.81 / 0.64 | 0.05 | clean trot (diag 0.81 > lateral 0.64, regular contact pattern; gait diagram viewed), commanded speed, 0.335 m, no slip |
| pilotBC_dsnn_nc_flat_minprog.gif | 3.868 / 3.36 | 5.6 | 0.58 | 0.335 | 0.83 / 0.63 | 0.049 | clean trot (diag 0.81 > lateral 0.64, regular contact pattern; gait diagram viewed), commanded speed, 0.335 m, no slip |
| pilotBC_dsnn_nc_rough_04_first.gif | 3.888 / 3.228 | 5.38 | 0.604 | 0.337 | 0.85 / 0.65 | 0.049 | trot at commanded speed, normal height (numbers) |
| pilotBC_dsnn_nc_rough_04_minprog.gif | 0.772 / 0.96 | -1.0 | 0.483 | 0.269 | 0.36 / 0.76 | 0.091 | FAIL: loses the trot (lateral > diagonal), crouches to 0.27 m, slips, falls at ~0.8 m (numbers) |
| pilotBC_dsnn_nc_slope_up_20_first.gif | 3.776 / 3.36 | 5.6 | 0.58 | 0.334 | 0.82 / 0.61 | 0.051 | trot at commanded speed, normal height (numbers) |
| pilotBC_dsnn_nc_slope_up_20_minprog.gif | 0.588 / 1.116 | -1.0 | 0.316 | 0.25 | 0.42 / 0.74 | 0.23 | FAIL: stumbles in the first second, rolls onto its back at 1.8 s (strip viewed) |
| pilotBC_dsnn_nc_stairs_up_10_first.gif | 1.232 / 1.668 | -1.0 | 0.443 | 0.328 | 0.69 / 0.53 | 0.055 | FAIL: walks to the first step, pitches nose-down onto the step edge and falls at 2.7 s (strip viewed); never climbs |
| pilotBC_dsnn_nc_stairs_up_10_minprog.gif | 1.205 / 2.208 | -1.0 | 0.327 | 0.326 | 0.65 / 0.57 | 0.049 | FAIL: walks to the first step, pitches nose-down onto the step edge and falls at 2.7 s (strip viewed); never climbs |
| pilotBC_dsnn_nc_stairs_up_15_first.gif | 1.183 / 6.3 | -1.0 | 0.113 | 0.291 | 0.73 / 0.54 | 0.039 | FAIL: stalls at the first step, falls (numbers) |
| pilotBC_dsnn_nc_stairs_up_15_minprog.gif | 1.17 / 3.876 | -1.0 | 0.181 | 0.315 | 0.73 / 0.53 | 0.037 | FAIL: stalls at the first step, falls (numbers) |
| pilotBC_popsan_h256_flat_first.gif | 0.496 / 1.26 | -1.0 | 0.236 | 0.293 | 0.72 / 0.8 | 0.074 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_flat_minprog.gif | -0.118 / 0.804 | -1.0 | -0.088 | 0.286 | 0.6 / 0.56 | 0.042 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_rough_04_first.gif | 0.243 / 0.624 | -1.0 | 0.234 | 0.17 | 0.76 / 0.73 | 0.55 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_rough_04_minprog.gif | -0.064 / 0.744 | -1.0 | -0.051 | 0.165 | 0.78 / 0.71 | 0.983 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_slope_up_20_first.gif | 0.331 / 1.272 | -1.0 | 0.156 | 0.281 | 0.68 / 0.71 | 0.078 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_slope_up_20_minprog.gif | -0.02 / 0.48 | -1.0 | -0.025 | 0.192 | 0.75 / 0.75 | 0.111 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_stairs_up_10_first.gif | 0.53 / 1.08 | -1.0 | 0.295 | 0.295 | 0.5 / 0.74 | 0.046 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_stairs_up_10_minprog.gif | 0.135 / 1.068 | -1.0 | 0.076 | 0.274 | 0.62 / 0.62 | 0.056 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_stairs_up_15_first.gif | 0.269 / 0.9 | -1.0 | 0.18 | 0.258 | 0.67 / 0.86 | 0.073 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |
| pilotBC_popsan_h256_stairs_up_15_minprog.gif | -0.058 / 0.732 | -1.0 | -0.048 | 0.196 | 0.85 / 0.85 | 0.077 | FAIL: hops a few steps and falls within ~2 s on every cell, flat included (flat strip viewed) |

Reading: these are BC-only actors (80 iterations, teacher-driven data only, no DAgger), so this is the capacity
check in closed loop, not a gate.
* The direct SNN (no carry) already walks properly on flat ground, and on most rough / slope episodes.
* It cannot climb stairs: it has never been trained on its own states near a step.
* The PopSAN anchor at the same point cannot even stand.
S1 (DAgger, 600 iterations) and S2 (teacher-guided RL) address the closed-loop part.
