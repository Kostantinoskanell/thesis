# T1-S gate `g2` (S3 it 600: s3a = rule winner; s3c = collision/air-time fix)

Isaac quick screen: 16 episodes per cell, terrain seed 1234, spawn seed 100, num-rows 1 (T1 gate protocol).
Clips: rule fixed in advance, i.e. the first recorded episode and the lowest-progress recorded episode per
cell. Rendered by MuJoCo kinematic replay.

| arm | flat success / falls | rough_04 success / falls | slope_up_20 success / falls | stairs_up_10 success / falls | stairs_up_15 success / falls |
|---|---|---|---|---|---|
| s3a_lr1e-6 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.88 / 0.00 | 0.12 / 0.00 |
| s3c_fix | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.56 / 0.00 | 0.00 / 0.00 |

| clip | forward / commanded (m) | t_cross (s) | speed (m/s) | base h (m) | diag / lateral | slip (m/s) | verdict |
|---|---|---|---|---|---|---|---|
| g2_s3a_lr1e-6_flat_first.gif | 3.833 / 3.552 | 5.92 | 0.549 | 0.338 | 0.82 / 0.77 | 0.05 | gait at ≈ 90 % of commanded speed, 0.338 m; diag 0.82 vs lateral 0.77, so less distinctly a trot than G1 (0.76 / 0.68) (numbers) |
| g2_s3a_lr1e-6_flat_minprog.gif | 3.844 / 3.756 | 6.26 | 0.519 | 0.338 | 0.83 / 0.76 | 0.047 | gait at ≈ 90 % of commanded speed, 0.338 m; diag 0.82 vs lateral 0.77, so less distinctly a trot than G1 (0.76 / 0.68) (numbers) |
| g2_s3a_lr1e-6_rough_04_first.gif | 3.843 / 3.444 | 5.74 | 0.566 | 0.339 | 0.81 / 0.72 | 0.048 | crosses at 0.52–0.57 m/s (numbers) |
| g2_s3a_lr1e-6_rough_04_minprog.gif | 3.832 / 3.732 | 6.22 | 0.523 | 0.332 | 0.8 / 0.67 | 0.05 | crosses at 0.52–0.57 m/s (numbers) |
| g2_s3a_lr1e-6_slope_up_20_first.gif | 3.804 / 3.528 | 5.88 | 0.553 | 0.341 | 0.8 / 0.7 | 0.048 | crosses at 0.53–0.55 m/s (numbers) |
| g2_s3a_lr1e-6_slope_up_20_minprog.gif | 3.797 / 3.696 | 6.16 | 0.528 | 0.343 | 0.83 / 0.69 | 0.049 | crosses at 0.53–0.55 m/s (numbers) |
| g2_s3a_lr1e-6_stairs_up_10_first.gif | 3.736 / 4.608 | 7.68 | 0.423 | 0.315 | 0.79 / 0.49 | 0.049 | climbs, 0.42 m/s, crosses at 7.7 s (numbers) |
| g2_s3a_lr1e-6_stairs_up_10_minprog.gif | 1.503 / 11.988 | -1.0 | 0.075 | 0.383 | 0.96 / 0.93 | 0.003 | FAIL = FREEZE: climbs onto the first step, then stands still (all feet down, slip 0) from ≈ 4 s to the end (strip viewed) |
| g2_s3a_lr1e-6_stairs_up_15_first.gif | 2.065 / 11.988 | -1.0 | 0.103 | 0.313 | 0.78 / 0.75 | 0.009 | FAIL = freeze at the first / second riser (numbers: slip ≈ 0) |
| g2_s3a_lr1e-6_stairs_up_15_minprog.gif | 1.438 / 11.988 | -1.0 | 0.072 | 0.321 | 0.97 / 0.93 | 0.0 | FAIL = freeze at the first / second riser (numbers: slip ≈ 0) |
| g2_s3c_fix_flat_first.gif | 3.843 / 3.588 | 5.98 | 0.543 | 0.339 | 0.71 / 0.65 | 0.049 | crosses at 0.52–0.54 m/s; diag 0.71–0.75 vs lateral 0.65–0.69 (numbers) |
| g2_s3c_fix_flat_minprog.gif | 3.828 / 3.744 | 6.24 | 0.521 | 0.338 | 0.75 / 0.69 | 0.048 | crosses at 0.52–0.54 m/s; diag 0.71–0.75 vs lateral 0.65–0.69 (numbers) |
| g2_s3c_fix_rough_04_first.gif | 3.838 / 3.504 | 5.84 | 0.557 | 0.342 | 0.81 / 0.67 | 0.048 | crosses (numbers) |
| g2_s3c_fix_rough_04_minprog.gif | 3.83 / 3.768 | 6.28 | 0.518 | 0.341 | 0.75 / 0.61 | 0.047 | crosses (numbers) |
| g2_s3c_fix_slope_up_20_first.gif | 3.754 / 3.912 | 6.52 | 0.498 | 0.352 | 0.8 / 0.57 | 0.045 | crosses, slower: 0.40–0.50 m/s (numbers) |
| g2_s3c_fix_slope_up_20_minprog.gif | 3.695 / 4.824 | 8.04 | 0.404 | 0.353 | 0.84 / 0.66 | 0.043 | crosses, slower: 0.40–0.50 m/s (numbers) |
| g2_s3c_fix_stairs_up_10_first.gif | 3.66 / 6.828 | 11.38 | 0.286 | 0.315 | 0.73 / 0.56 | 0.042 | climbs slowly, 0.29 m/s, crosses at 11.4 s (numbers) |
| g2_s3c_fix_stairs_up_10_minprog.gif | 1.137 / 11.988 | -1.0 | 0.057 | 0.398 | 0.97 / 0.95 | 0.004 | FAIL = FREEZE **before the first step**: walks to ≈ 1.1 m and stands in front of the riser from ≈ 4 s (strip viewed). This is the predicted side-effect of the collision penalty (PLAN §8.3d caveat) |
| g2_s3c_fix_stairs_up_15_first.gif | 1.426 / 11.988 | -1.0 | 0.071 | 0.327 | 0.72 / 0.7 | 0.004 | FAIL = freeze in front of / on the first riser (numbers) |
| g2_s3c_fix_stairs_up_15_minprog.gif | 1.113 / 11.988 | -1.0 | 0.056 | 0.396 | 0.99 / 0.98 | 0.006 | FAIL = freeze in front of / on the first riser (numbers) |

**G2 video gate (§8.3d rule winner s3a):** on the cells it passes, it walks and climbs, with no stand-still, shuffle or
crouch. The gate passes formally.

But all S3 arms are worse on stairs than their start (G1, it 150), and every stair failure is a **freeze**. With the
collision fix, the freeze comes *before* the first step. S_star for the final evaluation is therefore the G1 winner
(PLAN §8.3e).
