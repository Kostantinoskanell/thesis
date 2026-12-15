# T1-S gate `g1` (G1: S2 winner by rule = imit none, it 150; s1_p = S1b init)

Isaac quick screen: 16 episodes per cell, terrain seed 1234, spawn seed 100, num-rows 1 (T1 gate protocol).
Clips: rule fixed in advance, i.e. the first recorded episode and the lowest-progress recorded episode per
cell. Rendered by MuJoCo kinematic replay.

| arm | flat success / falls | rough_04 success / falls | slope_up_20 success / falls | stairs_up_10 success / falls | stairs_up_15 success / falls |
|---|---|---|---|---|---|
| g1_none | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.56 / 0.00 |
| s1_p | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.31 / 0.00 |

| clip | forward / commanded (m) | t_cross (s) | speed (m/s) | base h (m) | diag / lateral | slip (m/s) | verdict |
|---|---|---|---|---|---|---|---|
| g1_g1_none_flat_first.gif | 3.853 / 3.384 | 5.64 | 0.576 | 0.335 | 0.76 / 0.68 | 0.05 | trot at ≈ 95 % of commanded speed, 0.335 m, no slip (numbers; gait similar to S1) |
| g1_g1_none_flat_minprog.gif | 3.852 / 3.456 | 5.76 | 0.564 | 0.336 | 0.77 / 0.71 | 0.05 | trot at ≈ 95 % of commanded speed, 0.335 m, no slip (numbers; gait similar to S1) |
| g1_g1_none_rough_04_first.gif | 3.882 / 3.312 | 5.52 | 0.589 | 0.331 | 0.82 / 0.65 | 0.048 | trots across at commanded speed, steady height, crosses at 5.5–6 s (minprog strip viewed) |
| g1_g1_none_rough_04_minprog.gif | 3.883 / 3.648 | 6.08 | 0.535 | 0.335 | 0.83 / 0.67 | 0.048 | trots across at commanded speed, steady height, crosses at 5.5–6 s (minprog strip viewed) |
| g1_g1_none_slope_up_20_first.gif | 3.802 / 3.348 | 5.58 | 0.582 | 0.334 | 0.79 / 0.61 | 0.049 | trot up the slope at 0.54–0.58 m/s, 0.334 m (numbers) |
| g1_g1_none_slope_up_20_minprog.gif | 3.856 / 3.6 | 6.0 | 0.542 | 0.338 | 0.83 / 0.63 | 0.051 | trot up the slope at 0.54–0.58 m/s, 0.334 m (numbers) |
| g1_g1_none_stairs_up_10_first.gif | 3.835 / 4.5 | 7.5 | 0.433 | 0.301 | 0.81 / 0.45 | 0.048 | **CLIMBS**: diagonal trot (0.81 vs lateral 0.45), foot lifts to 15 cm, base sawtooth at every step; 0.31–0.43 m/s vs 0.6 commanded; crosses at 7.5 / 10.3 s (first gait + minprog strip viewed) |
| g1_g1_none_stairs_up_10_minprog.gif | 3.833 / 6.204 | 10.34 | 0.314 | 0.277 | 0.82 / 0.49 | 0.047 | **CLIMBS**: diagonal trot (0.81 vs lateral 0.45), foot lifts to 15 cm, base sawtooth at every step; 0.31–0.43 m/s vs 0.6 commanded; crosses at 7.5 / 10.3 s (first gait + minprog strip viewed) |
| g1_g1_none_stairs_up_15_first.gif | 1.427 / 11.988 | -1.0 | 0.071 | 0.326 | 0.98 / 0.95 | 0.0 | FAIL = **FREEZE**: walks to the first 15 cm riser (≈ 1.43 m), then from ≈ 4 s stands with all feet down (diag/lat 0.98/0.95, slip 0) until time-out; no fall (first strip viewed; minprog is the same episode type) |
| g1_g1_none_stairs_up_15_minprog.gif | 1.427 / 11.988 | -1.0 | 0.071 | 0.325 | 0.99 / 0.96 | 0.0 | FAIL = **FREEZE**: walks to the first 15 cm riser (≈ 1.43 m), then from ≈ 4 s stands with all feet down (diag/lat 0.98/0.95, slip 0) until time-out; no fall (first strip viewed; minprog is the same episode type) |
| g1_s1_p_flat_first.gif | 3.873 / 3.48 | 5.8 | 0.56 | 0.334 | 0.78 / 0.7 | 0.049 | trot, commanded speed (numbers) |
| g1_s1_p_flat_minprog.gif | 3.873 / 3.48 | 5.8 | 0.56 | 0.334 | 0.78 / 0.7 | 0.049 | trot, commanded speed (numbers) |
| g1_s1_p_rough_04_first.gif | 3.92 / 3.204 | 5.34 | 0.609 | 0.337 | 0.82 / 0.62 | 0.049 | trot, commanded speed (numbers) |
| g1_s1_p_rough_04_minprog.gif | 3.869 / 3.564 | 5.94 | 0.547 | 0.334 | 0.79 / 0.64 | 0.048 | trot, commanded speed (numbers) |
| g1_s1_p_slope_up_20_first.gif | 3.846 / 3.264 | 5.44 | 0.597 | 0.338 | 0.82 / 0.61 | 0.05 | trot up the slope (numbers) |
| g1_s1_p_slope_up_20_minprog.gif | 3.852 / 3.588 | 5.98 | 0.543 | 0.336 | 0.78 / 0.61 | 0.05 | trot up the slope (numbers) |
| g1_s1_p_stairs_up_10_first.gif | 3.44 / 4.392 | 7.32 | 0.444 | 0.297 | 0.82 / 0.4 | 0.046 | climbs, 0.41–0.44 m/s (numbers; same gait signature as the winner) |
| g1_s1_p_stairs_up_10_minprog.gif | 3.402 / 4.8 | 8.0 | 0.406 | 0.297 | 0.79 / 0.46 | 0.05 | climbs, 0.41–0.44 m/s (numbers; same gait signature as the winner) |
| g1_s1_p_stairs_up_15_first.gif | 1.407 / 11.988 | -1.0 | 0.07 | 0.327 | 0.98 / 0.95 | 0.001 | FAIL = freeze at the first riser, the same as the winner (numbers: slip ≈ 0, all feet in stance) |
| g1_s1_p_stairs_up_15_minprog.gif | 1.406 / 11.988 | -1.0 | 0.07 | 0.333 | 0.82 / 0.79 | 0.002 | FAIL = freeze at the first riser, the same as the winner (numbers: slip ≈ 0, all feet in stance) |

**G1 video gate (rule §8.3):** the winner `none` trots and climbs on the cells it passes, and shows no stand-still,
shuffle or crouch-walk there. **Gate passed.**

Its failure mode on 15 cm stairs is a freeze in front of the first riser. That is not a fall, and the S1b init does
the same.

S2 changed little relative to S1b: stairs_up_15 went 0.31 → 0.56, which is 5 vs 9 of 16 and within binomial noise.
