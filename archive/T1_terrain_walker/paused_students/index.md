# Paused students snapshot (seed 0, DAgger it 600, recipe v2): quick screen

Paused by the user on 2026-12-14 (T1-S redirect). Isaac quick screen: 16 episodes per cell, terrain seed 1234,
spawn seed 100, num-rows 1 (same protocol as the SNN gates A/B). Clips: rule fixed in advance, i.e. the first
recorded episode and the lowest-progress recorded episode per cell. Rendered by MuJoCo kinematic replay.

| arm | flat success / falls | rough_04 success / falls | slope_up_20 success / falls | stairs_up_10 success / falls |
|---|---|---|---|---|
| p_mlp | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| b_mlp | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.94 / 0.00 |
| b_gru | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.94 / 0.00 |

| clip | forward / commanded (m) | t_cross (s) | speed (m/s) | base h (m) | diag / lateral | slip (m/s) | verdict |
|---|---|---|---|---|---|---|---|
| paused_p_mlp_flat_first.gif | 3.883 / 3.372 | 5.62 | 0.578 | 0.336 | 0.82 / 0.61 | 0.05 | trot (strip viewed), commanded speed, 0.34 m, no slip |
| paused_p_mlp_flat_minprog.gif | 3.876 / 3.42 | 5.7 | 0.57 | 0.336 | 0.82 / 0.6 | 0.05 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_p_mlp_rough_04_first.gif | 3.885 / 3.204 | 5.34 | 0.609 | 0.334 | 0.79 / 0.59 | 0.048 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_p_mlp_rough_04_minprog.gif | 3.879 / 3.564 | 5.94 | 0.547 | 0.336 | 0.8 / 0.63 | 0.049 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_p_mlp_slope_up_20_first.gif | 3.813 / 3.24 | 5.4 | 0.602 | 0.338 | 0.81 / 0.54 | 0.05 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_p_mlp_slope_up_20_minprog.gif | 3.881 / 3.576 | 5.96 | 0.545 | 0.338 | 0.81 / 0.59 | 0.051 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_p_mlp_stairs_up_10_first.gif | 3.747 / 3.708 | 6.18 | 0.526 | 0.305 | 0.86 / 0.38 | 0.052 | climbs steadily in a trot, 0.53 m/s, 0.31 m (gait numbers) |
| paused_p_mlp_stairs_up_10_minprog.gif | 3.693 / 4.74 | 7.9 | 0.411 | 0.309 | 0.8 / 0.45 | 0.049 | climbs and crosses at 8.8 s, slower (0.41 m/s), normal height; no stall (strip viewed) |
| paused_b_mlp_flat_first.gif | 3.86 / 3.444 | 5.74 | 0.566 | 0.339 | 0.76 / 0.59 | 0.048 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_mlp_flat_minprog.gif | 3.88 / 3.492 | 5.82 | 0.558 | 0.339 | 0.77 / 0.56 | 0.048 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_mlp_rough_04_first.gif | 3.884 / 3.252 | 5.42 | 0.6 | 0.341 | 0.82 / 0.56 | 0.047 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_mlp_rough_04_minprog.gif | 3.881 / 3.516 | 5.86 | 0.555 | 0.341 | 0.8 / 0.6 | 0.048 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_mlp_slope_up_20_first.gif | 3.806 / 3.372 | 5.62 | 0.578 | 0.324 | 0.74 / 0.63 | 0.048 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_mlp_slope_up_20_minprog.gif | 3.796 / 3.684 | 6.14 | 0.529 | 0.324 | 0.75 / 0.62 | 0.049 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_mlp_stairs_up_10_first.gif | 3.541 / 4.68 | 7.8 | 0.417 | 0.3 | 0.82 / 0.43 | 0.047 | crosses at 7.8 s, slower (0.42 m/s), trot, 0.30 m (gait numbers) |
| paused_b_mlp_stairs_up_10_minprog.gif | 2.13 / 11.988 | -1.0 | 0.107 | 0.395 | 0.96 / 0.88 | 0.0 | FAIL: walks into the first steps, rears up with its front feet on a step (base 0.40 m) and stays stuck pawing for 16 s; no fall (strip viewed) |
| paused_b_gru_flat_first.gif | 3.871 / 3.384 | 5.64 | 0.576 | 0.335 | 0.75 / 0.64 | 0.05 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_gru_flat_minprog.gif | 3.87 / 3.432 | 5.72 | 0.568 | 0.335 | 0.75 / 0.63 | 0.05 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_gru_rough_04_first.gif | 3.883 / 3.24 | 5.4 | 0.602 | 0.338 | 0.79 / 0.6 | 0.048 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_gru_rough_04_minprog.gif | 3.886 / 3.468 | 5.78 | 0.562 | 0.337 | 0.78 / 0.61 | 0.048 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_gru_slope_up_20_first.gif | 3.824 / 3.252 | 5.42 | 0.6 | 0.335 | 0.8 / 0.6 | 0.051 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_gru_slope_up_20_minprog.gif | 3.841 / 3.576 | 5.96 | 0.545 | 0.336 | 0.79 / 0.64 | 0.051 | trot (diag > lateral), at or near commanded speed, normal height 0.32-0.34 m, slip at teacher level (gait numbers; not viewed frame by frame) |
| paused_b_gru_stairs_up_10_first.gif | 3.393 / 6.36 | 10.6 | 0.307 | 0.267 | 0.79 / 0.41 | 0.043 | crosses at 10.6 s but crouched (median 0.27 m), with repeated base drops at step edges and a 2 s stall (gait diagram viewed) |
| paused_b_gru_stairs_up_10_minprog.gif | 1.18 / 11.988 | -1.0 | 0.059 | 0.263 | 0.98 / 0.95 | 0.0 | FAIL: crouches at the foot of the stairs (0.26 m) and stays stuck for 16 s; no fall (strip viewed) |

Summary: at it 600 all three paused students walk properly on flat / rough_04 / slope_up_20. On 10 cm stairs:
* p_mlp crosses 16/16;
* the blind students cross 15/16, and their one failure each is a stuck stall at the first steps (b_mlp rears
  up, b_gru crouches), not a fall;
* b_gru also climbs crouched with knocks when it does cross.
At it 325 (gate B), with fewer DAgger iterations, the blind stairs success was 0.25 / 0.44; it 600 is much better.
These students are paused (user, 2026-12-14). They are a reference only.
