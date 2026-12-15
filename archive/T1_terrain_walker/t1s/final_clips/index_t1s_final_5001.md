# T1-S gate `t1s_final_5001` (teacher vs S_star, all 32 cells)

FINAL evaluation (pre-registered), terrain seed 5001 / spawn 6001, 32 episodes per cell (4 recorded); success / falls in the table are seed 5001 only (all-seed results: t1s/final_results.md).
Clips: rule fixed in advance, i.e. the first recorded episode and the lowest-progress recorded episode per
cell. Rendered by MuJoCo kinematic replay.

| arm | flat success / falls | rough_02 success / falls | rough_04 success / falls | rough_06 success / falls | rough_08 success / falls | slope_up_10 success / falls | slope_down_10 success / falls | slope_up_20 success / falls | slope_down_20 success / falls | slope_up_30 success / falls | slope_down_30 success / falls | slope_up_40 success / falls | slope_down_40 success / falls | stairs_up_05 success / falls | stairs_down_05 success / falls | stairs_up_10 success / falls | stairs_down_10 success / falls | stairs_up_15 success / falls | stairs_down_15 success / falls | stairs_up_20 success / falls | stairs_down_20 success / falls | stairs_up_25 success / falls | stairs_down_25 success / falls | boxes_05 success / falls | boxes_10 success / falls | boxes_15 success / falls | gap_10 success / falls | gap_20 success / falls | gap_30 success / falls | obstacles_05 success / falls | obstacles_10 success / falls | obstacles_15 success / falls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S_star | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.28 / 0.00 | 0.97 / 0.03 | 0.00 / 0.00 | 0.94 / 0.06 | 0.00 / 0.00 | 0.78 / 0.22 | 1.00 / 0.00 | 1.00 / 0.00 | 0.81 / 0.06 | 0.88 / 0.03 | 0.03 / 0.97 | 0.03 / 0.91 | 1.00 / 0.00 | 0.94 / 0.03 | 0.84 / 0.09 |
| teacher | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.94 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.94 / 0.00 | 1.00 / 0.00 | 0.19 / 0.00 | 0.97 / 0.03 | 0.00 / 0.00 | 0.97 / 0.03 | 0.00 / 0.00 | 0.81 / 0.19 | 1.00 / 0.00 | 0.97 / 0.00 | 0.78 / 0.06 | 0.91 / 0.03 | 0.09 / 0.78 | 0.00 / 0.69 | 1.00 / 0.00 | 0.94 / 0.00 | 0.84 / 0.03 |

Verdict column: "EYE" = strip / gait plot viewed by me (written 02:50-03:20 on 12-15, after the statistics had been computed: order deviation, README section 6); "auto" = generated from the gait metrics of the clip, not eye-checked.

| clip | forward / commanded (m) | t_cross (s) | speed (m/s) | base h (m) | diag / lateral | slip (m/s) | verdict |
|---|---|---|---|---|---|---|---|
| t1s_final_5001_S_star_flat_first.gif | 3.896 / 3.252 | 5.42 | 0.6 | 0.335 | 0.8 / 0.72 | 0.05 | EYE: walks, tracks 0.6 m/s exactly; rear legs trot regularly (~2 Hz, 4-7 cm swing); front feet swing low (<2-6 cm) and irregularly, more shuffle-like than the teacher's regular low front swing. Height 0.335 m, slip = teacher. |
| t1s_final_5001_S_star_flat_minprog.gif | 3.826 / 3.36 | 5.6 | 0.58 | 0.335 | 0.79 / 0.74 | 0.05 | auto (metrics, not eye-checked): crossed at 5.6 s, 0.58 m/s, h 0.335 m, diag 0.79 |
| t1s_final_5001_S_star_rough_02_first.gif | 3.873 / 3.252 | 5.42 | 0.6 | 0.335 | 0.78 / 0.65 | 0.049 | auto (metrics, not eye-checked): crossed at 5.42 s, 0.6 m/s, h 0.335 m, diag 0.78 |
| t1s_final_5001_S_star_rough_02_minprog.gif | 3.865 / 3.336 | 5.56 | 0.585 | 0.336 | 0.79 / 0.69 | 0.049 | auto (metrics, not eye-checked): crossed at 5.56 s, 0.585 m/s, h 0.336 m, diag 0.79 |
| t1s_final_5001_S_star_rough_04_first.gif | 3.841 / 3.276 | 5.46 | 0.595 | 0.337 | 0.8 / 0.68 | 0.048 | auto (metrics, not eye-checked): crossed at 5.46 s, 0.595 m/s, h 0.337 m, diag 0.8 |
| t1s_final_5001_S_star_rough_04_minprog.gif | 3.865 / 3.48 | 5.8 | 0.56 | 0.329 | 0.78 / 0.65 | 0.05 | EYE (H1d): walks across 4 cm rough at 0.56 m/s, legs alternate, crosses at 5.8 s. PASS. |
| t1s_final_5001_S_star_rough_06_first.gif | 3.827 / 3.612 | 6.02 | 0.54 | 0.333 | 0.8 / 0.67 | 0.048 | auto (metrics, not eye-checked): crossed at 6.02 s, 0.54 m/s, h 0.333 m, diag 0.8 |
| t1s_final_5001_S_star_rough_06_minprog.gif | 3.827 / 3.612 | 6.02 | 0.54 | 0.333 | 0.8 / 0.67 | 0.048 | auto (metrics, not eye-checked): crossed at 6.02 s, 0.54 m/s, h 0.333 m, diag 0.8 |
| t1s_final_5001_S_star_rough_08_first.gif | 3.853 / 3.528 | 5.88 | 0.553 | 0.33 | 0.81 / 0.6 | 0.048 | auto (metrics, not eye-checked): crossed at 5.88 s, 0.553 m/s, h 0.33 m, diag 0.81 |
| t1s_final_5001_S_star_rough_08_minprog.gif | 3.843 / 3.72 | 6.2 | 0.524 | 0.33 | 0.77 / 0.56 | 0.05 | EYE: crosses 8 cm rough at 7.1 s, steady height, no stumble visible. |
| t1s_final_5001_S_star_slope_up_10_first.gif | 3.822 / 3.12 | 5.2 | 0.625 | 0.337 | 0.81 / 0.62 | 0.049 | auto (metrics, not eye-checked): crossed at 5.2 s, 0.625 m/s, h 0.337 m, diag 0.81 |
| t1s_final_5001_S_star_slope_up_10_minprog.gif | 3.85 / 3.504 | 5.84 | 0.557 | 0.338 | 0.78 / 0.62 | 0.049 | auto (metrics, not eye-checked): crossed at 5.84 s, 0.557 m/s, h 0.338 m, diag 0.78 |
| t1s_final_5001_S_star_slope_down_10_first.gif | 3.868 / 3.252 | 5.42 | 0.6 | 0.331 | 0.75 / 0.65 | 0.048 | auto (metrics, not eye-checked): crossed at 5.42 s, 0.6 m/s, h 0.331 m, diag 0.75 |
| t1s_final_5001_S_star_slope_down_10_minprog.gif | 3.878 / 3.48 | 5.8 | 0.56 | 0.332 | 0.77 / 0.68 | 0.049 | auto (metrics, not eye-checked): crossed at 5.8 s, 0.56 m/s, h 0.332 m, diag 0.77 |
| t1s_final_5001_S_star_slope_up_20_first.gif | 3.847 / 3.564 | 5.94 | 0.547 | 0.339 | 0.77 / 0.59 | 0.049 | auto (metrics, not eye-checked): crossed at 5.94 s, 0.547 m/s, h 0.339 m, diag 0.77 |
| t1s_final_5001_S_star_slope_up_20_minprog.gif | 3.847 / 3.564 | 5.94 | 0.547 | 0.339 | 0.77 / 0.59 | 0.049 | EYE (H1d): walks up the 20 deg slope, legs alternate, crosses. PASS. |
| t1s_final_5001_S_star_slope_down_20_first.gif | 3.863 / 3.264 | 5.44 | 0.597 | 0.33 | 0.77 / 0.72 | 0.048 | auto (metrics, not eye-checked): crossed at 5.44 s, 0.597 m/s, h 0.33 m, diag 0.77 |
| t1s_final_5001_S_star_slope_down_20_minprog.gif | 3.859 / 3.288 | 5.48 | 0.593 | 0.329 | 0.71 / 0.67 | 0.049 | auto (metrics, not eye-checked): crossed at 5.48 s, 0.593 m/s, h 0.329 m, diag 0.71 |
| t1s_final_5001_S_star_slope_up_30_first.gif | 3.831 / 3.54 | 5.9 | 0.551 | 0.336 | 0.78 / 0.6 | 0.051 | auto (metrics, not eye-checked): crossed at 5.9 s, 0.551 m/s, h 0.336 m, diag 0.78 |
| t1s_final_5001_S_star_slope_up_30_minprog.gif | 3.778 / 3.732 | 6.22 | 0.523 | 0.341 | 0.83 / 0.6 | 0.051 | auto (metrics, not eye-checked): crossed at 6.22 s, 0.523 m/s, h 0.341 m, diag 0.83 |
| t1s_final_5001_S_star_slope_down_30_first.gif | 3.824 / 3.552 | 5.92 | 0.549 | 0.332 | 0.78 / 0.72 | 0.047 | auto (metrics, not eye-checked): crossed at 5.92 s, 0.549 m/s, h 0.332 m, diag 0.78 |
| t1s_final_5001_S_star_slope_down_30_minprog.gif | 3.824 / 3.552 | 5.92 | 0.549 | 0.332 | 0.78 / 0.72 | 0.047 | auto (metrics, not eye-checked): crossed at 5.92 s, 0.549 m/s, h 0.332 m, diag 0.78 |
| t1s_final_5001_S_star_slope_up_40_first.gif | 3.638 / 4.716 | 7.86 | 0.413 | 0.335 | 0.79 / 0.53 | 0.05 | EYE: climbs 40 deg slope steadily, slower (0.41 m/s), crosses at 8.8 s. |
| t1s_final_5001_S_star_slope_up_40_minprog.gif | 3.638 / 4.716 | 7.86 | 0.413 | 0.335 | 0.79 / 0.53 | 0.05 | auto (metrics, not eye-checked): crossed at 7.86 s, 0.413 m/s, h 0.335 m, diag 0.79 |
| t1s_final_5001_S_star_slope_down_40_first.gif | 3.826 / 3.36 | 5.6 | 0.58 | 0.334 | 0.75 / 0.63 | 0.049 | auto (metrics, not eye-checked): crossed at 5.6 s, 0.58 m/s, h 0.334 m, diag 0.75 |
| t1s_final_5001_S_star_slope_down_40_minprog.gif | 3.837 / 3.552 | 5.92 | 0.549 | 0.335 | 0.76 / 0.61 | 0.047 | auto (metrics, not eye-checked): crossed at 5.92 s, 0.549 m/s, h 0.335 m, diag 0.76 |
| t1s_final_5001_S_star_stairs_up_05_first.gif | 3.829 / 3.516 | 5.86 | 0.555 | 0.326 | 0.81 / 0.45 | 0.05 | auto (metrics, not eye-checked): crossed at 5.86 s, 0.555 m/s, h 0.326 m, diag 0.81 |
| t1s_final_5001_S_star_stairs_up_05_minprog.gif | 3.829 / 3.516 | 5.86 | 0.555 | 0.326 | 0.81 / 0.45 | 0.05 | auto (metrics, not eye-checked): crossed at 5.86 s, 0.555 m/s, h 0.326 m, diag 0.81 |
| t1s_final_5001_S_star_stairs_down_05_first.gif | 3.854 / 3.384 | 5.64 | 0.576 | 0.334 | 0.79 / 0.64 | 0.048 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.334 m, diag 0.79 |
| t1s_final_5001_S_star_stairs_down_05_minprog.gif | 3.854 / 3.384 | 5.64 | 0.576 | 0.334 | 0.79 / 0.64 | 0.048 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.334 m, diag 0.79 |
| t1s_final_5001_S_star_stairs_up_10_first.gif | 3.725 / 3.732 | 6.22 | 0.523 | 0.318 | 0.82 / 0.37 | 0.05 | EYE (side-by-side with teacher): climbs to the top, crosses at 7.2 s vs teacher 6.8 s. PASS. |
| t1s_final_5001_S_star_stairs_up_10_minprog.gif | 3.836 / 5.184 | 8.64 | 0.376 | 0.3 | 0.78 / 0.5 | 0.049 | EYE (H1d): climbs the 10 cm flight tread by tread to the top platform (slowest recorded episode, 0.38 m/s), all four feet lift (duty 0.68-0.79, clearance 17 cm). PASS. |
| t1s_final_5001_S_star_stairs_down_10_first.gif | 3.875 / 3.6 | 6.0 | 0.542 | 0.337 | 0.71 / 0.56 | 0.048 | auto (metrics, not eye-checked): crossed at 6.0 s, 0.542 m/s, h 0.337 m, diag 0.71 |
| t1s_final_5001_S_star_stairs_down_10_minprog.gif | 3.875 / 3.6 | 6.0 | 0.542 | 0.337 | 0.71 / 0.56 | 0.048 | auto (metrics, not eye-checked): crossed at 6.0 s, 0.542 m/s, h 0.337 m, diag 0.71 |
| t1s_final_5001_S_star_stairs_up_15_first.gif | 1.448 / 11.988 | -1.0 | 0.072 | 0.323 | 0.98 / 0.94 | 0.005 | EYE: climbs 1-2 treads, then stands with front legs on a riser from ~4 s to 20 s. STUCK, no fall. Same riser where the teacher stalls in the side-by-side. |
| t1s_final_5001_S_star_stairs_up_15_minprog.gif | 1.448 / 11.988 | -1.0 | 0.072 | 0.323 | 0.98 / 0.94 | 0.005 | auto (metrics, not eye-checked): STUCK / did not cross: 1.448 m of 11.988 m, no fall |
| t1s_final_5001_S_star_stairs_down_15_first.gif | 3.845 / 4.08 | 6.8 | 0.478 | 0.331 | 0.66 / 0.64 | 0.046 | auto (metrics, not eye-checked): crossed at 6.8 s, 0.478 m/s, h 0.331 m, diag 0.66 |
| t1s_final_5001_S_star_stairs_down_15_minprog.gif | 3.905 / 4.368 | 7.28 | 0.446 | 0.336 | 0.71 / 0.62 | 0.046 | auto (metrics, not eye-checked): crossed at 7.28 s, 0.446 m/s, h 0.336 m, diag 0.71 |
| t1s_final_5001_S_star_stairs_up_20_first.gif | 1.36 / 11.988 | -1.0 | 0.068 | 0.314 | 0.99 / 0.96 | 0.001 | auto (metrics, not eye-checked): STUCK / did not cross: 1.36 m of 11.988 m, no fall |
| t1s_final_5001_S_star_stairs_up_20_minprog.gif | 1.283 / 11.988 | -1.0 | 0.064 | 0.308 | 0.96 / 0.93 | 0.004 | auto (metrics, not eye-checked): STUCK / did not cross: 1.283 m of 11.988 m, no fall |
| t1s_final_5001_S_star_stairs_down_20_first.gif | 3.855 / 3.924 | 6.54 | 0.497 | 0.343 | 0.65 / 0.46 | 0.049 | auto (metrics, not eye-checked): crossed at 6.54 s, 0.497 m/s, h 0.343 m, diag 0.65 |
| t1s_final_5001_S_star_stairs_down_20_minprog.gif | 3.892 / 4.488 | 7.48 | 0.434 | 0.338 | 0.66 / 0.59 | 0.05 | auto (metrics, not eye-checked): crossed at 7.48 s, 0.434 m/s, h 0.338 m, diag 0.66 |
| t1s_final_5001_S_star_stairs_up_25_first.gif | 1.102 / 11.988 | -1.0 | 0.055 | 0.397 | 0.99 / 0.97 | 0.001 | auto (metrics, not eye-checked): STUCK / did not cross: 1.102 m of 11.988 m, no fall |
| t1s_final_5001_S_star_stairs_up_25_minprog.gif | 1.097 / 11.988 | -1.0 | 0.055 | 0.395 | 0.99 / 0.96 | 0.004 | auto (metrics, not eye-checked): STUCK / did not cross: 1.097 m of 11.988 m, no fall |
| t1s_final_5001_S_star_stairs_down_25_first.gif | 3.846 / 4.188 | 6.98 | 0.466 | 0.337 | 0.51 / 0.6 | 0.053 | auto (metrics, not eye-checked): crossed at 6.98 s, 0.466 m/s, h 0.337 m, diag 0.51 |
| t1s_final_5001_S_star_stairs_down_25_minprog.gif | 3.908 / 4.404 | 7.34 | 0.443 | 0.337 | 0.47 / 0.71 | 0.052 | EYE: walks down the 25 cm flight step by step, crosses at 8.3 s. |
| t1s_final_5001_S_star_boxes_05_first.gif | 3.867 / 3.18 | 5.3 | 0.613 | 0.336 | 0.81 / 0.63 | 0.049 | auto (metrics, not eye-checked): crossed at 5.3 s, 0.613 m/s, h 0.336 m, diag 0.81 |
| t1s_final_5001_S_star_boxes_05_minprog.gif | 3.87 / 3.588 | 5.98 | 0.543 | 0.331 | 0.78 / 0.66 | 0.05 | auto (metrics, not eye-checked): crossed at 5.98 s, 0.543 m/s, h 0.331 m, diag 0.78 |
| t1s_final_5001_S_star_boxes_10_first.gif | 3.811 / 3.432 | 5.72 | 0.568 | 0.35 | 0.74 / 0.53 | 0.049 | auto (metrics, not eye-checked): crossed at 5.72 s, 0.568 m/s, h 0.35 m, diag 0.74 |
| t1s_final_5001_S_star_boxes_10_minprog.gif | 3.829 / 3.468 | 5.78 | 0.562 | 0.325 | 0.71 / 0.55 | 0.051 | auto (metrics, not eye-checked): crossed at 5.78 s, 0.562 m/s, h 0.325 m, diag 0.71 |
| t1s_final_5001_S_star_boxes_15_first.gif | 2.431 / 11.988 | -1.0 | 0.122 | 0.173 | 0.83 / 0.79 | 0.002 | auto (metrics, not eye-checked): STUCK / did not cross: 2.431 m of 11.988 m, no fall |
| t1s_final_5001_S_star_boxes_15_minprog.gif | 2.431 / 11.988 | -1.0 | 0.122 | 0.173 | 0.83 / 0.79 | 0.002 | EYE: wedged on a 15 cm box with front legs up from ~4 s; STUCK, no fall. |
| t1s_final_5001_S_star_gap_10_first.gif | 3.855 / 3.948 | 6.58 | 0.494 | 0.338 | 0.71 / 0.65 | 0.051 | auto (metrics, not eye-checked): crossed at 6.58 s, 0.494 m/s, h 0.338 m, diag 0.71 |
| t1s_final_5001_S_star_gap_10_minprog.gif | 3.855 / 3.948 | 6.58 | 0.494 | 0.338 | 0.71 / 0.65 | 0.051 | auto (metrics, not eye-checked): crossed at 6.58 s, 0.494 m/s, h 0.338 m, diag 0.71 |
| t1s_final_5001_S_star_gap_20_first.gif | 1.926 / 4.092 | -1.0 | 0.282 | 0.38 | 0.45 / 0.62 | 0.057 | auto (metrics, not eye-checked): FELL |
| t1s_final_5001_S_star_gap_20_minprog.gif | 1.584 / 9.708 | -1.0 | 0.098 | 0.116 | 0.65 / 0.63 | 0.333 | EYE: front legs drop into the 20 cm gap at ~3 s, ends lying in the gap; FELL at 16 s. The teacher also fails gaps >= 20 cm (0.10). |
| t1s_final_5001_S_star_gap_30_first.gif | 2.045 / 3.936 | -1.0 | 0.312 | 0.385 | 0.43 / 0.7 | 0.052 | auto (metrics, not eye-checked): FELL |
| t1s_final_5001_S_star_gap_30_minprog.gif | 1.662 / 8.676 | -1.0 | 0.115 | 1.2 | 0.26 / 0.86 | 0.03 | auto (metrics, not eye-checked): FELL |
| t1s_final_5001_S_star_obstacles_05_first.gif | 3.863 / 3.492 | 5.82 | 0.558 | 0.332 | 0.78 / 0.7 | 0.048 | auto (metrics, not eye-checked): crossed at 5.82 s, 0.558 m/s, h 0.332 m, diag 0.78 |
| t1s_final_5001_S_star_obstacles_05_minprog.gif | 3.863 / 3.492 | 5.82 | 0.558 | 0.332 | 0.78 / 0.7 | 0.048 | auto (metrics, not eye-checked): crossed at 5.82 s, 0.558 m/s, h 0.332 m, diag 0.78 |
| t1s_final_5001_S_star_obstacles_10_first.gif | 3.874 / 3.384 | 5.64 | 0.576 | 0.337 | 0.78 / 0.68 | 0.049 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.337 m, diag 0.78 |
| t1s_final_5001_S_star_obstacles_10_minprog.gif | 2.313 / 11.988 | -1.0 | 0.116 | 0.345 | 0.56 / 0.53 | 0.001 | auto (metrics, not eye-checked): STUCK / did not cross: 2.313 m of 11.988 m, no fall |
| t1s_final_5001_S_star_obstacles_15_first.gif | 3.854 / 3.648 | 6.08 | 0.535 | 0.337 | 0.78 / 0.64 | 0.05 | auto (metrics, not eye-checked): crossed at 6.08 s, 0.535 m/s, h 0.337 m, diag 0.78 |
| t1s_final_5001_S_star_obstacles_15_minprog.gif | 2.69 / 11.988 | -1.0 | 0.135 | 0.217 | 0.56 / 0.52 | 0.035 | auto (metrics, not eye-checked): STUCK / did not cross: 2.69 m of 11.988 m, no fall |
| t1s_final_5001_teacher_flat_first.gif | 3.885 / 3.204 | 5.34 | 0.609 | 0.336 | 0.82 / 0.61 | 0.05 | EYE: regular trot ~1.9 Hz; front swing low (2-4 cm, FL mostly <2 cm), rear 4-5 cm. Reference gait. |
| t1s_final_5001_teacher_flat_minprog.gif | 3.882 / 3.264 | 5.44 | 0.597 | 0.336 | 0.79 / 0.64 | 0.049 | auto (metrics, not eye-checked): crossed at 5.44 s, 0.597 m/s, h 0.336 m, diag 0.79 |
| t1s_final_5001_teacher_rough_02_first.gif | 3.862 / 3.12 | 5.2 | 0.625 | 0.335 | 0.82 / 0.55 | 0.049 | auto (metrics, not eye-checked): crossed at 5.2 s, 0.625 m/s, h 0.335 m, diag 0.82 |
| t1s_final_5001_teacher_rough_02_minprog.gif | 3.867 / 3.312 | 5.52 | 0.589 | 0.337 | 0.82 / 0.69 | 0.049 | auto (metrics, not eye-checked): crossed at 5.52 s, 0.589 m/s, h 0.337 m, diag 0.82 |
| t1s_final_5001_teacher_rough_04_first.gif | 3.878 / 3.264 | 5.44 | 0.597 | 0.339 | 0.85 / 0.63 | 0.048 | auto (metrics, not eye-checked): crossed at 5.44 s, 0.597 m/s, h 0.339 m, diag 0.85 |
| t1s_final_5001_teacher_rough_04_minprog.gif | 3.856 / 3.384 | 5.64 | 0.576 | 0.333 | 0.79 / 0.59 | 0.049 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.333 m, diag 0.79 |
| t1s_final_5001_teacher_rough_06_first.gif | 3.877 / 3.444 | 5.74 | 0.566 | 0.338 | 0.8 / 0.58 | 0.048 | auto (metrics, not eye-checked): crossed at 5.74 s, 0.566 m/s, h 0.338 m, diag 0.8 |
| t1s_final_5001_teacher_rough_06_minprog.gif | 3.877 / 3.444 | 5.74 | 0.566 | 0.338 | 0.8 / 0.58 | 0.048 | auto (metrics, not eye-checked): crossed at 5.74 s, 0.566 m/s, h 0.338 m, diag 0.8 |
| t1s_final_5001_teacher_rough_08_first.gif | 3.839 / 3.348 | 5.58 | 0.582 | 0.339 | 0.82 / 0.62 | 0.048 | auto (metrics, not eye-checked): crossed at 5.58 s, 0.582 m/s, h 0.339 m, diag 0.82 |
| t1s_final_5001_teacher_rough_08_minprog.gif | 3.849 / 3.624 | 6.04 | 0.538 | 0.337 | 0.82 / 0.53 | 0.047 | auto (metrics, not eye-checked): crossed at 6.04 s, 0.538 m/s, h 0.337 m, diag 0.82 |
| t1s_final_5001_teacher_slope_up_10_first.gif | 3.893 / 2.988 | 4.98 | 0.653 | 0.341 | 0.86 / 0.59 | 0.051 | auto (metrics, not eye-checked): crossed at 4.98 s, 0.653 m/s, h 0.341 m, diag 0.86 |
| t1s_final_5001_teacher_slope_up_10_minprog.gif | 3.877 / 3.36 | 5.6 | 0.58 | 0.341 | 0.83 / 0.59 | 0.05 | auto (metrics, not eye-checked): crossed at 5.6 s, 0.58 m/s, h 0.341 m, diag 0.83 |
| t1s_final_5001_teacher_slope_down_10_first.gif | 3.877 / 3.264 | 5.44 | 0.597 | 0.332 | 0.76 / 0.62 | 0.048 | auto (metrics, not eye-checked): crossed at 5.44 s, 0.597 m/s, h 0.332 m, diag 0.76 |
| t1s_final_5001_teacher_slope_down_10_minprog.gif | 3.878 / 3.48 | 5.8 | 0.56 | 0.332 | 0.76 / 0.65 | 0.048 | auto (metrics, not eye-checked): crossed at 5.8 s, 0.56 m/s, h 0.332 m, diag 0.76 |
| t1s_final_5001_teacher_slope_up_20_first.gif | 3.851 / 3.42 | 5.7 | 0.57 | 0.344 | 0.82 / 0.56 | 0.051 | auto (metrics, not eye-checked): crossed at 5.7 s, 0.57 m/s, h 0.344 m, diag 0.82 |
| t1s_final_5001_teacher_slope_up_20_minprog.gif | 3.851 / 3.42 | 5.7 | 0.57 | 0.344 | 0.82 / 0.56 | 0.051 | auto (metrics, not eye-checked): crossed at 5.7 s, 0.57 m/s, h 0.344 m, diag 0.82 |
| t1s_final_5001_teacher_slope_down_20_first.gif | 3.862 / 3.264 | 5.44 | 0.597 | 0.325 | 0.75 / 0.64 | 0.046 | auto (metrics, not eye-checked): crossed at 5.44 s, 0.597 m/s, h 0.325 m, diag 0.75 |
| t1s_final_5001_teacher_slope_down_20_minprog.gif | 3.852 / 3.3 | 5.5 | 0.591 | 0.327 | 0.73 / 0.66 | 0.045 | auto (metrics, not eye-checked): crossed at 5.5 s, 0.591 m/s, h 0.327 m, diag 0.73 |
| t1s_final_5001_teacher_slope_up_30_first.gif | 3.845 / 3.528 | 5.88 | 0.553 | 0.34 | 0.81 / 0.47 | 0.051 | auto (metrics, not eye-checked): crossed at 5.88 s, 0.553 m/s, h 0.34 m, diag 0.81 |
| t1s_final_5001_teacher_slope_up_30_minprog.gif | 3.849 / 3.696 | 6.16 | 0.528 | 0.341 | 0.8 / 0.55 | 0.05 | auto (metrics, not eye-checked): crossed at 6.16 s, 0.528 m/s, h 0.341 m, diag 0.8 |
| t1s_final_5001_teacher_slope_down_30_first.gif | 3.839 / 3.576 | 5.96 | 0.545 | 0.327 | 0.75 / 0.6 | 0.044 | auto (metrics, not eye-checked): crossed at 5.96 s, 0.545 m/s, h 0.327 m, diag 0.75 |
| t1s_final_5001_teacher_slope_down_30_minprog.gif | 3.825 / 3.564 | 5.94 | 0.547 | 0.327 | 0.77 / 0.69 | 0.045 | auto (metrics, not eye-checked): crossed at 5.94 s, 0.547 m/s, h 0.327 m, diag 0.77 |
| t1s_final_5001_teacher_slope_up_40_first.gif | 3.867 / 4.608 | 7.68 | 0.423 | 0.342 | 0.85 / 0.54 | 0.052 | auto (metrics, not eye-checked): crossed at 7.68 s, 0.423 m/s, h 0.342 m, diag 0.85 |
| t1s_final_5001_teacher_slope_up_40_minprog.gif | 3.867 / 4.608 | 7.68 | 0.423 | 0.342 | 0.85 / 0.54 | 0.052 | auto (metrics, not eye-checked): crossed at 7.68 s, 0.423 m/s, h 0.342 m, diag 0.85 |
| t1s_final_5001_teacher_slope_down_40_first.gif | 3.787 / 3.588 | 5.98 | 0.543 | 0.331 | 0.76 / 0.7 | 0.044 | auto (metrics, not eye-checked): crossed at 5.98 s, 0.543 m/s, h 0.331 m, diag 0.76 |
| t1s_final_5001_teacher_slope_down_40_minprog.gif | 3.755 / 3.744 | 6.24 | 0.521 | 0.332 | 0.75 / 0.69 | 0.044 | auto (metrics, not eye-checked): crossed at 6.24 s, 0.521 m/s, h 0.332 m, diag 0.75 |
| t1s_final_5001_teacher_stairs_up_05_first.gif | 3.884 / 3.216 | 5.36 | 0.606 | 0.337 | 0.85 / 0.46 | 0.052 | auto (metrics, not eye-checked): crossed at 5.36 s, 0.606 m/s, h 0.337 m, diag 0.85 |
| t1s_final_5001_teacher_stairs_up_05_minprog.gif | 3.884 / 3.216 | 5.36 | 0.606 | 0.337 | 0.85 / 0.46 | 0.052 | auto (metrics, not eye-checked): crossed at 5.36 s, 0.606 m/s, h 0.337 m, diag 0.85 |
| t1s_final_5001_teacher_stairs_down_05_first.gif | 3.885 / 3.384 | 5.64 | 0.576 | 0.333 | 0.78 / 0.58 | 0.047 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.333 m, diag 0.78 |
| t1s_final_5001_teacher_stairs_down_05_minprog.gif | 3.885 / 3.384 | 5.64 | 0.576 | 0.333 | 0.78 / 0.58 | 0.047 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.333 m, diag 0.78 |
| t1s_final_5001_teacher_stairs_up_10_first.gif | 3.901 / 3.528 | 5.88 | 0.553 | 0.328 | 0.86 / 0.35 | 0.052 | auto (metrics, not eye-checked): crossed at 5.88 s, 0.553 m/s, h 0.328 m, diag 0.86 |
| t1s_final_5001_teacher_stairs_up_10_minprog.gif | 3.74 / 4.44 | 7.4 | 0.439 | 0.328 | 0.85 / 0.49 | 0.047 | auto (metrics, not eye-checked): crossed at 7.4 s, 0.439 m/s, h 0.328 m, diag 0.85 |
| t1s_final_5001_teacher_stairs_down_10_first.gif | 3.826 / 3.648 | 6.08 | 0.535 | 0.334 | 0.75 / 0.61 | 0.044 | auto (metrics, not eye-checked): crossed at 6.08 s, 0.535 m/s, h 0.334 m, diag 0.75 |
| t1s_final_5001_teacher_stairs_down_10_minprog.gif | 3.826 / 3.648 | 6.08 | 0.535 | 0.334 | 0.75 / 0.61 | 0.044 | auto (metrics, not eye-checked): crossed at 6.08 s, 0.535 m/s, h 0.334 m, diag 0.75 |
| t1s_final_5001_teacher_stairs_up_15_first.gif | 1.479 / 11.988 | -1.0 | 0.074 | 0.372 | 0.92 / 0.86 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 1.479 m of 11.988 m, no fall |
| t1s_final_5001_teacher_stairs_up_15_minprog.gif | 1.394 / 11.988 | -1.0 | 0.07 | 0.335 | 0.99 / 0.97 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 1.394 m of 11.988 m, no fall |
| t1s_final_5001_teacher_stairs_down_15_first.gif | 3.866 / 3.972 | 6.62 | 0.491 | 0.336 | 0.67 / 0.63 | 0.043 | auto (metrics, not eye-checked): crossed at 6.62 s, 0.491 m/s, h 0.336 m, diag 0.67 |
| t1s_final_5001_teacher_stairs_down_15_minprog.gif | 3.86 / 4.248 | 7.08 | 0.459 | 0.329 | 0.69 / 0.62 | 0.046 | auto (metrics, not eye-checked): crossed at 7.08 s, 0.459 m/s, h 0.329 m, diag 0.69 |
| t1s_final_5001_teacher_stairs_up_20_first.gif | 1.318 / 11.988 | -1.0 | 0.066 | 0.296 | 0.94 / 0.9 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 1.318 m of 11.988 m, no fall |
| t1s_final_5001_teacher_stairs_up_20_minprog.gif | 1.311 / 11.988 | -1.0 | 0.066 | 0.315 | 0.98 / 0.96 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 1.311 m of 11.988 m, no fall |
| t1s_final_5001_teacher_stairs_down_20_first.gif | 3.896 / 4.32 | 7.2 | 0.451 | 0.336 | 0.57 / 0.62 | 0.049 | auto (metrics, not eye-checked): crossed at 7.2 s, 0.451 m/s, h 0.336 m, diag 0.57 |
| t1s_final_5001_teacher_stairs_down_20_minprog.gif | 3.873 / 4.716 | 7.86 | 0.413 | 0.336 | 0.65 / 0.59 | 0.048 | auto (metrics, not eye-checked): crossed at 7.86 s, 0.413 m/s, h 0.336 m, diag 0.65 |
| t1s_final_5001_teacher_stairs_up_25_first.gif | 1.031 / 11.988 | -1.0 | 0.052 | 0.399 | 0.99 / 0.98 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 1.031 m of 11.988 m, no fall |
| t1s_final_5001_teacher_stairs_up_25_minprog.gif | 1.029 / 11.988 | -1.0 | 0.051 | 0.399 | 0.99 / 0.98 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 1.029 m of 11.988 m, no fall |
| t1s_final_5001_teacher_stairs_down_25_first.gif | 3.784 / 4.56 | 7.6 | 0.428 | 0.335 | 0.53 / 0.58 | 0.048 | auto (metrics, not eye-checked): crossed at 7.6 s, 0.428 m/s, h 0.335 m, diag 0.53 |
| t1s_final_5001_teacher_stairs_down_25_minprog.gif | 3.736 / 4.272 | 7.12 | 0.456 | 0.315 | 0.56 / 0.48 | 0.05 | auto (metrics, not eye-checked): crossed at 7.12 s, 0.456 m/s, h 0.315 m, diag 0.56 |
| t1s_final_5001_teacher_boxes_05_first.gif | 3.876 / 3.108 | 5.18 | 0.627 | 0.344 | 0.8 / 0.56 | 0.048 | auto (metrics, not eye-checked): crossed at 5.18 s, 0.627 m/s, h 0.344 m, diag 0.8 |
| t1s_final_5001_teacher_boxes_05_minprog.gif | 3.887 / 3.54 | 5.9 | 0.551 | 0.339 | 0.78 / 0.57 | 0.048 | auto (metrics, not eye-checked): crossed at 5.9 s, 0.551 m/s, h 0.339 m, diag 0.78 |
| t1s_final_5001_teacher_boxes_10_first.gif | 3.823 / 3.408 | 5.68 | 0.572 | 0.355 | 0.77 / 0.53 | 0.049 | auto (metrics, not eye-checked): crossed at 5.68 s, 0.572 m/s, h 0.355 m, diag 0.77 |
| t1s_final_5001_teacher_boxes_10_minprog.gif | 3.851 / 3.468 | 5.78 | 0.562 | 0.346 | 0.7 / 0.58 | 0.049 | auto (metrics, not eye-checked): crossed at 5.78 s, 0.562 m/s, h 0.346 m, diag 0.7 |
| t1s_final_5001_teacher_boxes_15_first.gif | 2.43 / 11.988 | -1.0 | 0.122 | 0.181 | 0.94 / 0.11 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 2.43 m of 11.988 m, no fall |
| t1s_final_5001_teacher_boxes_15_minprog.gif | 2.43 / 11.988 | -1.0 | 0.122 | 0.181 | 0.94 / 0.11 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 2.43 m of 11.988 m, no fall |
| t1s_final_5001_teacher_gap_10_first.gif | 3.883 / 3.552 | 5.92 | 0.549 | 0.338 | 0.72 / 0.6 | 0.05 | auto (metrics, not eye-checked): crossed at 5.92 s, 0.549 m/s, h 0.338 m, diag 0.72 |
| t1s_final_5001_teacher_gap_10_minprog.gif | 3.887 / 4.152 | 6.92 | 0.47 | 0.336 | 0.73 / 0.6 | 0.049 | auto (metrics, not eye-checked): crossed at 6.92 s, 0.47 m/s, h 0.336 m, diag 0.73 |
| t1s_final_5001_teacher_gap_20_first.gif | 1.771 / 4.548 | -1.0 | 0.234 | 0.39 | 0.38 / 0.71 | 0.044 | auto (metrics, not eye-checked): FELL |
| t1s_final_5001_teacher_gap_20_minprog.gif | 1.731 / 3.912 | -1.0 | 0.266 | 1.147 | 0.55 / 0.5 | 0.06 | auto (metrics, not eye-checked): FELL |
| t1s_final_5001_teacher_gap_30_first.gif | 1.529 / 2.16 | -1.0 | 0.425 | 0.347 | 0.68 / 0.54 | 0.047 | auto (metrics, not eye-checked): FELL |
| t1s_final_5001_teacher_gap_30_minprog.gif | 1.192 / 11.988 | -1.0 | 0.06 | 0.38 | 0.98 / 0.97 | 0.0 | auto (metrics, not eye-checked): STUCK / did not cross: 1.192 m of 11.988 m, no fall |
| t1s_final_5001_teacher_obstacles_05_first.gif | 3.865 / 3.384 | 5.64 | 0.576 | 0.335 | 0.77 / 0.63 | 0.049 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.335 m, diag 0.77 |
| t1s_final_5001_teacher_obstacles_05_minprog.gif | 3.865 / 3.384 | 5.64 | 0.576 | 0.335 | 0.77 / 0.63 | 0.049 | auto (metrics, not eye-checked): crossed at 5.64 s, 0.576 m/s, h 0.335 m, diag 0.77 |
| t1s_final_5001_teacher_obstacles_10_first.gif | 3.872 / 3.348 | 5.58 | 0.582 | 0.337 | 0.82 / 0.6 | 0.049 | auto (metrics, not eye-checked): crossed at 5.58 s, 0.582 m/s, h 0.337 m, diag 0.82 |
| t1s_final_5001_teacher_obstacles_10_minprog.gif | 3.879 / 6.276 | 10.46 | 0.311 | 0.333 | 0.79 / 0.59 | 0.046 | auto (metrics, not eye-checked): crossed at 10.46 s, 0.311 m/s, h 0.333 m, diag 0.79 |
| t1s_final_5001_teacher_obstacles_15_first.gif | 3.882 / 3.42 | 5.7 | 0.57 | 0.345 | 0.81 / 0.62 | 0.05 | auto (metrics, not eye-checked): crossed at 5.7 s, 0.57 m/s, h 0.345 m, diag 0.81 |
| t1s_final_5001_teacher_obstacles_15_minprog.gif | 3.867 / 3.66 | 6.1 | 0.533 | 0.337 | 0.74 / 0.57 | 0.05 | auto (metrics, not eye-checked): crossed at 6.1 s, 0.533 m/s, h 0.337 m, diag 0.74 |
