# T1-S gate `s1` (S1 DAgger students, it 600, seed 0)

Isaac quick screen: 16 episodes per cell, terrain seed 1234, spawn seed 100, num-rows 1 (T1 gate protocol).
Clips: rule fixed in advance, i.e. the first recorded episode and the lowest-progress recorded episode per
cell. Rendered by MuJoCo kinematic replay.

| arm | flat success / falls | rough_04 success / falls | slope_up_20 success / falls | stairs_up_10 success / falls | stairs_up_15 success / falls |
|---|---|---|---|---|---|
| s1_b | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 0.06 |
| s1_p_deadenc | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.94 / 0.00 | 0.19 / 0.00 |

| clip | forward / commanded (m) | t_cross (s) | speed (m/s) | base h (m) | diag / lateral | slip (m/s) | verdict |
|---|---|---|---|---|---|---|---|
| s1_s1_b_flat_first.gif | 3.881 / 3.468 | 5.78 | 0.562 | 0.331 | 0.77 / 0.64 | 0.049 | trot (diag ≈ .78 > lateral ≈ .63), ≈ 93 % of commanded speed, normal height 0.33 m, no slip (numbers) |
| s1_s1_b_flat_minprog.gif | 3.863 / 3.492 | 5.82 | 0.558 | 0.331 | 0.78 / 0.63 | 0.049 | trot (diag ≈ .78 > lateral ≈ .63), ≈ 93 % of commanded speed, normal height 0.33 m, no slip (numbers) |
| s1_s1_b_rough_04_first.gif | 3.872 / 3.228 | 5.38 | 0.604 | 0.33 | 0.79 / 0.62 | 0.049 | trots across at commanded speed, steady height, crosses at 6–7 s (minprog strip viewed) |
| s1_s1_b_rough_04_minprog.gif | 3.891 / 3.588 | 5.98 | 0.543 | 0.339 | 0.82 / 0.57 | 0.047 | trots across at commanded speed, steady height, crosses at 6–7 s (minprog strip viewed) |
| s1_s1_b_slope_up_20_first.gif | 3.772 / 3.444 | 5.74 | 0.566 | 0.33 | 0.79 / 0.66 | 0.049 | trot up the slope at 0.51–0.57 m/s, height 0.33 m (numbers) |
| s1_s1_b_slope_up_20_minprog.gif | 3.812 / 3.792 | 6.32 | 0.514 | 0.33 | 0.8 / 0.64 | 0.048 | trot up the slope at 0.51–0.57 m/s, height 0.33 m (numbers) |
| s1_s1_b_stairs_up_10_first.gif | 3.585 / 5.976 | 9.96 | 0.326 | 0.292 | 0.76 / 0.46 | 0.044 | **CLIMBS**: high foot lifts (15–20 cm), diagonal trot (0.76 vs lateral 0.46); base dips at every step edge (sawtooth 0.23–0.33 m); slow, 0.23–0.33 m/s vs 0.6 commanded; crosses at 10–14 s (first strip + gait viewed) |
| s1_s1_b_stairs_up_10_minprog.gif | 3.776 / 8.352 | 13.92 | 0.233 | 0.31 | 0.74 / 0.55 | 0.044 | **CLIMBS**: high foot lifts (15–20 cm), diagonal trot (0.76 vs lateral 0.46); base dips at every step edge (sawtooth 0.23–0.33 m); slow, 0.23–0.33 m/s vs 0.6 commanded; crosses at 10–14 s (first strip + gait viewed) |
| s1_s1_b_stairs_up_15_first.gif | 1.469 / 7.68 | -1.0 | 0.115 | 0.286 | 0.7 / 0.5 | 0.032 | FAIL: climbs about one step, then stalls at a step face; in the first episode it tips over at 12.7 s (strip viewed) |
| s1_s1_b_stairs_up_15_minprog.gif | 1.458 / 11.988 | -1.0 | 0.073 | 0.291 | 0.8 / 0.66 | 0.017 | FAIL: climbs about one step, then stalls at a step face; in the first episode it tips over at 12.7 s (strip viewed) |
| s1_s1_p_deadenc_flat_first.gif | 3.886 / 3.456 | 5.76 | 0.564 | 0.344 | 0.85 / 0.59 | 0.048 | trot at commanded speed, 0.34 m (numbers) |
| s1_s1_p_deadenc_flat_minprog.gif | 3.867 / 3.396 | 5.66 | 0.574 | 0.344 | 0.86 / 0.58 | 0.049 | trot at commanded speed, 0.34 m (numbers) |
| s1_s1_p_deadenc_rough_04_first.gif | 3.891 / 3.3 | 5.5 | 0.591 | 0.346 | 0.83 / 0.56 | 0.048 | trot at commanded speed (numbers) |
| s1_s1_p_deadenc_rough_04_minprog.gif | 3.88 / 3.564 | 5.94 | 0.547 | 0.345 | 0.84 / 0.57 | 0.049 | trot at commanded speed (numbers) |
| s1_s1_p_deadenc_slope_up_20_first.gif | 3.745 / 3.648 | 6.08 | 0.535 | 0.339 | 0.83 / 0.6 | 0.045 | trot up at 0.51–0.54 m/s (numbers) |
| s1_s1_p_deadenc_slope_up_20_minprog.gif | 3.751 / 3.816 | 6.36 | 0.511 | 0.34 | 0.81 / 0.6 | 0.047 | trot up at 0.51–0.54 m/s (numbers) |
| s1_s1_p_deadenc_stairs_up_10_first.gif | 2.375 / 11.988 | -1.0 | 0.119 | 0.402 | 0.95 / 0.88 | 0.008 | the single failed episode (first = minprog): climbs the first steps, then stands still at a step edge from ≈ 8 s to the end. STUCK, not a fall (strip viewed) |
| s1_s1_p_deadenc_stairs_up_10_minprog.gif | 2.375 / 11.988 | -1.0 | 0.119 | 0.402 | 0.95 / 0.88 | 0.008 | the single failed episode (first = minprog): climbs the first steps, then stands still at a step edge from ≈ 8 s to the end. STUCK, not a fall (strip viewed) |
| s1_s1_p_deadenc_stairs_up_15_first.gif | 1.437 / 11.988 | -1.0 | 0.072 | 0.329 | 0.96 / 0.94 | 0.004 | FAIL: stands still at a step (all feet in stance, diag/lat 0.95/0.92) (numbers) |
| s1_s1_p_deadenc_stairs_up_15_minprog.gif | 1.432 / 11.988 | -1.0 | 0.072 | 0.33 | 0.94 / 0.91 | 0.005 | FAIL: stands still at a step (all feet in stance, diag/lat 0.95/0.92) (numbers) |

Reading:
* The **blind spiking DAgger student `b_dsnn+nc` passes the T1-S success bar on this quick screen**: stairs 10 cm
  16 / 16, rough and slope 16 / 16, 0 falls in all four cells. It is confirmed by video to be climbing, not sliding
  or stalling, though slowly.
* It fails 15 cm stairs by stalling.
* The perceptive actor's scan encoder is dead (S1 §8.3b), so it is effectively blind and memoryless. Its stair
  failures are stand-stills.
* Hidden firing at the screen: blind 0.11 / 0.09 / 0.10; dead-encoder arm 0.06 / 0.09 / 0.09.
* This is a quick screen (16 episodes per cell, one seed), not G2. The per-level sweep and the prereg come later.
