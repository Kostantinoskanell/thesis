# T1-S MuJoCo sim-to-sim (exploratory, H5)

Protocol: `scripts/t1_sim2sim.py`, MuJoCo 3.10 Menagerie Go2 on heightfield copies of the final-eval terrain tiles
(`tiles_5001.npz`), height scan by MuJoCo ray casts on the same 187-point grid, 10 episodes per cell, seed 7001, 1000 steps.
No retraining or tuning for MuJoCo. Isaac column = pre-registered final eval (3 terrain seeds x 32 episodes). 95 % Wilson CI for MuJoCo.

| cell | arm | MuJoCo success [95 % CI] | MuJoCo falls | Isaac success | Isaac falls |
|---|---|---|---|---|---|
| flat | teacher | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| flat | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| flat | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| rough_04 | teacher | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| rough_04 | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| rough_04 | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| rough_08 | teacher | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.99 | 0.00 |
| rough_08 | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.98 | 0.02 |
| rough_08 | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.98 | 0.01 |
| slope_up_20 | teacher | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| slope_up_20 | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| slope_up_20 | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| slope_down_20 | teacher | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| slope_down_20 | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| slope_down_20 | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| stairs_up_10 | teacher | 9/10 = 0.90 [0.60, 0.98] | 0/10 | 0.96 | 0.00 |
| stairs_up_10 | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| stairs_up_10 | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.94 | 0.01 |
| stairs_up_15 | teacher | 4/10 = 0.40 [0.17, 0.69] | 0/10 | 0.24 | 0.00 |
| stairs_up_15 | S_star | 0/10 = 0.00 [0.00, 0.28] | 0/10 | 0.39 | 0.00 |
| stairs_up_15 | blind_s1 | 1/10 = 0.10 [0.02, 0.40] | 2/10 | 0.00 | 0.14 |
| stairs_down_10 | teacher | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| stairs_down_10 | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.99 | 0.01 |
| stairs_down_10 | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 1.00 | 0.00 |
| stairs_down_20 | teacher | 9/10 = 0.90 [0.60, 0.98] | 1/10 | 0.98 | 0.02 |
| stairs_down_20 | S_star | 8/10 = 0.80 [0.49, 0.94] | 2/10 | 0.96 | 0.04 |
| stairs_down_20 | blind_s1 | 5/10 = 0.50 [0.24, 0.76] | 5/10 | 0.26 | 0.74 |
| boxes_10 | teacher | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.97 | 0.00 |
| boxes_10 | S_star | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.98 | 0.00 |
| boxes_10 | blind_s1 | 10/10 = 1.00 [0.72, 1.00] | 0/10 | 0.98 | 0.02 |
