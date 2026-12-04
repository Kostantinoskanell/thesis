# L-C2 walking non-inferiority (pre-registered W1–W3; L9 held-out = verdict set, heldout_b = replication)

## heldout

| criterion | t2c_sp | LC2 | Δ LC2 − t2c_sp [95 % CI] | margin | holds |
|---|---|---|---|---|---|
| W1_falls | 0/420 | 2/420 | +0.5 [+0.0, +1.7] | +2 pts | yes |
| W2_xy_err | 0.1287 | 0.1306 | +0.0019 [-0.0034, +0.0070] | +0.010 m/s | yes |
| W3_wz_err | 0.1318 | 0.1349 | +0.0032 [-0.0005, +0.0069] | +0.010 rad/s | yes |

int8 nJ/step (regs): t2c_sp [25.8, 27.0, 26.0], LC2 [27.5, 26.4, 26.4]

vs teacher: planar err t2c_sp +0.0458, LC2 +0.0476; yaw err t2c_sp +0.0728, LC2 +0.0760

## heldout_b

| criterion | t2c_sp | LC2 | Δ LC2 − t2c_sp [95 % CI] | margin | holds |
|---|---|---|---|---|---|
| W1_falls | 1/420 | 5/420 | +1.0 [-1.0, +3.6] | +2 pts | **no** |
| W2_xy_err | 0.1289 | 0.1300 | +0.0011 [-0.0034, +0.0050] | +0.010 m/s | yes |
| W3_wz_err | 0.1309 | 0.1347 | +0.0038 [+0.0004, +0.0071] | +0.010 rad/s | yes |

int8 nJ/step (regs): t2c_sp [25.7, 27.0, 26.1], LC2 [27.5, 26.2, 26.4]

vs teacher: planar err t2c_sp +0.0470, LC2 +0.0477; yaw err t2c_sp +0.0721, LC2 +0.0759

