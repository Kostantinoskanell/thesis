# I9 Step 2: per-step diagnosis of S_star's yaw wobble

Data: `assets/t1_terrain/i9/s2/` (tag `i9s2_9101`; fresh terrain seed 9101, spawn seed 9201; flat + rough_04; 16 episodes per (terrain, command), 8 of them logged per step; same spawns for every driver; eval env as T1C C1, heading command off). Script `scripts/i9_step2.py`.

## 1. Closed loop, per driver (flat + rough_04 pooled; 16 episodes per cell)

no-turn = fwd03, fwd06, bwd06, latp03 (128 episodes); turn gain = mean achieved / commanded yaw rate for yawp05 and yawp10. err = mean |wz - c| (rad/s) with a 95 % episode-bootstrap CI.

| driver | what it tests | no-turn err [95 % CI] | bias | fluct | turn gain +0.5 | turn gain +1.0 | planar err (all) | falls |
|---|---|---|---|---|---|---|---|---|
| S_star | baseline (float) | 0.063 [0.062, 0.064] | 0.018 | 0.045 | 0.77 | 0.88 | 0.060 | 0/192 |
| teacher | MLP teacher | 0.040 [0.036, 0.043] | 0.024 | 0.016 | 1.09 | 1.03 | 0.062 | 2/192 |
| p_mlp_ref | MLP student, same data | 0.031 [0.029, 0.033] | 0.012 | 0.019 | 1.03 | 0.99 | 0.062 | 0/192 |
| S_int8 | S_star in true int8 (dsnn_int) | 0.061 [0.060, 0.063] | 0.012 | 0.050 | 0.74 | 0.88 | 0.058 | 0/192 |
| S_hyb_hipab | hip-abduction outputs from the teacher | 0.042 [0.040, 0.044] | 0.020 | 0.022 | 1.01 | 0.99 | 0.057 | 0/192 |
| S_hyb_legs | thigh + calf outputs from the teacher | 0.056 [0.055, 0.057] | 0.018 | 0.039 | 0.99 | 0.98 | 0.060 | 0/192 |
| S_dither | mean of 16 input-dithered copies (sigma 0.1) | 0.047 [0.046, 0.048] | 0.016 | 0.031 | 0.17 | 0.77 | 0.053 | 0/192 |
| mlp_dither | control: same dither on p_mlp_ref | 0.035 [0.032, 0.037] | 0.013 | 0.022 | 1.05 | 1.02 | 0.061 | 0/192 |
| S_scanfreeze | scan input frozen after 2 s | 0.064 [0.062, 0.065] | 0.020 | 0.043 | 0.74 | 0.89 | 0.060 | 0/192 |
| S_cmdgain13 | yaw command input x 1.3 | 0.063 [0.062, 0.064] | 0.018 | 0.045 | 1.06 | 1.18 | 0.064 | 0/192 |

## 2. Yaw-rate spectrum and gait frequency (no-turn cells, logged episodes)

Band power of (wz - command) from Welch spectra (rad^2/s^2); gait = mean touch-down rate per foot (Hz). RMS = sqrt(total power).

| driver | gait Hz | RMS wz err | < 0.5 Hz | 0.5-1.5 Hz | 1.5-2.5 Hz | 2.5-4 Hz | > 4 Hz | peak Hz |
|---|---|---|---|---|---|---|---|---|
| S_star | 2.13 | 0.076 | 0.00051 | 0.00086 | 0.00103 | 0.00088 | 0.00250 | 0.78 |
| teacher | 1.53 | 0.042 | 0.00011 | 0.00026 | 0.00057 | 0.00041 | 0.00042 | 1.95 |
| p_mlp_ref | 1.64 | 0.040 | 0.00017 | 0.00029 | 0.00038 | 0.00037 | 0.00035 | 0.78 |
| S_int8 | 2.14 | 0.073 | 0.00045 | 0.00082 | 0.00090 | 0.00084 | 0.00235 | 0.78 |
| S_hyb_hipab | 2.06 | 0.051 | 0.00024 | 0.00045 | 0.00053 | 0.00046 | 0.00089 | 0.78 |
| S_hyb_legs | 1.61 | 0.067 | 0.00033 | 0.00050 | 0.00100 | 0.00084 | 0.00184 | 1.95 |
| S_dither | 1.66 | 0.056 | 0.00026 | 0.00054 | 0.00065 | 0.00074 | 0.00095 | 0.78 |
| mlp_dither | 1.65 | 0.045 | 0.00021 | 0.00036 | 0.00043 | 0.00045 | 0.00053 | 0.78 |
| S_scanfreeze | 2.15 | 0.074 | 0.00040 | 0.00080 | 0.00102 | 0.00091 | 0.00241 | 0.78 |
| S_cmdgain13 | 2.13 | 0.076 | 0.00051 | 0.00086 | 0.00103 | 0.00088 | 0.00250 | 0.78 |

## 3. Action error on the same states (offline shadows from the logged observations)

e_S = a(S_star) - a(teacher), e_P = a(p_mlp_ref) - a(teacher), e_I = a(S_int8) - a(S_star), on the states visited by the driver named in the first column; no-turn cells; measured steps only. rms / mean in action units (x 0.25 rad joint-target offset); acf1 / acf10 = mean autocorrelation of the error at lag 1 / 10 steps (20 / 200 ms); tau = first lag where acf < 1/e.

**States of S_star** (check: offline CPU S_star vs the logged GPU action: mean |diff| 6.9e-07, max 9.74e-02; the max is single spike flips from float rounding)

| error | joint group | rms | rms / teacher action SD | mean | acf1 | acf10 | tau (steps) |
|---|---|---|---|---|---|---|---|
| S_star - teacher | hip abduction (0-3) | 0.162 | 0.48 | +0.005 | 0.24 | -0.02 | 1.0 |
| S_star - teacher | thigh (4-7) | 0.190 | 0.32 | -0.013 | 0.29 | -0.01 | 1.0 |
| S_star - teacher | calf (8-11) | 0.244 | 0.26 | -0.026 | 0.28 | -0.02 | 1.0 |
| p_mlp_ref - teacher | hip abduction (0-3) | 0.050 | 0.15 | +0.003 | 0.60 | -0.04 | 2.0 |
| p_mlp_ref - teacher | thigh (4-7) | 0.062 | 0.11 | +0.004 | 0.62 | -0.07 | 2.2 |
| p_mlp_ref - teacher | calf (8-11) | 0.076 | 0.08 | -0.004 | 0.58 | -0.02 | 2.0 |
| S_int8 - S_star | hip abduction (0-3) | 0.103 | 0.30 | +0.011 | 0.02 | -0.01 | 1.0 |
| S_int8 - S_star | thigh (4-7) | 0.116 | 0.20 | -0.003 | 0.02 | -0.00 | 1.0 |
| S_int8 - S_star | calf (8-11) | 0.144 | 0.15 | +0.001 | 0.02 | -0.01 | 1.0 |

**States of teacher** (teacher-driven)

| error | joint group | rms | rms / teacher action SD | mean | acf1 | acf10 | tau (steps) |
|---|---|---|---|---|---|---|---|
| S_star - teacher | hip abduction (0-3) | 0.157 | 0.48 | +0.009 | 0.30 | -0.07 | 1.0 |
| S_star - teacher | thigh (4-7) | 0.195 | 0.33 | -0.025 | 0.29 | -0.04 | 1.0 |
| S_star - teacher | calf (8-11) | 0.226 | 0.26 | -0.003 | 0.21 | -0.03 | 1.0 |
| p_mlp_ref - teacher | hip abduction (0-3) | 0.044 | 0.14 | +0.001 | 0.72 | -0.16 | 2.5 |
| p_mlp_ref - teacher | thigh (4-7) | 0.053 | 0.09 | +0.006 | 0.70 | -0.17 | 2.5 |
| p_mlp_ref - teacher | calf (8-11) | 0.062 | 0.07 | +0.001 | 0.64 | -0.11 | 2.0 |
| S_int8 - S_star | hip abduction (0-3) | 0.100 | 0.31 | +0.015 | 0.04 | -0.00 | 1.0 |
| S_int8 - S_star | thigh (4-7) | 0.116 | 0.20 | +0.001 | 0.03 | -0.03 | 1.0 |
| S_int8 - S_star | calf (8-11) | 0.144 | 0.16 | +0.002 | 0.03 | -0.01 | 1.0 |

## 4. Mechanism probes (S_star's own states, no-turn cells)

**Discontinuity**: mean |a(x + delta) - a(x)| per joint group for Gaussian perturbations of the normalised input (an MLP is Lipschitz, so its change scales with delta; a T = 2 threshold network jumps).

| delta | net | hip abduction | thigh | calf |
|---|---|---|---|---|
| 0.003 | S_star | 0.0190 | 0.0215 | 0.0279 |
| 0.003 | p_mlp_ref | 0.0029 | 0.0045 | 0.0055 |
| 0.01 | S_star | 0.0498 | 0.0579 | 0.0736 |
| 0.01 | p_mlp_ref | 0.0097 | 0.0153 | 0.0185 |
| 0.03 | S_star | 0.0996 | 0.1160 | 0.1485 |
| 0.03 | p_mlp_ref | 0.0294 | 0.0454 | 0.0558 |

**Per-step action change** mean |a_t - a_{t-1}| along the trajectory (same states):

| net | hip abduction | thigh | calf |
|---|---|---|---|
| S_star | 0.1518 | 0.2334 | 0.2767 |
| teacher | 0.0809 | 0.1826 | 0.2215 |
| p_mlp_ref | 0.0806 | 0.1755 | 0.2207 |

**Sensitivity to the yaw-rate command (obs 11) and to the gyro z (obs 5)** on the same states: norm of the mean Jacobian column relative to the teacher's, and its cosine with the teacher's.

| input | net | norm / teacher | cosine with teacher | hip-abduction mean d a / d input (FL, FR, RL, RR) |
|---|---|---|---|---|
| cmd_wz | teacher | 1.00 | 1.00 | -0.710, -0.902, +0.884, +0.916 |
| cmd_wz | p_mlp_ref | 1.02 | 1.00 | -0.707, -0.906, +0.896, +0.985 |
| cmd_wz | S_star | 0.94 | 0.99 | -0.652, -0.775, +0.810, +0.940 |
| cmd_wz | S_int8 | 0.93 | 0.99 | -0.650, -0.749, +0.813, +0.922 |
| gyro_z | teacher | 1.00 | 1.00 | +0.778, +0.798, -0.844, -0.957 |
| gyro_z | p_mlp_ref | 1.02 | 1.00 | +0.774, +0.814, -0.873, -1.012 |
| gyro_z | S_star | 0.93 | 1.00 | +0.691, +0.723, -0.817, -0.887 |
| gyro_z | S_int8 | 0.93 | 1.00 | +0.680, +0.719, -0.820, -0.893 |

**Spike flips**: fraction of (neuron, tick) spike states that change between consecutive control steps: enc 0.003, h1 0.021, h2 0.047, h3 0.045

