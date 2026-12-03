# S5 results (pre-registered; `preregistration.json` sha256 `d1ca8d9a1d9c88e0466f00ea18e29b4772fab7390b2154d3a3a1657a7fad9a9c`)

**Verdict: PROTECTIVE AND ADAPTIVE**; sign matters (C6): True

| criterion | pass |
|---|---|
| C1_steer_gain | True |
| C2_noshift_equiv | True |
| C3_e1_noninf | True |
| C4_latency_noninf | True |
| C5_yaw_noninf | True |
| C6_sign_matters | True |

## ev_steer_bias (120 units, MDE 2.8 pts; Frozen 48.1% [46.3, 49.9])

| arm | success % [CI] | Δ vs Frozen [CI] | Holm p | TOST p | non-inf p | % P4 gap [CI] | DiD | GEE p |
|---|---|---|---|---|---|---|---|---|
| ThreshAdapt | 21.7 [19.7, 23.7] | -26.4 [-28.3, -24.5] | 1.1e-51 | 1 | 1 | -112% [-120, -104] | -0.8 | 0.74 |
| D30-gated | 48.1 [46.3, 49.8] | -0.0 [-1.2, +1.1] | 0.96 | 1.4e-13 | 1.4e-13 | -0% [-5, +5] | -1.3 | 0.44 |
| Integral (D34e) | 61.0 [58.9, 62.9] | +12.9 [+10.9, +14.9] | 1.9e-22 | 1 | 0 | +55% [+46, +63] | -1.7 | 0.67 |
| Integral sign-shuffled | 46.7 [44.8, 48.6] | -1.4 [-2.7, -0.1] | 0.073 | 1.1e-07 | 1.1e-07 | -6% [-11, -0] | -0.3 | 0.89 |

* Integral − D30-gated: +12.9 [+11.1, +14.7] (p 5e-27, non-inf −5 p 0)
* Integral − ThreshAdapt: +39.2 [+36.8, +41.8] (p 2.5e-59, non-inf −5 p 0)
* Integral − Integral sign-shuffled: +14.2 [+12.2, +16.3] (p 5e-26, non-inf −5 p 0)
* gated − ThreshAdapt: +26.4 [+24.5, +28.2]
* failure mix (episodes %, reached/static/dynamic/timeout/fell): Frozen 48/26/25/0/1; ThreshAdapt 22/50/25/2/2; D30-gated 48/26/25/0/1; Integral (D34e) 61/14/24/0/1; Integral sign-shuffled 47/27/25/0/1
* outcome split, Δ unit-mean % [95% CI] (secondary): reached: ThreshAdapt - Frozen -26.4 [-28.3, -24.5]; D30-gated - Frozen -0.0 [-1.2, +1.1]; Integral (D34e) - Frozen +12.9 [+10.8, +14.9]; Integral sign-shuffled - Frozen -1.4 [-2.7, -0.1]; Integral (D34e) - D30-gated +12.9 [+11.1, +14.6] | timeout: ThreshAdapt - Frozen +2.2 [+1.8, +2.8]; D30-gated - Frozen -0.0 [-0.2, +0.1]; Integral (D34e) - Frozen +0.2 [+0.0, +0.4]; Integral sign-shuffled - Frozen +0.0 [-0.2, +0.2]; Integral (D34e) - D30-gated +0.2 [+0.0, +0.5] | static: ThreshAdapt - Frozen +23.6 [+21.8, +25.4]; D30-gated - Frozen -0.2 [-1.3, +0.9]; Integral (D34e) - Frozen -11.9 [-13.5, -10.4]; Integral sign-shuffled - Frozen +1.3 [+0.1, +2.6]; Integral (D34e) - D30-gated -11.7 [-13.3, -10.1] | moving: ThreshAdapt - Frozen -0.1 [-1.6, +1.4]; D30-gated - Frozen -0.0 [-1.1, +1.0]; Integral (D34e) - Frozen -0.9 [-2.5, +0.7]; Integral sign-shuffled - Frozen +0.1 [-1.0, +1.3]; Integral (D34e) - D30-gated -0.8 [-2.6, +0.9] | fall: ThreshAdapt - Frozen +0.7 [+0.2, +1.2]; D30-gated - Frozen +0.4 [-0.1, +0.8]; Integral (D34e) - Frozen -0.3 [-0.7, +0.1]; Integral sign-shuffled - Frozen -0.0 [-0.4, +0.4]; Integral (D34e) - D30-gated -0.7 [-1.1, -0.3]
* per net Δ vs Frozen: net 0: ThreshAdapt -21.1, D30-gated -0.1, Integral (D34e) +11.2, Integral sign-shuffled +0.7; net 1: ThreshAdapt -32.4, D30-gated -0.5, Integral (D34e) +14.7, Integral sign-shuffled -3.4; net 2: ThreshAdapt -25.7, D30-gated +0.5, Integral (D34e) +12.6, Integral sign-shuffled -1.4
* weight logs: D30-gated: gate_closed_frac 0.705, gate_m_mean 0.294, dth_absmean_L0 0.00099, dth_absmean_L1 0.000418; Integral (D34e): gate_closed_frac 0.731, gate_m_mean 0.27, dth_absmean_L0 0.000671, dth_absmean_L1 0.000271, I_absmean_L0 0.0304, I_absmean_L1 0.0203, I_kproj_L0 -0.0495, I_kproj_L1 -0.0504, I_frac_sat_L0 0.203, I_frac_sat_L1 0.145, i_drive_mean -0.656; Integral sign-shuffled: gate_closed_frac 0.701, gate_m_mean 0.298, dth_absmean_L0 0.00102, dth_absmean_L1 0.000434, I_absmean_L0 0.0288, I_absmean_L1 0.0192, I_kproj_L0 -0.0471, I_kproj_L1 -0.048, I_frac_sat_L0 0.183, I_frac_sat_L1 0.132, i_drive_mean -0.586

## ev_cmd_latency (120 units, MDE 2.4 pts; Frozen 51.7% [50.1, 53.4])

| arm | success % [CI] | Δ vs Frozen [CI] | Holm p | TOST p | non-inf p | % P4 gap [CI] | DiD | GEE p |
|---|---|---|---|---|---|---|---|---|
| ThreshAdapt | 54.9 [53.1, 56.6] | +3.1 [+1.8, +4.5] | 3.9e-05 | 0.0035 | 0 | +44% [+26, +62] | -2.2 | 0.29 |
| D30-gated | 52.5 [50.7, 54.3] | +0.8 [-0.6, +2.2] | 0.26 | 1.8e-08 | 2.1e-13 | +11% [-8, +31] | -0.7 | 0.38 |
| Integral (D34e) | 48.6 [46.9, 50.3] | -3.1 [-4.7, -1.6] | 0.00035 | 0.0099 | 0.0099 | -44% [-64, -22] | -2.7 | 0.2 |
| Integral sign-shuffled | 53.1 [51.4, 54.9] | +1.4 [+0.1, +2.8] | 0.097 | 4.6e-07 | 8.9e-16 | +19% [+0, +38] | -0.9 | 0.99 |

* Integral − D30-gated: -3.9 [-5.6, -2.3] (p 9e-06, non-inf −5 p 0.11)
* Integral − ThreshAdapt: -6.3 [-7.9, -4.7] (p 7.7e-12, non-inf −5 p 0.94)
* Integral − Integral sign-shuffled: -4.5 [-6.0, -3.1] (p 2.8e-08, non-inf −5 p 0.27)
* gated − ThreshAdapt: -2.3 [-3.7, -1.0]
* failure mix (episodes %, reached/static/dynamic/timeout/fell): Frozen 52/22/25/0/2; ThreshAdapt 55/20/24/0/1; D30-gated 53/21/25/0/1; Integral (D34e) 49/21/28/2/1; Integral sign-shuffled 53/21/25/0/1
* outcome split, Δ unit-mean % [95% CI] (secondary): reached: ThreshAdapt - Frozen +3.1 [+1.8, +4.5]; D30-gated - Frozen +0.8 [-0.6, +2.2]; Integral (D34e) - Frozen -3.1 [-4.6, -1.6]; Integral sign-shuffled - Frozen +1.4 [+0.0, +2.7]; Integral (D34e) - D30-gated -3.9 [-5.6, -2.3] | timeout: ThreshAdapt - Frozen -0.2 [-0.4, -0.1]; D30-gated - Frozen -0.1 [-0.2, +0.1]; Integral (D34e) - Frozen +1.5 [+1.1, +2.0]; Integral sign-shuffled - Frozen +0.0 [-0.2, +0.2]; Integral (D34e) - D30-gated +1.6 [+1.1, +2.1] | static: ThreshAdapt - Frozen -1.6 [-2.9, -0.3]; D30-gated - Frozen -1.1 [-2.3, +0.2]; Integral (D34e) - Frozen -1.0 [-2.4, +0.3]; Integral sign-shuffled - Frozen -0.9 [-2.1, +0.4]; Integral (D34e) - D30-gated +0.0 [-1.3, +1.3] | moving: ThreshAdapt - Frozen -0.8 [-2.2, +0.7]; D30-gated - Frozen +0.5 [-0.9, +1.9]; Integral (D34e) - Frozen +2.8 [+1.4, +4.1]; Integral sign-shuffled - Frozen -0.3 [-1.7, +1.1]; Integral (D34e) - D30-gated +2.2 [+0.7, +3.7] | fall: ThreshAdapt - Frozen -0.4 [-1.0, +0.1]; D30-gated - Frozen -0.2 [-0.7, +0.3]; Integral (D34e) - Frozen -0.1 [-0.6, +0.4]; Integral sign-shuffled - Frozen -0.2 [-0.7, +0.3]; Integral (D34e) - D30-gated +0.1 [-0.4, +0.6]
* per net Δ vs Frozen: net 0: ThreshAdapt +2.5, D30-gated +0.8, Integral (D34e) -4.0, Integral sign-shuffled +1.9; net 1: ThreshAdapt +4.0, D30-gated +1.2, Integral (D34e) -3.1, Integral sign-shuffled +1.3; net 2: ThreshAdapt +2.9, D30-gated +0.4, Integral (D34e) -2.3, Integral sign-shuffled +1.0
* weight logs: D30-gated: gate_closed_frac 0.276, gate_m_mean 0.719, dth_absmean_L0 0.00763, dth_absmean_L1 0.00325; Integral (D34e): gate_closed_frac 0.314, gate_m_mean 0.681, dth_absmean_L0 0.00719, dth_absmean_L1 0.0031, I_absmean_L0 0.00668, I_absmean_L1 0.00478, I_kproj_L0 0.00313, I_kproj_L1 0.00315, I_frac_sat_L0 0.0121, I_frac_sat_L1 0.00935, i_drive_mean 0.0437; Integral sign-shuffled: gate_closed_frac 0.277, gate_m_mean 0.718, dth_absmean_L0 0.00751, dth_absmean_L1 0.00322, I_absmean_L0 0.00494, I_absmean_L1 0.00367, I_kproj_L0 0.00102, I_kproj_L1 0.00114, I_frac_sat_L0 0.00118, I_frac_sat_L1 0.00161, i_drive_mean 0.019

## ev_e1 (60 units, MDE 13.7 pts; Frozen 27.8% [22.6, 33.1])

| arm | success % [CI] | Δ vs Frozen [CI] | Holm p | TOST p | non-inf p | % P4 gap [CI] | DiD | GEE p |
|---|---|---|---|---|---|---|---|---|
| ThreshAdapt | 49.3 [40.6, 58.1] | +21.6 [+13.7, +29.8] | 7.1e-06 | 1 | 1.2e-08 | +43% [+27, +59] | +7.2 | 0.028 |
| D30-gated | 46.4 [38.5, 54.9] | +18.6 [+11.2, +26.1] | 1.9e-05 | 1 | 3.7e-08 | +37% [+22, +52] | +1.7 | 0.32 |
| Integral (D34e) | 43.2 [34.9, 51.4] | +15.4 [+6.7, +23.9] | 0.00079 | 0.99 | 8.3e-06 | +31% [+14, +47] | +3.0 | 0.26 |
| Integral sign-shuffled | 48.6 [40.7, 56.4] | +20.8 [+13.7, +28.1] | 1.8e-06 | 1 | 1.2e-09 | +41% [+27, +56] | +6.7 | 0.052 |

* Integral − D30-gated: -3.2 [-8.6, +1.8] (p 0.23, non-inf −5 p 0.25)
* Integral − ThreshAdapt: -6.2 [-12.2, -0.5] (p 0.041, non-inf −5 p 0.65)
* Integral − Integral sign-shuffled: -5.4 [-10.9, -0.1] (p 0.057, non-inf −5 p 0.56)
* gated − ThreshAdapt: -2.9 [-8.4, +2.1]
* failure mix (episodes %, reached/static/dynamic/timeout/fell): Frozen 28/32/13/25/2; ThreshAdapt 49/32/14/4/1; D30-gated 46/30/13/8/2; Integral (D34e) 43/26/12/18/1; Integral sign-shuffled 49/28/14/8/2
* outcome split, Δ unit-mean % [95% CI] (secondary): reached: ThreshAdapt - Frozen +21.6 [+13.7, +29.8]; D30-gated - Frozen +18.6 [+11.1, +26.1]; Integral (D34e) - Frozen +15.4 [+6.9, +24.1]; Integral sign-shuffled - Frozen +20.8 [+13.6, +27.9]; Integral (D34e) - D30-gated -3.2 [-8.8, +1.7] | timeout: ThreshAdapt - Frozen -21.3 [-28.4, -14.6]; D30-gated - Frozen -16.9 [-23.6, -10.8]; Integral (D34e) - Frozen -7.6 [-16.6, +1.4]; Integral sign-shuffled - Frozen -17.2 [-23.7, -10.9]; Integral (D34e) - D30-gated +9.4 [+4.5, +15.1] | static: ThreshAdapt - Frozen +0.3 [-8.4, +9.1]; D30-gated - Frozen -1.1 [-9.2, +6.8]; Integral (D34e) - Frozen -5.9 [-13.6, +1.8]; Integral sign-shuffled - Frozen -3.8 [-11.1, +3.4]; Integral (D34e) - D30-gated -4.8 [-9.6, -0.3] | moving: ThreshAdapt - Frozen +0.7 [-0.4, +2.2]; D30-gated - Frozen -0.3 [-1.7, +1.2]; Integral (D34e) - Frozen -0.7 [-3.6, +1.8]; Integral sign-shuffled - Frozen +0.5 [-1.3, +2.2]; Integral (D34e) - D30-gated -0.4 [-2.8, +1.9] | fall: ThreshAdapt - Frozen -1.3 [-2.3, -0.4]; D30-gated - Frozen -0.3 [-1.3, +0.7]; Integral (D34e) - Frozen -1.2 [-2.1, -0.4]; Integral sign-shuffled - Frozen -0.3 [-1.4, +0.8]; Integral (D34e) - D30-gated -0.9 [-1.7, -0.2]
* E1 sensitivity without sliding-door layouts [86, 93, 90, 37, 88] (45 units, Frozen 23.5%): ThreshAdapt - Frozen +29.0 [+19.4, +38.6] (non-inf p 9.2e-09); D30-gated - Frozen +24.5 [+15.6, +33.4] (non-inf p 6.6e-08); Integral (D34e) - Frozen +23.9 [+14.0, +33.5] (non-inf p 3.7e-07); Integral sign-shuffled - Frozen +28.2 [+19.8, +36.4] (non-inf p 3.4e-10); Integral (D34e) - D30-gated -0.6 [-6.9, +5.3] (non-inf p 0.084)
* per net Δ vs Frozen: net 0: ThreshAdapt +25.5, D30-gated +21.8, Integral (D34e) +23.2, Integral sign-shuffled +24.2; net 1: ThreshAdapt +26.3, D30-gated +23.8, Integral (D34e) +13.8, Integral sign-shuffled +23.5; net 2: ThreshAdapt +12.8, D30-gated +10.2, Integral (D34e) +9.2, Integral sign-shuffled +14.7
* weight logs: D30-gated: gate_closed_frac 0.0659, gate_m_mean 0.923, dth_absmean_L0 0.0245, dth_absmean_L1 0.0101; Integral (D34e): gate_closed_frac 0.196, gate_m_mean 0.794, dth_absmean_L0 0.0205, dth_absmean_L1 0.00842, I_absmean_L0 0.00784, I_absmean_L1 0.00529, I_kproj_L0 0.011, I_kproj_L1 0.011, I_frac_sat_L0 0.048, I_frac_sat_L1 0.0312, i_drive_mean 0.172; Integral sign-shuffled: gate_closed_frac 0.0658, gate_m_mean 0.922, dth_absmean_L0 0.024, dth_absmean_L1 0.00985, I_absmean_L0 0.00245, I_absmean_L1 0.00178, I_kproj_L0 0.00174, I_kproj_L1 0.00171, I_frac_sat_L0 0.000748, I_frac_sat_L1 0.00085, i_drive_mean 0.0274

## ev_lidar_yaw (60 units, MDE 3.3 pts; Frozen 53.6% [51.1, 55.9])

| arm | success % [CI] | Δ vs Frozen [CI] | Holm p | TOST p | non-inf p | % P4 gap [CI] | DiD | GEE p |
|---|---|---|---|---|---|---|---|---|
| ThreshAdapt | 57.1 [54.7, 59.6] | +3.6 [+1.6, +5.6] | 0.0034 | 0.079 | 4.6e-12 | +26% [+12, +41] | +0.5 | 0.99 |
| D30-gated | 54.8 [52.6, 57.1] | +1.3 [-0.5, +3.1] | 0.29 | 7e-05 | 2.3e-09 | +9% [-4, +22] | +1.8 | 0.66 |
| Integral (D34e) | 55.7 [53.4, 57.9] | +2.1 [+0.2, +4.1] | 0.13 | 0.0034 | 2e-09 | +16% [+1, +31] | -1.0 | 0.73 |
| Integral sign-shuffled | 54.9 [52.6, 57.1] | +1.3 [-0.4, +3.1] | 0.29 | 7.8e-05 | 1.5e-09 | +10% [-3, +22] | -2.0 | 0.28 |

* Integral − D30-gated: +0.8 [-1.2, +2.8] (p 0.42, non-inf −5 p 2.1e-07)
* Integral − ThreshAdapt: -1.4 [-3.9, +1.1] (p 0.26, non-inf −5 p 0.0037)
* Integral − Integral sign-shuffled: +0.8 [-1.2, +2.8] (p 0.45, non-inf −5 p 3.1e-07)
* gated − ThreshAdapt: -2.3 [-4.7, +0.1]
* failure mix (episodes %, reached/static/dynamic/timeout/fell): Frozen 54/27/19/0/1; ThreshAdapt 57/25/17/0/1; D30-gated 55/27/17/0/1; Integral (D34e) 56/23/20/1/1; Integral sign-shuffled 55/26/18/0/1
* outcome split, Δ unit-mean % [95% CI] (secondary): reached: ThreshAdapt - Frozen +3.6 [+1.6, +5.6]; D30-gated - Frozen +1.3 [-0.5, +3.0]; Integral (D34e) - Frozen +2.1 [+0.2, +4.1]; Integral sign-shuffled - Frozen +1.3 [-0.4, +3.1]; Integral (D34e) - D30-gated +0.8 [-1.2, +2.8] | timeout: ThreshAdapt - Frozen +0.0 [+0.0, +0.0]; D30-gated - Frozen +0.0 [+0.0, +0.0]; Integral (D34e) - Frozen +1.0 [+0.6, +1.5]; Integral sign-shuffled - Frozen +0.0 [+0.0, +0.0]; Integral (D34e) - D30-gated +1.0 [+0.6, +1.5] | static: ThreshAdapt - Frozen -2.1 [-3.8, -0.4]; D30-gated - Frozen -0.3 [-2.2, +1.6]; Integral (D34e) - Frozen -4.2 [-6.2, -2.2]; Integral sign-shuffled - Frozen -0.7 [-2.3, +0.9]; Integral (D34e) - D30-gated -3.9 [-5.9, -1.9] | moving: ThreshAdapt - Frozen -1.7 [-3.2, -0.2]; D30-gated - Frozen -1.2 [-2.6, +0.1]; Integral (D34e) - Frozen +0.9 [-0.8, +2.7]; Integral sign-shuffled - Frozen -0.7 [-2.4, +0.9]; Integral (D34e) - D30-gated +2.2 [+0.7, +3.7] | fall: ThreshAdapt - Frozen +0.3 [-0.3, +0.9]; D30-gated - Frozen +0.2 [-0.3, +0.7]; Integral (D34e) - Frozen +0.1 [-0.5, +0.8]; Integral sign-shuffled - Frozen +0.2 [-0.4, +0.8]; Integral (D34e) - D30-gated -0.1 [-0.7, +0.4]
* per net Δ vs Frozen: net 0: ThreshAdapt +2.8, D30-gated +2.3, Integral (D34e) +1.2, Integral sign-shuffled +2.0; net 1: ThreshAdapt +6.8, D30-gated +0.7, Integral (D34e) +3.0, Integral sign-shuffled +1.3; net 2: ThreshAdapt +1.0, D30-gated +0.8, Integral (D34e) +2.2, Integral sign-shuffled +0.7
* weight logs: D30-gated: gate_closed_frac 0.168, gate_m_mean 0.822, dth_absmean_L0 0.0139, dth_absmean_L1 0.00561; Integral (D34e): gate_closed_frac 0.207, gate_m_mean 0.785, dth_absmean_L0 0.0135, dth_absmean_L1 0.00544, I_absmean_L0 0.00639, I_absmean_L1 0.00454, I_kproj_L0 0.00385, I_kproj_L1 0.00383, I_frac_sat_L0 0.00945, I_frac_sat_L1 0.00712, i_drive_mean 0.048; Integral sign-shuffled: gate_closed_frac 0.168, gate_m_mean 0.822, dth_absmean_L0 0.014, dth_absmean_L1 0.00564, I_absmean_L0 0.00479, I_absmean_L1 0.00351, I_kproj_L0 0.00217, I_kproj_L1 0.00243, I_frac_sat_L0 0.00119, I_frac_sat_L1 0.00144, i_drive_mean 0.0267

## ev_none (60 units, MDE 2.8 pts; Frozen 80.5% [78.7, 82.2])

| arm | success % [CI] | Δ vs Frozen [CI] | Holm p | TOST p | non-inf p | % P4 gap [CI] | DiD | GEE p |
|---|---|---|---|---|---|---|---|---|
| ThreshAdapt | 81.4 [79.3, 83.4] | +0.9 [-0.8, +2.6] | 0.94 | 8e-06 | 3.8e-09 | — | -2.3 | 0.11 |
| D30-gated | 81.1 [79.6, 82.6] | +0.6 [-0.8, +2.0] | 0.94 | 4.4e-08 | 6e-11 | — | -0.5 | 0.41 |
| Integral (D34e) | 81.1 [79.4, 82.7] | +0.6 [-1.2, +2.3] | 0.94 | 1.9e-06 | 1.6e-08 | — | -0.8 | 0.33 |
| Integral sign-shuffled | 81.7 [80.2, 83.2] | +1.2 [-0.4, +2.8] | 0.59 | 1.5e-05 | 2.3e-10 | — | -1.2 | 0.29 |

* Integral − D30-gated: -0.1 [-1.4, +1.3] (p 0.94, non-inf −5 p 1.6e-09)
* Integral − ThreshAdapt: -0.3 [-2.2, +1.6] (p 0.73, non-inf −5 p 3.7e-06)
* Integral − Integral sign-shuffled: -0.7 [-2.1, +0.7] (p 0.34, non-inf −5 p 2.2e-08)
* gated − ThreshAdapt: -0.3 [-1.8, +1.2]
* failure mix (episodes %, reached/static/dynamic/timeout/fell): Frozen 80/1/17/0/1; ThreshAdapt 81/1/17/0/1; D30-gated 81/1/17/0/1; Integral (D34e) 81/2/16/0/1; Integral sign-shuffled 82/2/16/0/1
* outcome split, Δ unit-mean % [95% CI] (secondary): reached: ThreshAdapt - Frozen +0.9 [-0.8, +2.6]; D30-gated - Frozen +0.6 [-0.8, +2.0]; Integral (D34e) - Frozen +0.6 [-1.1, +2.2]; Integral sign-shuffled - Frozen +1.2 [-0.4, +2.9]; Integral (D34e) - D30-gated -0.1 [-1.4, +1.3] | timeout: ThreshAdapt - Frozen +0.0 [+0.0, +0.0]; D30-gated - Frozen +0.0 [+0.0, +0.0]; Integral (D34e) - Frozen +0.0 [+0.0, +0.0]; Integral sign-shuffled - Frozen +0.0 [+0.0, +0.0]; Integral (D34e) - D30-gated +0.0 [+0.0, +0.0] | static: ThreshAdapt - Frozen -0.2 [-0.9, +0.6]; D30-gated - Frozen +0.1 [-0.5, +0.7]; Integral (D34e) - Frozen +0.3 [-0.3, +1.0]; Integral sign-shuffled - Frozen +0.2 [-0.4, +0.8]; Integral (D34e) - D30-gated +0.2 [-0.5, +0.9] | moving: ThreshAdapt - Frozen -0.8 [-2.7, +1.0]; D30-gated - Frozen -0.8 [-2.1, +0.6]; Integral (D34e) - Frozen -1.0 [-2.5, +0.5]; Integral sign-shuffled - Frozen -1.2 [-2.7, +0.3]; Integral (D34e) - D30-gated -0.2 [-1.6, +1.1] | fall: ThreshAdapt - Frozen +0.1 [-0.4, +0.6]; D30-gated - Frozen +0.1 [-0.4, +0.6]; Integral (D34e) - Frozen +0.1 [-0.5, +0.6]; Integral sign-shuffled - Frozen -0.3 [-0.7, +0.2]; Integral (D34e) - D30-gated +0.0 [-0.6, +0.5]
* per net Δ vs Frozen: net 0: ThreshAdapt +2.2, D30-gated +1.3, Integral (D34e) -0.2, Integral sign-shuffled +0.7; net 1: ThreshAdapt +0.7, D30-gated +1.0, Integral (D34e) +1.7, Integral sign-shuffled +2.5; net 2: ThreshAdapt -0.2, D30-gated -0.5, Integral (D34e) +0.2, Integral sign-shuffled +0.5
* weight logs: D30-gated: gate_closed_frac 0.138, gate_m_mean 0.854, dth_absmean_L0 0.0154, dth_absmean_L1 0.00648; Integral (D34e): gate_closed_frac 0.151, gate_m_mean 0.841, dth_absmean_L0 0.0153, dth_absmean_L1 0.00644, I_absmean_L0 0.0041, I_absmean_L1 0.003, I_kproj_L0 0.00123, I_kproj_L1 0.00135, I_frac_sat_L0 0.00112, I_frac_sat_L1 0.00115, i_drive_mean 0.021; Integral sign-shuffled: gate_closed_frac 0.14, gate_m_mean 0.852, dth_absmean_L0 0.0155, dth_absmean_L1 0.00651, I_absmean_L0 0.00383, I_absmean_L1 0.00283, I_kproj_L0 0.00112, I_kproj_L1 0.00131, I_frac_sat_L0 0.000352, I_frac_sat_L1 0.000484, i_drive_mean 0.0186

