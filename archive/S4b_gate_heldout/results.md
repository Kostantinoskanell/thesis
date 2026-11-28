# S4b — held-out-shift test of the S4' efference-copy gate (pre-registered)

Pre-registration sha256 `edbac1339181e818c0e10f5fd2d1ddc6e97e6c558bbecbea5dda2989b9d24d7a`. Units: 3 nets × seeds 9200–9219 (60 per shift), 30 episodes, all arms run on PC 2. Δ in success-rate points, paired over units, bootstrap 95% CI. Holm over the 3 primary shifts (secondary: over the 2 secondary shifts).

| shift | family | units | Frozen | ThreshAdapt | gated | Δ TA − F | p TA−F (two-sided, Holm) | Q0 | Δ gated − F | TOST ±5 p (Holm) | p gated<F (Holm) | Q1 | Δ gated − TA | p (Holm, Q2 family) | retention R [95% CI] | Q2 | gate closed frac. / m̄ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actuator_asym | primary | 60 | 48.6% | 44.2% | 46.8% | -4.4 [-6.8, -1.9] | 0.0028 | TA hurts | **-1.8 [-4.7, +1.0]** | 0.016 | 0.31 | **NON-HARM** | +2.6 [-0.1, +5.2] | 0.068 | 0.42 [-0.34, 1.04] | harm blocked | 0.21 / 0.77 |
| torque_loss | primary | 60 | 43.3% | 42.7% | 43.7% | -0.6 [-3.8, +2.6] | 0.71 | TA null | **+0.4 [-2.2, +3.1]** | 0.0019 | 1 | **NON-HARM** | +1.0 [-1.8, +3.7] | — | — | — | 0.19 / 0.81 |
| payload | primary | 60 | 44.6% | 46.1% | 44.8% | +1.5 [-1.6, +4.5] | 0.7 | TA null | **+0.2 [-2.7, +3.0]** | 0.0019 | 1 | **NON-HARM** | -1.3 [-4.3, +1.8] | — | — | — | 0.18 / 0.81 |
| terrain | secondary (not in verdict) | 60 | 50.1% | 51.4% | 50.3% | +1.3 [-1.2, +3.8] | 0.59 | TA null | **+0.2 [-2.6, +2.9]** | 0.00064 | 0.55 | **NON-HARM** | -1.2 [-3.3, +0.9] | — | — | — | 0.16 / 0.83 |
| lidar_stale | secondary (not in verdict) | 60 | 60.9% | 61.1% | 60.2% | +0.2 [-1.7, +2.1] | 0.86 | TA null | **-0.7 [-2.5, +1.1]** | 1.9e-05 | 0.44 | **NON-HARM** | -0.9 [-2.8, +1.0] | — | — | — | 0.18 / 0.81 |

**Verdict (pre-registered rule, primary shifts): GENERALISES**

Unadjusted p (paired t two-sided TA−F / TOST G−F / Wilcoxon G−F): actuator_asym: 0.00093 / 0.016 / 0.3; torque_loss: 0.71 / 0.00063 / 0.75; payload: 0.35 / 0.00077 / 0.94; terrain: 0.3 / 0.00064 / 0.82; lidar_stale: 0.86 / 9.7e-06 / 0.47

Failure composition (% of episodes: static / dynamic collision / timeout / fell):

* actuator_asym: Frozen 8.8 / 22.9 / 0.7 / 19.0; TA 12.4 / 20.9 / 0.7 / 21.9; gated 9.6 / 22.1 / 1.0 / 20.6
* torque_loss: Frozen 1.6 / 22.7 / 0.7 / 31.8; TA 2.5 / 22.4 / 0.9 / 31.6; gated 2.3 / 22.4 / 1.3 / 30.3
* payload: Frozen 3.9 / 17.3 / 0.0 / 34.2; TA 3.6 / 17.6 / 0.0 / 32.9; gated 3.1 / 17.7 / 0.1 / 34.5
* terrain: Frozen 3.9 / 17.3 / 0.1 / 28.8; TA 3.7 / 16.1 / 0.2 / 28.7; gated 3.5 / 17.3 / 0.1 / 28.9
* lidar_stale: Frozen 19.1 / 19.5 / 0.0 / 0.5; TA 17.6 / 20.6 / 0.0 / 0.8; gated 18.9 / 20.3 / 0.0 / 0.6

Per net (net 0 / 1 / 2): Δ gated − F | Δ TA − F | Δ gated − TA | gate closed fraction

* actuator_asym: -2.2 / -1.2 / -2.2 | -3.2 / -4.0 / -6.0 | +1.0 / +2.8 / +3.8 | 0.21 / 0.21 / 0.22
* torque_loss: +1.8 / +0.5 / -1.2 | +0.0 / -1.0 / -0.8 | +1.8 / +1.5 / -0.3 | 0.19 / 0.19 / 0.19
* payload: +3.3 / -0.3 / -2.5 | +4.3 / +0.2 / +0.0 | -1.0 / -0.5 / -2.5 | 0.18 / 0.17 / 0.19
* terrain: +2.3 / +2.2 / -4.0 | +5.3 / +2.3 / -3.7 | -3.0 / -0.2 / -0.3 | 0.16 / 0.15 / 0.16
* lidar_stale: +0.8 / +0.3 / -3.3 | +1.5 / -0.3 / -0.7 | -0.7 / +0.7 / -2.7 | 0.18 / 0.18 / 0.18

Threshold drift (mean |Δθ| layer 0 at episode end): actuator_asym: TA 0.0237, gated 0.0122; torque_loss: TA 0.0224, gated 0.0150; payload: TA 0.0187, gated 0.0133; terrain: TA 0.0182, gated 0.0140; lidar_stale: TA 0.0180, gated 0.0131
