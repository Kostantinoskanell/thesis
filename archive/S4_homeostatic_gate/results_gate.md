# S4' homeostatic gate — evaluation against the pre-registered criteria

| shift | units | Frozen | ThreshAdapt | gated | Δ TA − F [95% CI] | Δ gated − F [95% CI] | p (one-sided t; Holm for E1/latency) | TOST ±5 p (gated vs F) | Δ gated − TA [95% CI] | TA gain retained | gate m̄ / closed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e1 | 60 | 27.4% | 46.0% | 47.3% | +18.6 [+10.9, +26.7] | +19.8 [+13.1, +27.0] | 9.9e-07 | 1 | +1.3 [-2.3, +5.2] | 107% | 0.92 / 0.06 |
| cmd_latency | 120 | 49.7% | 53.3% | 51.2% | +3.6 [+2.1, +5.1] | +1.4 [+0.1, +2.7] | 0.02 | 3.4e-07 | -2.2 [-3.4, -0.9] | 40% | 0.72 / 0.28 |
| steer_bias | 120 | 46.4% | 21.3% | 47.2% | -25.1 [-26.9, -23.3] | +0.9 [-0.3, +2.0] | 0.077 | 1.3e-10 | +26.0 [+24.4, +27.6] | -3% | 0.30 / 0.70 |
| lidar_yaw | 120 | 53.9% | 53.5% | 55.0% | -0.4 [-1.8, +1.0] | +1.1 [-0.2, +2.4] | 0.046 | 1.3e-08 | +1.6 [+0.3, +2.8] | -250% | 0.82 / 0.17 |
| none | 60 | 81.7% | 81.4% | 81.8% | -0.3 [-1.8, +1.1] | +0.1 [-1.2, +1.4] | 0.43 | 2e-10 | +0.4 [-0.8, +1.8] | -33% | 0.85 / 0.14 |

* **C1**: met
* **C2**: met
* **C3**: met
* **C4**: met

**Overall (all of C1–C4): SUCCESS**

Failure composition (% of episodes: static / dynamic collision / timeout / fell):

* e1: Frozen 29.9 / 13.7 / 27.3 / 1.7; ThreshAdapt 34.7 / 13.4 / 4.6 / 1.4; gated 29.5 / 13.8 / 7.9 / 1.5
* cmd_latency: Frozen 21.9 / 26.5 / 0.4 / 1.5; ThreshAdapt 20.2 / 25.3 / 0.0 / 1.2; gated 21.4 / 25.9 / 0.4 / 1.2
* steer_bias: Frozen 26.9 / 25.6 / 0.1 / 1.0; ThreshAdapt 50.2 / 25.0 / 2.0 / 1.5; gated 26.3 / 25.2 / 0.2 / 1.0
* lidar_yaw: Frozen 27.6 / 17.8 / 0.0 / 0.8; ThreshAdapt 27.8 / 18.2 / 0.0 / 0.6; gated 26.6 / 17.7 / 0.0 / 0.7
* none: Frozen 1.8 / 16.1 / 0.0 / 0.4; ThreshAdapt 2.1 / 16.1 / 0.0 / 0.4; gated 1.8 / 16.2 / 0.0 / 0.2

Per net, Δ gated − Frozen: e1: +22.2, +27.3, +10.0; cmd_latency: +1.3, +2.4, +0.5; steer_bias: +1.9, +0.2, +0.5; lidar_yaw: +0.7, +1.1, +1.6; none: +2.0, -0.3, -1.3
