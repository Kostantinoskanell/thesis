# S4' adaptive sigma-delta encoder screening (screening units only)

| task | arm | success | Δ vs a = 1 [95% CI] |
|---|---|---|---|
| scr_asd_yaw | Frozen ASD SNNv2@a1 | 50.6% | — |
| scr_asd_yaw | Frozen ASD SNNv2@a8 | 51.1% | +0.6 [-3.3, +5.6] (n=12) |
| scr_asd_yaw | Frozen ASD SNNv2@a4 | 51.7% | +1.1 [-2.8, +5.0] (n=12) |
| scr_asd_none | Frozen ASD SNNv2@a1 | 88.3% | — |
| scr_asd_none | Frozen ASD SNNv2@a8 | 89.4% | +1.1 [-2.2, +3.9] (n=12) |
| scr_asd_none | Frozen ASD SNNv2@a4 | 88.9% | +0.6 [-3.3, +5.0] (n=12) |

| task | arm | input events / decision | mean θ/θ0 |
|---|---|---|---|
| scr_asd_yaw | Frozen ASD SNNv2@a1 | 13.99 | 1.000 |
| scr_asd_yaw | Frozen ASD SNNv2@a8 | 9.50 | 1.742 |
| scr_asd_yaw | Frozen ASD SNNv2@a4 | 8.04 | 2.253 |
| scr_asd_none | Frozen ASD SNNv2@a1 | 12.59 | 1.000 |
| scr_asd_none | Frozen ASD SNNv2@a8 | 8.74 | 1.665 |
| scr_asd_none | Frozen ASD SNNv2@a4 | 7.48 | 2.177 |

* not excluded by scr_asd_none: ['Frozen ASD SNNv2@a8', 'Frozen ASD SNNv2@a4']
* CHOICE: Frozen ASD SNNv2@a4
