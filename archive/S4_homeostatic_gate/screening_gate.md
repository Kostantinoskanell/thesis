# S4' gate screening (screening units only; rule in preregistration.json)

15 episodes per unit, 12 units per task, state carried across episodes. Δ = paired over units, bootstrap 95% CI.

| task | arm | success | Δ vs Frozen [95% CI] |
|---|---|---|---|
| scr_trap | Frozen SNNv2 | 50.6% | — |
| scr_trap | ThreshAdapt SNNv2 | 45.6% | -5.0 [-26.7, +16.7] (n=12) |
| scr_trap | ThreshAdapt gated SNNv2@lo0.3 | 46.7% | -3.9 [-26.7, +18.3] (n=12) |
| scr_trap | ThreshAdapt gated SNNv2@lo0.2 | 45.6% | -5.0 [-16.7, +8.9] (n=12) |
| scr_lat | Frozen SNNv2 | 47.2% | — |
| scr_lat | ThreshAdapt SNNv2 | 51.7% | +4.4 [+0.6, +9.4] (n=12) |
| scr_lat | ThreshAdapt gated SNNv2@lo0.3 | 51.1% | +3.9 [+0.6, +7.2] (n=12) |
| scr_lat | ThreshAdapt gated SNNv2@lo0.2 | 53.9% | +6.7 [+1.1, +12.8] (n=12) |
| scr_steer | Frozen SNNv2 | 43.9% | — |
| scr_steer | ThreshAdapt SNNv2 | 22.8% | -21.1 [-27.2, -14.4] (n=12) |
| scr_steer | ThreshAdapt gated SNNv2@lo0.3 | 43.9% | +0.0 [-3.9, +4.4] (n=12) |
| scr_steer | ThreshAdapt gated SNNv2@lo0.2 | 46.1% | +2.2 [-1.7, +5.6] (n=12) |
| scr_none | Frozen SNNv2 | 88.3% | — |
| scr_none | ThreshAdapt SNNv2 | 86.7% | -1.7 [-5.0, +1.7] (n=12) |
| scr_none | ThreshAdapt gated SNNv2@lo0.3 | 88.3% | +0.0 [-2.2, +2.2] (n=12) |
| scr_none | ThreshAdapt gated SNNv2@lo0.2 | 86.7% | -1.7 [-5.0, +1.1] (n=12) |

* not excluded by scr_none (>= Frozen - 5): ['ThreshAdapt gated SNNv2@lo0.3', 'ThreshAdapt gated SNNv2@lo0.2']
* remove the steer loss on screening (scr_steer >= Frozen - 5): ['ThreshAdapt gated SNNv2@lo0.3', 'ThreshAdapt gated SNNv2@lo0.2']
* objective mean(trap delta, latency delta): ThreshAdapt gated SNNv2@lo0.3: +0.00, ThreshAdapt gated SNNv2@lo0.2: +0.83
* CHOICE: ThreshAdapt gated SNNv2@lo0.2
