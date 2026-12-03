# E2b results (prereg sha256 `99eadb0276dd…`)

Reuse check (re-run F/TA/gated rows on S4b units vs archived S4b rows): actuator_asym 5400/5400, torque_loss 5400/5400, payload 5400/5400, terrain 5400/5400

## Success per arm (% of episodes; unit mean [95% bootstrap CI])

| shift | units | Frozen | ThreshAdapt | D30 gated | D34 integral | DR-frozen | e-prop | R-STDP | BL escape |
|---|---|---|---|---|---|---|---|---|---|
| actuator_asym | 120 | 47.3 [45.8, 48.8] | 43.6 [42.0, 45.2] | 46.1 [44.4, 47.6] | 47.9 [46.3, 49.4] | 44.8 [43.1, 46.4] | 48.5 [46.8, 50.1] | 44.2 [42.7, 45.9] | 46.4 [44.9, 48.0] |
| torque_loss | 120 | 41.9 [40.3, 43.4] | 41.2 [39.7, 42.7] | 42.0 [40.5, 43.6] | 41.9 [40.3, 43.5] | 43.1 [41.4, 44.8] | 40.7 [39.2, 42.2] | 40.4 [38.7, 42.2] | 40.1 [38.5, 41.7] |
| payload | 120 | 43.4 [41.8, 45.1] | 44.7 [43.2, 46.2] | 43.2 [41.5, 44.9] | 43.7 [42.1, 45.4] | 45.3 [43.7, 46.9] | 43.0 [41.4, 44.6] | 43.2 [41.7, 44.7] | 41.7 [40.2, 43.3] |
| terrain | 120 | 49.4 [47.9, 50.9] | 49.7 [48.1, 51.2] | 49.5 [48.0, 50.9] | 48.6 [47.0, 50.0] | 50.4 [48.6, 52.1] | 51.3 [49.7, 52.8] | 48.0 [46.5, 49.6] | 49.0 [47.5, 50.6] |

## Primary: Δ vs Frozen (pts, 95% CI; Holm over 7 arms × 4 shifts = 28)

| shift | arm | Δ [95% CI] | p | Holm p (28) | call | Wilcoxon p | per-net Δ | MDE (α .05 / Holm-28) |
|---|---|---|---|---|---|---|---|---|
| actuator_asym | ThreshAdapt | -3.7 [-5.6, -1.8] | 0.000168 | 0.00437 | hurts | 0.000128 | -1.4 / -4.2 / -5.5 | 2.7 / 3.8 |
| actuator_asym | D30 gated | -1.2 [-3.2, +0.7] | 0.211 | 1 | null | 0.305 | -0.2 / -0.9 / -2.6 | 2.7 / 3.9 |
| actuator_asym | D34 integral | +0.6 [-1.2, +2.3] | 0.526 | 1 | null | 0.236 | -0.4 / +1.8 / +0.4 | 2.6 / 3.6 |
| actuator_asym | DR-frozen | -2.6 [-4.5, -0.6] | 0.0105 | 0.241 | null | 0.0146 | -3.2 / +0.1 / -4.6 | 2.8 / 3.9 |
| actuator_asym | e-prop | +1.2 [-0.6, +2.9] | 0.187 | 1 | null | 0.251 | +1.1 / +2.0 / +0.4 | 2.5 / 3.5 |
| actuator_asym | R-STDP | -3.1 [-5.0, -1.2] | 0.0017 | 0.0424 | hurts | 0.00573 | -4.4 / -2.2 / -2.6 | 2.7 / 3.8 |
| actuator_asym | BL escape | -0.9 [-1.4, -0.3] | 0.00289 | 0.0694 | null | 0.0144 | -0.2 / -1.2 / -1.3 | 0.8 / 1.1 |
| torque_loss | ThreshAdapt | -0.6 [-2.7, +1.5] | 0.551 | 1 | null | 0.488 | +0.0 / -0.7 / -1.2 | 3.0 / 4.2 |
| torque_loss | D30 gated | +0.2 [-1.6, +2.0] | 0.859 | 1 | null | 0.715 | +1.9 / -0.3 / -1.1 | 2.6 / 3.7 |
| torque_loss | D34 integral | +0.0 [-1.8, +1.8] | 0.976 | 1 | null | 0.942 | -1.0 / +0.8 / +0.3 | 2.6 / 3.7 |
| torque_loss | DR-frozen | +1.2 [-0.9, +3.3] | 0.24 | 1 | null | 0.223 | +3.6 / +1.8 / -1.7 | 3.0 / 4.2 |
| torque_loss | e-prop | -1.2 [-2.8, +0.5] | 0.169 | 1 | null | 0.182 | -0.3 / -1.9 / -1.3 | 2.4 / 3.3 |
| torque_loss | R-STDP | -1.4 [-3.4, +0.5] | 0.155 | 1 | null | 0.0847 | -2.2 / -2.1 / -0.0 | 2.8 / 3.9 |
| torque_loss | BL escape | -1.8 [-2.6, -1.0] | 3.54e-05 | 0.000956 | hurts | 9.09e-05 | -2.2 / -0.9 / -2.2 | 1.2 / 1.6 |
| payload | ThreshAdapt | +1.2 [-0.9, +3.4] | 0.267 | 1 | null | 0.261 | +0.2 / +2.5 / +1.0 | 3.1 / 4.4 |
| payload | D30 gated | -0.2 [-2.4, +1.9] | 0.818 | 1 | null | 0.691 | +0.2 / +2.1 / -3.0 | 3.0 / 4.3 |
| payload | D34 integral | +0.3 [-1.9, +2.5] | 0.806 | 1 | null | 0.858 | -0.1 / +4.0 / -3.1 | 3.2 / 4.5 |
| payload | DR-frozen | +1.8 [-0.3, +4.0] | 0.103 | 1 | null | 0.152 | +3.8 / +2.2 / -0.4 | 3.1 / 4.4 |
| payload | e-prop | -0.5 [-2.3, +1.4] | 0.618 | 1 | null | 0.553 | -0.1 / +0.4 / -1.8 | 2.6 / 3.7 |
| payload | R-STDP | -0.2 [-2.2, +1.7] | 0.803 | 1 | null | 0.778 | -0.8 / +2.1 / -2.1 | 2.8 / 4.0 |
| payload | BL escape | -1.7 [-2.3, -1.1] | 1.46e-07 | 4.1e-06 | hurts | 2.8e-06 | -1.7 / -1.2 / -2.3 | 0.9 / 1.2 |
| terrain | ThreshAdapt | +0.3 [-1.7, +2.2] | 0.759 | 1 | null | 0.428 | +3.2 / +0.6 / -2.8 | 2.8 / 3.9 |
| terrain | D30 gated | +0.1 [-1.8, +1.9] | 0.907 | 1 | null | 0.67 | +1.9 / +1.5 / -3.1 | 2.7 / 3.8 |
| terrain | D34 integral | -0.8 [-2.7, +1.1] | 0.392 | 1 | null | 0.294 | -0.2 / -1.3 / -1.0 | 2.7 / 3.8 |
| terrain | DR-frozen | +1.0 [-1.2, +3.2] | 0.385 | 1 | null | 0.458 | +2.8 / +1.6 / -1.4 | 3.1 / 4.4 |
| terrain | e-prop | +1.9 [+0.3, +3.4] | 0.0189 | 0.416 | null | 0.0157 | +4.3 / +1.2 / +0.2 | 2.2 / 3.1 |
| terrain | R-STDP | -1.4 [-3.3, +0.6] | 0.172 | 1 | null | 0.18 | +0.7 / -2.2 / -2.5 | 2.8 / 3.9 |
| terrain | BL escape | -0.4 [-0.8, +0.1] | 0.0944 | 1 | null | 0.104 | +0.0 / -0.5 / -0.7 | 0.6 / 0.9 |

## Primary: non-harm of D30 and D34 (TOST ±5, Holm over 8)

| shift | arm | Δ [95% CI] | TOST p | TOST Holm p (8) | primary call | non-harm |
|---|---|---|---|---|---|---|
| actuator_asym | D30 gated | -1.2 [-3.2, +0.7] | 8.27e-05 | 8.27e-05 | null | **NON-HARM** |
| torque_loss | D30 gated | +0.2 [-1.6, +2.0] | 5.2e-07 | 3.64e-06 | null | **NON-HARM** |
| payload | D30 gated | -0.2 [-2.4, +1.9] | 1.34e-05 | 5.34e-05 | null | **NON-HARM** |
| terrain | D30 gated | +0.1 [-1.8, +1.9] | 5.31e-07 | 3.64e-06 | null | **NON-HARM** |
| actuator_asym | D34 integral | +0.6 [-1.2, +2.3] | 2.19e-06 | 1.09e-05 | null | **NON-HARM** |
| torque_loss | D34 integral | +0.0 [-1.8, +1.8] | 2.87e-07 | 2.3e-06 | null | **NON-HARM** |
| payload | D34 integral | +0.3 [-1.9, +2.5] | 2.78e-05 | 5.56e-05 | null | **NON-HARM** |
| terrain | D34 integral | -0.8 [-2.7, +1.1] | 1.81e-05 | 5.42e-05 | null | **NON-HARM** |

**Verdicts:** D30 gated: **PROTECTIVE**; D34 integral: **PROTECTIVE**. D34 adaptive (helps) on: no shift

## Secondary contrasts (Holm over 12)

| shift | contrast | Δ [95% CI] | p | Holm p (12) |
|---|---|---|---|---|
| actuator_asym | D34 integral − D30 gated | +1.8 [-0.0, +3.7] | 0.0578 | 0.578 |
| actuator_asym | D34 integral − ThreshAdapt | +4.3 [+2.3, +6.2] | 3.86e-05 | 0.000464 |
| actuator_asym | D30 gated − ThreshAdapt | +2.5 [+0.7, +4.2] | 0.00787 | 0.0866 |
| torque_loss | D34 integral − D30 gated | -0.1 [-2.0, +1.7] | 0.884 | 1 |
| torque_loss | D34 integral − ThreshAdapt | +0.7 [-1.3, +2.6] | 0.513 | 1 |
| torque_loss | D30 gated − ThreshAdapt | +0.8 [-1.0, +2.7] | 0.401 | 1 |
| payload | D34 integral − D30 gated | +0.5 [-1.6, +2.6] | 0.625 | 1 |
| payload | D34 integral − ThreshAdapt | -1.0 [-3.1, +1.2] | 0.382 | 1 |
| payload | D30 gated − ThreshAdapt | -1.5 [-3.7, +0.6] | 0.176 | 1 |
| terrain | D34 integral − D30 gated | -0.9 [-2.9, +1.0] | 0.344 | 1 |
| terrain | D34 integral − ThreshAdapt | -1.1 [-3.3, +1.0] | 0.289 | 1 |
| terrain | D30 gated − ThreshAdapt | -0.2 [-2.1, +1.8] | 0.845 | 1 |

## Secondary: Δ vs DR-frozen and R4 §5 'adapts' (helps vs Frozen AND Δ vs DR ≥ 0)

| shift | Frozen | ThreshAdapt | D30 gated | D34 integral | e-prop | R-STDP | BL escape | adapts |
|---|---|---|---|---|---|---|---|---|
| actuator_asym | +2.6 [+0.6, +4.5] | -1.1 [-3.1, +0.8] | +1.3 [-0.8, +3.5] | +3.1 [+1.2, +5.0] | +3.7 [+1.7, +5.7] | -0.5 [-2.5, +1.5] | +1.7 [-0.2, +3.6] | none |
| torque_loss | -1.2 [-3.3, +0.9] | -1.9 [-4.0, +0.3] | -1.1 [-2.9, +0.8] | -1.2 [-3.3, +0.9] | -2.4 [-4.4, -0.4] | -2.7 [-5.0, -0.4] | -3.0 [-5.1, -0.8] | none |
| payload | -1.8 [-4.0, +0.3] | -0.6 [-2.7, +1.5] | -2.1 [-4.1, -0.1] | -1.6 [-3.8, +0.7] | -2.3 [-4.5, -0.1] | -2.1 [-4.1, -0.1] | -3.6 [-5.8, -1.4] | none |
| terrain | -1.0 [-3.2, +1.2] | -0.7 [-2.8, +1.5] | -0.9 [-3.0, +1.2] | -1.8 [-3.9, +0.3] | +0.9 [-1.3, +3.0] | -2.3 [-4.5, -0.2] | -1.4 [-3.6, +0.8] | none |

## Secondary: S4b units (9200–9219) vs fresh units (9700–9719), Δ vs Frozen

| shift | arm | S4b units Δ [CI] | fresh units Δ [CI] (TOST p) |
|---|---|---|---|
| actuator_asym | ThreshAdapt | -4.4 [-6.8, -1.9] | -3.0 [-5.7, -0.2] (0.0836) |
| actuator_asym | D30 gated | -1.8 [-4.7, +1.0] | -0.6 [-3.1, +1.9] (0.000695) |
| actuator_asym | D34 integral | +0.1 [-2.6, +2.6] | +1.1 [-1.4, +3.5] (0.00162) |
| actuator_asym | DR-frozen | -4.3 [-6.7, -1.8] | -0.8 [-3.8, +2.1] (0.00367) |
| actuator_asym | e-prop | +0.9 [-1.4, +3.3] | +1.4 [-1.1, +3.9] (0.00342) |
| actuator_asym | R-STDP | -3.4 [-5.9, -0.9] | -2.7 [-5.6, +0.1] (0.0607) |
| actuator_asym | BL escape | -0.8 [-1.7, +0.1] | -0.9 [-1.6, -0.3] (7.98e-18) |
| torque_loss | ThreshAdapt | -0.6 [-3.8, +2.6] | -0.7 [-3.4, +2.1] (0.00137) |
| torque_loss | D30 gated | +0.4 [-2.2, +3.1] | -0.1 [-2.7, +2.4] (0.000176) |
| torque_loss | D34 integral | -0.6 [-3.2, +2.1] | +0.6 [-2.0, +3.2] (0.000748) |
| torque_loss | DR-frozen | -0.1 [-3.2, +3.2] | +2.6 [+0.1, +5.1] (0.0328) |
| torque_loss | e-prop | -3.0 [-5.6, -0.4] | +0.7 [-1.3, +2.6] (2.83e-05) |
| torque_loss | R-STDP | -2.2 [-5.1, +0.9] | -0.7 [-3.1, +1.8] (0.000549) |
| torque_loss | BL escape | -2.2 [-3.3, -1.2] | -1.3 [-2.6, -0.2] (6.11e-08) |
| payload | ThreshAdapt | +1.5 [-1.6, +4.5] | +1.0 [-2.1, +4.1] (0.00758) |
| payload | D30 gated | +0.2 [-2.7, +3.0] | -0.7 [-3.7, +2.6] (0.00494) |
| payload | D34 integral | -1.3 [-4.4, +1.6] | +1.9 [-1.2, +5.2] (0.0311) |
| payload | DR-frozen | +1.7 [-1.3, +4.5] | +2.0 [-1.1, +5.3] (0.038) |
| payload | e-prop | -0.3 [-2.5, +1.9] | -0.7 [-3.6, +2.3] (0.00277) |
| payload | R-STDP | -1.0 [-3.6, +1.4] | +0.5 [-2.4, +3.4] (0.00198) |
| payload | BL escape | -2.2 [-3.1, -1.3] | -1.2 [-2.0, -0.4] (1.46e-13) |
| terrain | ThreshAdapt | +1.3 [-1.2, +3.8] | -0.7 [-3.8, +2.2] (0.0036) |
| terrain | D30 gated | +0.2 [-2.6, +2.9] | +0.1 [-2.4, +2.4] (0.00012) |
| terrain | D34 integral | -1.6 [-4.5, +1.3] | -0.1 [-2.4, +2.3] (8.73e-05) |
| terrain | DR-frozen | +2.6 [-0.7, +6.0] | -0.7 [-3.4, +2.1] (0.00194) |
| terrain | e-prop | +2.1 [-0.1, +4.2] | +1.7 [-0.6, +3.9] (0.00282) |
| terrain | R-STDP | -1.2 [-4.1, +1.7] | -1.5 [-4.1, +1.1] (0.00586) |
| terrain | BL escape | +0.1 [-0.6, +0.8] | -0.8 [-1.4, -0.3] (4.66e-21) |

## Secondary: 5-way outcome split, original labels (% of episodes: success / static / moving / fall / timeout)

| shift | Frozen | ThreshAdapt | D30 gated | D34 integral | DR-frozen | e-prop | R-STDP | BL escape |
|---|---|---|---|---|---|---|---|---|
| actuator_asym | 47.3 / 8.4 / 23.4 / 20.1 / 0.8 | 43.6 / 11.9 / 22.4 / 21.4 / 0.7 | 46.1 / 10.0 / 22.6 / 20.4 / 0.9 | 47.9 / 7.7 / 23.6 / 19.2 / 1.7 | 44.8 / 10.1 / 24.1 / 19.7 / 1.4 | 48.5 / 8.5 / 23.3 / 18.8 / 0.9 | 44.2 / 9.9 / 23.0 / 21.9 / 1.0 | 46.4 / 8.7 / 21.2 / 23.6 / 0.1 |
| torque_loss | 41.9 / 1.9 / 23.0 / 32.2 / 0.9 | 41.2 / 2.6 / 23.9 / 31.7 / 0.6 | 42.0 / 2.3 / 23.8 / 30.6 / 1.2 | 41.9 / 2.1 / 24.4 / 29.8 / 1.9 | 43.1 / 2.5 / 22.9 / 30.4 / 1.0 | 40.7 / 2.6 / 23.6 / 32.2 / 0.9 | 40.4 / 3.0 / 24.3 / 31.6 / 0.7 | 40.1 / 2.2 / 21.2 / 36.4 / 0.1 |
| payload | 43.4 / 3.9 / 18.1 / 34.6 / 0.0 | 44.7 / 3.4 / 18.8 / 33.0 / 0.0 | 43.2 / 3.4 / 18.4 / 34.9 / 0.0 | 43.7 / 3.8 / 17.8 / 34.7 / 0.1 | 45.3 / 4.8 / 17.0 / 32.9 / 0.0 | 43.0 / 3.7 / 18.6 / 34.7 / 0.0 | 43.2 / 4.6 / 18.1 / 34.1 / 0.1 | 41.7 / 3.8 / 17.6 / 36.9 / 0.0 |
| terrain | 49.4 / 3.8 / 18.0 / 28.7 / 0.1 | 49.7 / 3.5 / 17.9 / 28.8 / 0.1 | 49.5 / 3.3 / 18.0 / 29.2 / 0.1 | 48.6 / 3.6 / 17.4 / 30.4 / 0.1 | 50.4 / 5.1 / 17.4 / 27.1 / 0.1 | 51.3 / 3.4 / 17.8 / 27.4 / 0.1 | 48.0 / 5.0 / 17.5 / 29.3 / 0.1 | 49.0 / 4.1 / 17.7 / 29.2 / 0.0 |

Δ vs Frozen per outcome (original labels; pts [95% CI]) for the arms whose success differs or that are pre-registered:

| shift | arm | success | static | moving | fall | timeout |
|---|---|---|---|---|---|---|
| actuator_asym | ThreshAdapt | -3.7 [-5.6, -1.8] | +3.4 [+2.2, +4.7] | -1.0 [-2.5, +0.5] | +1.4 [-0.1, +2.9] | -0.1 [-0.5, +0.2] |
| actuator_asym | D30 gated | -1.2 [-3.2, +0.7] | +1.6 [+0.5, +2.6] | -0.8 [-2.2, +0.6] | +0.4 [-1.3, +2.1] | +0.1 [-0.3, +0.4] |
| actuator_asym | D34 integral | +0.6 [-1.2, +2.3] | -0.7 [-1.9, +0.4] | +0.2 [-1.4, +1.7] | -0.9 [-2.6, +0.9] | +0.8 [+0.3, +1.3] |
| actuator_asym | DR-frozen | -2.6 [-4.5, -0.6] | +1.6 [+0.4, +2.9] | +0.7 [-0.7, +2.2] | -0.4 [-1.8, +1.1] | +0.5 [+0.1, +1.0] |
| actuator_asym | e-prop | +1.2 [-0.6, +2.9] | +0.0 [-0.9, +1.0] | -0.1 [-1.3, +1.2] | -1.2 [-2.8, +0.4] | +0.1 [-0.3, +0.5] |
| actuator_asym | R-STDP | -3.1 [-5.0, -1.2] | +1.4 [+0.3, +2.6] | -0.4 [-2.0, +1.2] | +1.8 [+0.1, +3.7] | +0.2 [-0.2, +0.6] |
| actuator_asym | BL escape | -0.9 [-1.4, -0.3] | +0.2 [-0.1, +0.6] | -2.1 [-2.7, -1.5] | +3.5 [+2.6, +4.4] | -0.8 [-1.1, -0.5] |
| torque_loss | ThreshAdapt | -0.6 [-2.7, +1.5] | +0.7 [+0.1, +1.3] | +0.8 [-0.6, +2.3] | -0.5 [-2.7, +1.7] | -0.3 [-0.8, +0.1] |
| torque_loss | D30 gated | +0.2 [-1.6, +2.0] | +0.3 [-0.3, +1.0] | +0.8 [-0.6, +2.1] | -1.6 [-3.6, +0.4] | +0.3 [-0.2, +0.8] |
| torque_loss | D34 integral | +0.0 [-1.8, +1.8] | +0.1 [-0.4, +0.7] | +1.4 [-0.1, +2.8] | -2.5 [-4.4, -0.4] | +0.9 [+0.4, +1.5] |
| torque_loss | DR-frozen | +1.2 [-0.9, +3.3] | +0.6 [-0.1, +1.2] | -0.1 [-1.6, +1.4] | -1.8 [-3.9, +0.3] | +0.1 [-0.3, +0.5] |
| torque_loss | e-prop | -1.2 [-2.8, +0.5] | +0.6 [+0.1, +1.2] | +0.6 [-0.7, +1.9] | -0.1 [-1.7, +1.6] | -0.0 [-0.4, +0.4] |
| torque_loss | R-STDP | -1.4 [-3.4, +0.5] | +1.0 [+0.3, +1.7] | +1.3 [-0.4, +2.9] | -0.7 [-2.8, +1.4] | -0.2 [-0.7, +0.2] |
| torque_loss | BL escape | -1.8 [-2.6, -1.0] | +0.2 [-0.0, +0.5] | -1.8 [-2.5, -1.2] | +4.2 [+3.3, +5.1] | -0.8 [-1.2, -0.5] |
| payload | ThreshAdapt | +1.2 [-0.9, +3.4] | -0.4 [-1.3, +0.4] | +0.7 [-0.4, +1.9] | -1.6 [-3.6, +0.4] | +0.0 [+0.0, +0.0] |
| payload | D30 gated | -0.2 [-2.4, +1.9] | -0.4 [-1.3, +0.4] | +0.3 [-0.8, +1.4] | +0.3 [-1.9, +2.5] | +0.0 [+0.0, +0.1] |
| payload | D34 integral | +0.3 [-1.9, +2.5] | -0.1 [-0.9, +0.6] | -0.3 [-1.6, +0.9] | +0.1 [-2.1, +2.3] | +0.1 [+0.0, +0.1] |
| payload | DR-frozen | +1.8 [-0.3, +4.0] | +0.9 [+0.0, +1.9] | -1.1 [-2.5, +0.3] | -1.6 [-3.9, +0.6] | +0.0 [+0.0, +0.0] |
| payload | e-prop | -0.5 [-2.3, +1.4] | -0.2 [-0.9, +0.6] | +0.6 [-0.6, +1.7] | +0.1 [-1.9, +2.1] | +0.0 [+0.0, +0.0] |
| payload | R-STDP | -0.2 [-2.2, +1.7] | +0.7 [-0.2, +1.7] | -0.0 [-1.3, +1.4] | -0.5 [-2.5, +1.6] | +0.1 [+0.0, +0.1] |
| payload | BL escape | -1.7 [-2.3, -1.1] | -0.1 [-0.4, +0.2] | -0.5 [-0.9, -0.1] | +2.3 [+1.6, +3.1] | +0.0 [+0.0, +0.0] |
| terrain | ThreshAdapt | +0.3 [-1.7, +2.2] | -0.4 [-1.2, +0.4] | -0.1 [-1.2, +1.1] | +0.1 [-1.8, +2.0] | +0.0 [-0.1, +0.1] |
| terrain | D30 gated | +0.1 [-1.8, +1.9] | -0.5 [-1.2, +0.2] | -0.0 [-1.1, +1.1] | +0.4 [-1.6, +2.4] | -0.0 [-0.1, +0.1] |
| terrain | D34 integral | -0.8 [-2.7, +1.1] | -0.2 [-1.0, +0.5] | -0.6 [-1.9, +0.8] | +1.6 [-0.5, +3.8] | -0.0 [-0.1, +0.1] |
| terrain | DR-frozen | +1.0 [-1.2, +3.2] | +1.3 [+0.4, +2.1] | -0.6 [-1.9, +0.7] | -1.6 [-3.9, +0.7] | -0.0 [-0.1, +0.1] |
| terrain | e-prop | +1.9 [+0.3, +3.4] | -0.4 [-1.1, +0.2] | -0.2 [-1.2, +0.8] | -1.3 [-2.9, +0.3] | +0.0 [-0.1, +0.1] |
| terrain | R-STDP | -1.4 [-3.3, +0.6] | +1.2 [+0.2, +2.3] | -0.4 [-1.9, +1.0] | +0.6 [-1.4, +2.7] | +0.0 [-0.1, +0.1] |
| terrain | BL escape | -0.4 [-0.8, +0.1] | +0.2 [-0.0, +0.5] | -0.3 [-0.6, +0.0] | +0.5 [-0.0, +1.1] | -0.1 [-0.1, +0.0] |

## Secondary: 5-way outcome split, collapse relabel (trunk < 0.20 m > 1 s → fall) (% of episodes: success / static / moving / fall / timeout)

| shift | Frozen | ThreshAdapt | D30 gated | D34 integral | DR-frozen | e-prop | R-STDP | BL escape |
|---|---|---|---|---|---|---|---|---|
| actuator_asym | 47.3 / 7.9 / 19.3 / 25.4 / 0.1 | 43.6 / 11.1 / 18.5 / 26.8 / 0.0 | 46.1 / 9.4 / 17.7 / 26.7 / 0.0 | 47.9 / 7.2 / 18.4 / 26.4 / 0.0 | 44.8 / 9.6 / 19.3 / 26.3 / 0.0 | 48.5 / 8.0 / 19.0 / 24.5 / 0.1 | 44.2 / 9.4 / 18.4 / 28.0 / 0.0 | 46.4 / 7.9 / 18.5 / 27.1 / 0.0 |
| torque_loss | 41.9 / 1.8 / 21.1 / 35.3 / 0.1 | 41.2 / 2.3 / 22.2 / 34.2 / 0.1 | 42.0 / 2.0 / 21.9 / 34.0 / 0.0 | 41.9 / 1.8 / 21.2 / 35.0 / 0.1 | 43.1 / 1.9 / 20.5 / 34.4 / 0.1 | 40.7 / 2.3 / 21.6 / 35.3 / 0.1 | 40.4 / 2.5 / 22.3 / 34.7 / 0.1 | 40.1 / 2.0 / 20.0 / 37.8 / 0.0 |
| payload | 43.4 / 3.8 / 18.0 / 34.8 / 0.0 | 44.7 / 3.4 / 18.6 / 33.3 / 0.0 | 43.2 / 3.4 / 18.2 / 35.2 / 0.0 | 43.7 / 3.7 / 17.6 / 35.0 / 0.0 | 45.3 / 4.8 / 16.8 / 33.2 / 0.0 | 43.0 / 3.7 / 18.5 / 34.8 / 0.0 | 43.2 / 4.5 / 17.9 / 34.4 / 0.1 | 41.7 / 3.8 / 17.4 / 37.1 / 0.0 |
| terrain | 49.4 / 3.8 / 17.7 / 29.2 / 0.0 | 49.7 / 3.5 / 17.7 / 29.2 / 0.0 | 49.5 / 3.3 / 17.8 / 29.4 / 0.0 | 48.6 / 3.5 / 17.2 / 30.7 / 0.0 | 50.4 / 5.1 / 17.2 / 27.3 / 0.0 | 51.3 / 3.4 / 17.7 / 27.7 / 0.0 | 48.0 / 5.0 / 17.3 / 29.6 / 0.0 | 49.0 / 4.0 / 17.4 / 29.6 / 0.0 |

Δ vs Frozen per outcome (collapse relabel (trunk < 0.20 m > 1 s → fall); pts [95% CI]) for the arms whose success differs or that are pre-registered:

| shift | arm | success | static | moving | fall | timeout |
|---|---|---|---|---|---|---|
| actuator_asym | ThreshAdapt | -3.7 [-5.6, -1.8] | +3.3 [+2.1, +4.4] | -0.8 [-2.2, +0.6] | +1.4 [-0.4, +3.1] | -0.1 [-0.2, -0.0] |
| actuator_asym | D30 gated | -1.2 [-3.2, +0.7] | +1.6 [+0.6, +2.6] | -1.6 [-2.8, -0.4] | +1.3 [-0.6, +3.3] | -0.1 [-0.2, +0.0] |
| actuator_asym | D34 integral | +0.6 [-1.2, +2.3] | -0.6 [-1.8, +0.5] | -0.9 [-2.3, +0.5] | +1.1 [-0.8, +2.9] | -0.1 [-0.2, -0.0] |
| actuator_asym | DR-frozen | -2.6 [-4.5, -0.6] | +1.7 [+0.5, +2.9] | +0.0 [-1.3, +1.4] | +0.9 [-0.9, +2.6] | -0.1 [-0.2, +0.0] |
| actuator_asym | e-prop | +1.2 [-0.6, +2.9] | +0.1 [-0.9, +1.1] | -0.3 [-1.4, +0.8] | -0.9 [-2.6, +0.9] | -0.1 [-0.2, +0.1] |
| actuator_asym | R-STDP | -3.1 [-5.0, -1.2] | +1.5 [+0.4, +2.7] | -0.9 [-2.3, +0.5] | +2.6 [+0.7, +4.6] | -0.1 [-0.2, +0.0] |
| actuator_asym | BL escape | -0.9 [-1.4, -0.3] | +0.0 [-0.3, +0.3] | -0.8 [-1.2, -0.4] | +1.8 [+1.1, +2.4] | -0.1 [-0.2, -0.0] |
| torque_loss | ThreshAdapt | -0.6 [-2.7, +1.5] | +0.6 [-0.0, +1.1] | +1.1 [-0.2, +2.4] | -1.1 [-3.3, +1.1] | +0.0 [-0.1, +0.2] |
| torque_loss | D30 gated | +0.2 [-1.6, +2.0] | +0.3 [-0.3, +0.8] | +0.9 [-0.4, +2.1] | -1.3 [-3.2, +0.7] | -0.1 [-0.1, +0.0] |
| torque_loss | D34 integral | +0.0 [-1.8, +1.8] | +0.1 [-0.5, +0.6] | +0.2 [-1.2, +1.5] | -0.3 [-2.2, +1.7] | +0.1 [-0.1, +0.2] |
| torque_loss | DR-frozen | +1.2 [-0.9, +3.3] | +0.2 [-0.4, +0.8] | -0.6 [-2.0, +0.8] | -0.9 [-3.0, +1.3] | +0.0 [-0.1, +0.1] |
| torque_loss | e-prop | -1.2 [-2.8, +0.5] | +0.6 [+0.1, +1.1] | +0.5 [-0.7, +1.8] | +0.0 [-1.6, +1.6] | +0.1 [+0.0, +0.1] |
| torque_loss | R-STDP | -1.4 [-3.4, +0.5] | +0.7 [+0.1, +1.4] | +1.2 [-0.2, +2.7] | -0.6 [-2.8, +1.5] | +0.0 [-0.1, +0.1] |
| torque_loss | BL escape | -1.8 [-2.6, -1.0] | +0.3 [+0.1, +0.5] | -1.0 [-1.6, -0.5] | +2.6 [+1.7, +3.4] | -0.0 [-0.1, +0.0] |
| payload | ThreshAdapt | +1.2 [-0.9, +3.4] | -0.4 [-1.2, +0.4] | +0.6 [-0.6, +1.8] | -1.5 [-3.5, +0.5] | +0.0 [+0.0, +0.0] |
| payload | D30 gated | -0.2 [-2.4, +1.9] | -0.4 [-1.3, +0.4] | +0.2 [-0.9, +1.3] | +0.5 [-1.6, +2.7] | +0.0 [+0.0, +0.0] |
| payload | D34 integral | +0.3 [-1.9, +2.5] | -0.1 [-0.9, +0.6] | -0.4 [-1.7, +0.8] | +0.2 [-2.0, +2.4] | +0.0 [+0.0, +0.1] |
| payload | DR-frozen | +1.8 [-0.3, +4.0] | +1.0 [+0.1, +1.9] | -1.2 [-2.6, +0.1] | -1.6 [-3.8, +0.7] | +0.0 [+0.0, +0.0] |
| payload | e-prop | -0.5 [-2.3, +1.4] | -0.1 [-0.9, +0.6] | +0.6 [-0.5, +1.7] | +0.1 [-1.9, +2.0] | +0.0 [+0.0, +0.0] |
| payload | R-STDP | -0.2 [-2.2, +1.7] | +0.7 [-0.3, +1.7] | -0.1 [-1.4, +1.2] | -0.4 [-2.4, +1.6] | +0.1 [+0.0, +0.1] |
| payload | BL escape | -1.7 [-2.3, -1.1] | -0.0 [-0.3, +0.3] | -0.6 [-1.0, -0.2] | +2.3 [+1.6, +3.1] | +0.0 [+0.0, +0.0] |
| terrain | ThreshAdapt | +0.3 [-1.7, +2.2] | -0.3 [-1.1, +0.5] | -0.0 [-1.1, +1.1] | +0.0 [-1.9, +2.0] | +0.0 [+0.0, +0.0] |
| terrain | D30 gated | +0.1 [-1.8, +1.9] | -0.4 [-1.2, +0.3] | +0.1 [-1.0, +1.2] | +0.2 [-1.8, +2.3] | +0.0 [+0.0, +0.0] |
| terrain | D34 integral | -0.8 [-2.7, +1.1] | -0.2 [-0.9, +0.5] | -0.5 [-1.9, +0.9] | +1.5 [-0.6, +3.7] | +0.0 [+0.0, +0.1] |
| terrain | DR-frozen | +1.0 [-1.2, +3.2] | +1.3 [+0.5, +2.2] | -0.4 [-1.8, +0.9] | -1.9 [-4.2, +0.4] | +0.0 [+0.0, +0.0] |
| terrain | e-prop | +1.9 [+0.3, +3.4] | -0.4 [-1.0, +0.3] | -0.0 [-1.1, +1.0] | -1.5 [-3.1, +0.1] | +0.0 [+0.0, +0.0] |
| terrain | R-STDP | -1.4 [-3.3, +0.6] | +1.3 [+0.3, +2.4] | -0.4 [-1.8, +1.0] | +0.4 [-1.6, +2.5] | +0.0 [+0.0, +0.1] |
| terrain | BL escape | -0.4 [-0.8, +0.1] | +0.2 [+0.0, +0.5] | -0.3 [-0.6, +0.0] | +0.4 [-0.1, +0.9] | +0.0 [+0.0, +0.0] |

## Collapse relabel bookkeeping

| shift | Frozen timeouts (collapsed) | relabelled → fall, by original label (Frozen) | collapse then reached (Frozen) | median h_min of Frozen failures (m) |
|---|---|---|---|---|
| actuator_asym | 30 (26) | {'moving': 146, 'timeout': 26, 'static': 20} | 31 | 0.186 |
| torque_loss | 34 (32) | {'moving': 71, 'timeout': 32, 'static': 7} | 32 | 0.179 |
| payload | 0 (0) | {'moving': 4, 'static': 2} | 12 | 0.186 |
| terrain | 3 (3) | {'moving': 10, 'static': 3, 'timeout': 3} | 0 | 0.208 |

Relabelled episodes per arm (all original labels): actuator_asym: Frozen 192, ThreshAdapt 191, D30 gated 226, D34 integral 261, DR-frozen 237, e-prop 204, R-STDP 219, BL escape 128; torque_loss: Frozen 110, ThreshAdapt 90, D30 gated 123, D34 integral 188, DR-frozen 144, e-prop 113, R-STDP 113, BL escape 52; payload: Frozen 6, ThreshAdapt 9, D30 gated 12, D34 integral 10, DR-frozen 8, e-prop 4, R-STDP 10, BL escape 6; terrain: Frozen 16, ThreshAdapt 12, D30 gated 8, D34 integral 12, DR-frozen 7, e-prop 9, R-STDP 10, BL escape 11

## Learning curves (descriptive): DiD = (last 5 − first 5 episodes) of arm minus that of Frozen

| shift | ThreshAdapt | D30 gated | D34 integral | DR-frozen | e-prop | R-STDP | BL escape |
|---|---|---|---|---|---|---|---|
| actuator_asym | -4.2 (p 0.23) | -4.5 (p 0.18) | -4.2 (p 0.24) | -0.3 (p 0.93) | +2.5 (p 0.37) | -2.7 (p 0.47) | -0.7 (p 0.52) |
| torque_loss | -0.2 (p 0.96) | +1.7 (p 0.62) | -1.2 (p 0.74) | +3.2 (p 0.36) | +3.5 (p 0.19) | -4.8 (p 0.16) | +0.7 (p 0.66) |
| payload | -4.0 (p 0.29) | -4.0 (p 0.25) | -7.5 (p 0.056) | -1.8 (p 0.63) | -0.0 (p 1) | -2.0 (p 0.59) | +0.0 (p 1) |
| terrain | -4.5 (p 0.22) | -1.7 (p 0.65) | +1.7 (p 0.63) | -7.5 (p 0.029) | -1.5 (p 0.62) | -9.3 (p 0.026) | -1.7 (p 0.058) |

## BL escape reflex and standstills

| shift | escape episodes % | mean escapes/ep | Frozen ≥5 s standstill % | Frozen mean longest standstill (s) |
|---|---|---|---|---|
| actuator_asym | 20.6 | 0.67 | 14.2 | 2.6 |
| torque_loss | 30.3 | 0.55 | 8.2 | 2.1 |
| payload | 15.1 | 0.19 | 1.4 | 1.0 |
| terrain | 9.6 | 0.13 | 1.3 | 0.8 |

## Weight logs (mean over unit-episodes)

* actuator_asym · ThreshAdapt: dth_absmean_L0 0.02366, dth_absmean_L1 0.01064, hidden_rate 0.04509
* actuator_asym · D30 gated: dth_absmean_L0 0.0125, dth_absmean_L1 0.00517, gate_closed_frac 0.2099, s_motor_end -0.1771, hidden_rate 0.045
* actuator_asym · D34 integral: dth_absmean_L0 0.0121, dth_absmean_L1 0.004978, gate_closed_frac 0.2288, s_motor_end -0.1792, I_absmean_L0 0.008475, I_frac_sat_L0 0.02086, I_absmean_L1 0.005955, I_frac_sat_L1 0.01636, i_drive_mean -0.08545, hidden_rate 0.04484
* actuator_asym · e-prop: dW_L0 0.004562, dWrel_L0 0.0002864, dW_L2 0.007034, dWrel_L2 0.002525, td_absmean 0.01687, hidden_rate 0.04499
* actuator_asym · R-STDP: dW_L0 0.6976, dWrel_L0 0.04384, dW_L2 0.01785, dWrel_L2 0.006424, hidden_rate 0.04514
* torque_loss · ThreshAdapt: dth_absmean_L0 0.02247, dth_absmean_L1 0.009111, hidden_rate 0.04443
* torque_loss · D30 gated: dth_absmean_L0 0.01488, dth_absmean_L1 0.00586, gate_closed_frac 0.191, s_motor_end -0.06814, hidden_rate 0.04423
* torque_loss · D34 integral: dth_absmean_L0 0.01443, dth_absmean_L1 0.005664, gate_closed_frac 0.2139, s_motor_end -0.07692, I_absmean_L0 0.007204, I_frac_sat_L0 0.01663, I_absmean_L1 0.00507, I_frac_sat_L1 0.01339, i_drive_mean -0.05227, hidden_rate 0.04409
* torque_loss · e-prop: dW_L0 0.004665, dWrel_L0 0.0002929, dW_L2 0.006931, dWrel_L2 0.002492, td_absmean 0.01795, hidden_rate 0.04412
* torque_loss · R-STDP: dW_L0 0.6537, dWrel_L0 0.04111, dW_L2 0.01648, dWrel_L2 0.005942, hidden_rate 0.04439
* payload · ThreshAdapt: dth_absmean_L0 0.01885, dth_absmean_L1 0.007725, hidden_rate 0.04538
* payload · D30 gated: dth_absmean_L0 0.01332, dth_absmean_L1 0.005338, gate_closed_frac 0.1763, s_motor_end -0.0281, hidden_rate 0.04523
* payload · D34 integral: dth_absmean_L0 0.01314, dth_absmean_L1 0.005256, gate_closed_frac 0.1927, s_motor_end -0.02183, I_absmean_L0 0.00601, I_frac_sat_L0 0.00608, I_absmean_L1 0.004329, I_frac_sat_L1 0.005629, i_drive_mean -0.00777, hidden_rate 0.04525
* payload · e-prop: dW_L0 0.004886, dWrel_L0 0.0003069, dW_L2 0.007431, dWrel_L2 0.002674, td_absmean 0.02286, hidden_rate 0.04525
* payload · R-STDP: dW_L0 0.8168, dWrel_L0 0.05168, dW_L2 0.02177, dWrel_L2 0.008015, hidden_rate 0.04542
* terrain · ThreshAdapt: dth_absmean_L0 0.01832, dth_absmean_L1 0.007395, hidden_rate 0.04554
* terrain · D30 gated: dth_absmean_L0 0.01412, dth_absmean_L1 0.005677, gate_closed_frac 0.1589, s_motor_end -0.002811, hidden_rate 0.04552
* terrain · D34 integral: dth_absmean_L0 0.01374, dth_absmean_L1 0.005541, gate_closed_frac 0.1781, s_motor_end 0.003915, I_absmean_L0 0.005089, I_frac_sat_L0 0.003408, I_absmean_L1 0.003694, I_frac_sat_L1 0.00315, i_drive_mean 0.01714, hidden_rate 0.04542
* terrain · e-prop: dW_L0 0.006591, dWrel_L0 0.0004151, dW_L2 0.009299, dWrel_L2 0.00336, td_absmean 0.04479, hidden_rate 0.04546
* terrain · R-STDP: dW_L0 2.128, dWrel_L0 0.1324, dW_L2 0.05703, dWrel_L2 0.01991, hidden_rate 0.04573
