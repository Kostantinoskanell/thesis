# S5 screening (pre-registered rule; screening units only)

units: scr_steer 24, scr_lat 24, scr_trap 12, scr_none 12; 20 episodes per unit

| arm | steer % | lat % | trap % | none % | steer Δ vs F | lat Δ vs G | trap Δ vs G | none Δ vs F | admissible |
|---|---|---|---|---|---|---|---|---|---|
| Frozen SNNv2 | 53.1 | 51.2 | 46.7 | 80.4 | — | — | — | — | — |
| ThreshAdapt gated SNNv2 | 49.2 | 52.1 | 51.7 | 84.6 | — | — | — | — | — |
| ThreshIntegral SNNv2@imax4 | 60.6 | 48.5 | 62.5 | 79.2 | +7.5 | -3.5 | +10.8 | -1.2 | yes |
| ThreshIntegral SNNv2@imax3 | 58.3 | 43.8 | 57.1 | 77.1 | +5.2 | -8.3 | +5.4 | -3.3 | no |
| ThreshIntegral SNNv2@imax2 | 45.6 | 48.3 | 53.3 | 77.9 | -7.5 | -3.8 | +1.7 | -2.5 | yes |
| ThreshIntegral SNNv2@imax1 | 42.7 | 44.8 | 52.1 | 78.3 | -10.4 | -7.3 | +0.4 | -2.1 | no |

gated steer Δ vs Frozen: -4.0

**Choice: imax4** (i_max 0.0625), flags: none; integral_choice.json sha256 `6b3f11d3b5709b25f966e535d932559c60cea1216057d326f619638831b4c224`
