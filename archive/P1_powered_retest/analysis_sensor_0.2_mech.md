# P1 powered paired re-test: `sensor_0.2_mech`

120 units (trained network x evaluation seed), 30 episodes each, 18000 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNN | 17.5% | 8.1% | [16.1%, 19.0%] |
| R-STDP SNN | 18.0% | 7.4% | [16.8%, 19.4%] |
| e-prop SNN | 27.6% | 8.1% | [26.2%, 29.1%] |
| e-prop shufTD SNN | 17.7% | 7.4% | [16.4%, 19.0%] |
| e-prop epreset SNN | 24.0% | 8.7% | [22.4%, 25.6%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| R-STDP SNN vs Frozen SNN | +0.5 pts | [-1.0, +2.0] | 0.5081 | 1.0000 | 0.4156 | 0.6168 | 0.0000 (equivalent) |
| e-prop SNN vs Frozen SNN | +10.1 pts | [+8.3, +11.8] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |
| e-prop shufTD SNN vs Frozen SNN | +0.2 pts | [-1.2, +1.5] | 0.8139 | 1.0000 | 0.8614 | 0.8681 | 0.0000 (equivalent) |
| e-prop epreset SNN vs Frozen SNN | +6.4 pts | [+5.2, +7.7] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 0.9847 |
| e-prop SNN vs R-STDP SNN | +9.6 pts | [+7.8, +11.5] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |

## Per trained network

| net | Frozen SNN | R-STDP SNN | e-prop SNN | e-prop shufTD SNN | e-prop epreset SNN |
|---|---|---|---|---|---|
| 0 | 20.4% | 20.4% | 28.3% | 19.8% | 27.3% |
| 1 | 13.7% | 15.4% | 26.9% | 15.9% | 20.9% |
| 2 | 18.5% | 18.2% | 27.7% | 17.4% | 23.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNN | 19.0% | 16.7% | -2.3 pts | - | - | - |
| R-STDP SNN | 18.0% | 18.4% | +0.4 pts | +2.7 pts | [-0.5, +5.9] | 0.0927 |
| e-prop SNN | 27.4% | 28.6% | +1.2 pts | +3.5 pts | [-0.8, +7.6] | 0.1107 |
| e-prop shufTD SNN | 18.4% | 16.8% | -1.6 pts | +0.7 pts | [-2.8, +4.1] | 0.6715 |
| e-prop epreset SNN | 25.9% | 22.2% | -3.8 pts | -1.4 pts | [-4.8, +1.8] | 0.4028 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -1.439 | [-1.617, -1.260] | 0.0000 |
| `C(controller)[T.R-STDP SNN]` | -0.120 | [-0.292, +0.053] | 0.1729 |
| `C(controller)[T.e-prop SNN]` | +0.419 | [+0.229, +0.608] | 0.0000 |
| `C(controller)[T.e-prop shufTD SNN]` | -0.017 | [-0.203, +0.170] | 0.8599 |
| `C(controller)[T.e-prop epreset SNN]` | +0.407 | [+0.261, +0.554] | 0.0000 |
| `epz` | -0.223 | [-0.536, +0.090] | 0.1621 |
| `C(controller)[T.R-STDP SNN]:epz` | +0.311 | [+0.015, +0.607] | 0.0397 |
| `C(controller)[T.e-prop SNN]:epz` | +0.338 | [-0.004, +0.680] | 0.0531 |
| `C(controller)[T.e-prop shufTD SNN]:epz` | +0.058 | [-0.263, +0.379] | 0.7239 |
| `C(controller)[T.e-prop epreset SNN]:epz` | -0.025 | [-0.300, +0.249] | 0.8563 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNN | 17.5% | 17.6% | 40.6% | 4.9% | 19.4% |
| R-STDP SNN | 18.0% | 17.8% | 40.5% | 5.0% | 18.7% |
| e-prop SNN | 27.6% | 20.5% | 36.0% | 3.9% | 12.0% |
| e-prop shufTD SNN | 17.7% | 17.3% | 41.4% | 5.1% | 18.4% |
| e-prop epreset SNN | 24.0% | 17.8% | 37.2% | 5.0% | 16.1% |

**Minimum detectable paired effect at 80% power (alpha=0.0100): 2.7 pts** (SD of paired differences 8.7 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.