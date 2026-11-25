# P1 powered paired re-test: `sensor_0.2_M13DR`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNN | 17.5% | 8.1% | [16.1%, 19.0%] |
| DR SNN | 19.5% | 9.4% | [17.8%, 21.1%] |
| SNN T10 | 10.9% | 6.0% | [9.9%, 12.0%] |
| SNN T5 | 4.0% | 4.2% | [3.2%, 4.7%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| DR SNN vs Frozen SNN | +2.0 pts | [-0.1, +4.1] | 0.0644 | 0.0644 | 0.0866 | 0.0822 | 0.0025 (equivalent) |
| SNN T10 vs Frozen SNN | -6.6 pts | [-8.1, -5.1] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 0.9792 |
| SNN T5 vs Frozen SNN | -13.6 pts | [-14.8, -12.3] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |

## Per trained network

| net | Frozen SNN | DR SNN | SNN T10 | SNN T5 |
|---|---|---|---|---|
| 0 | 20.4% | 11.7% | 10.4% | 7.1% |
| 1 | 13.7% | 25.2% | 11.2% | 1.8% |
| 2 | 18.5% | 21.7% | 11.2% | 3.1% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNN | 19.0% | 16.7% | -2.3 pts | - | - | - |
| DR SNN | 20.2% | 18.6% | -1.7 pts | +0.7 pts | [-2.8, +4.2] | 0.7102 |
| SNN T10 | 11.6% | 11.2% | -0.3 pts | +2.0 pts | [-1.8, +5.8] | 0.2982 |
| SNN T5 | 4.1% | 4.1% | +0.0 pts | +2.3 pts | [-1.0, +5.6] | 0.1677 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -1.439 | [-1.617, -1.260] | 0.0000 |
| `C(controller)[T.DR SNN]` | +0.080 | [-0.133, +0.292] | 0.4628 |
| `C(controller)[T.SNN T10]` | -0.620 | [-0.872, -0.369] | 0.0000 |
| `C(controller)[T.SNN T5]` | -1.736 | [-2.093, -1.379] | 0.0000 |
| `epz` | -0.223 | [-0.536, +0.090] | 0.1621 |
| `C(controller)[T.DR SNN]:epz` | +0.104 | [-0.220, +0.429] | 0.5285 |
| `C(controller)[T.SNN T10]:epz` | +0.148 | [-0.317, +0.612] | 0.5325 |
| `C(controller)[T.SNN T5]:epz` | +0.202 | [-0.420, +0.824] | 0.5248 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNN | 17.5% | 17.6% | 40.6% | 4.9% | 19.4% |
| DR SNN | 19.5% | 26.3% | 34.8% | 5.8% | 13.7% |
| SNN T10 | 10.9% | 10.0% | 48.2% | 5.0% | 25.8% |
| SNN T5 | 4.0% | 14.2% | 48.7% | 5.6% | 27.5% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 2.7 pts** (SD of paired differences 9.0 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.