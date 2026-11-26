# P1 powered paired re-test: `steer_bias`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 47.0% | 9.3% | [45.3%, 48.7%] |
| R-STDP SNNv2 | 42.7% | 11.5% | [40.6%, 44.7%] |
| e-prop SNNv2 | 46.9% | 10.6% | [45.0%, 48.8%] |
| ThreshAdapt SNNv2 | 21.2% | 11.2% | [19.2%, 23.2%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| R-STDP SNNv2 vs Frozen SNNv2 | -4.3 pts | [-5.9, -2.9] | 0.0000 | 0.0000 * | 0.0000 | 0.0015 | 0.1883 |
| e-prop SNNv2 vs Frozen SNNv2 | -0.1 pts | [-1.2, +0.9] | 0.8786 | 0.8786 | 0.8166 | 0.9485 | 0.0000 (equivalent) |
| ThreshAdapt SNNv2 vs Frozen SNNv2 | -25.8 pts | [-27.4, -24.2] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |

## Per trained network

| net | Frozen SNNv2 | R-STDP SNNv2 | e-prop SNNv2 | ThreshAdapt SNNv2 |
|---|---|---|---|---|
| 0 | 49.7% | 46.8% | 49.2% | 27.5% |
| 1 | 40.5% | 33.6% | 39.8% | 8.8% |
| 2 | 50.9% | 47.8% | 51.8% | 27.3% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 45.8% | 50.4% | +4.7 pts | - | - | - |
| R-STDP SNNv2 | 42.4% | 43.5% | +1.1 pts | -3.6 pts | [-7.0, -0.2] | 0.0419 |
| e-prop SNNv2 | 45.3% | 50.7% | +5.4 pts | +0.7 pts | [-2.4, +3.9] | 0.6432 |
| ThreshAdapt SNNv2 | 20.2% | 22.4% | +2.2 pts | -2.5 pts | [-6.5, +1.5] | 0.2298 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.193 | [-0.334, -0.053] | 0.0070 |
| `C(controller)[T.R-STDP SNNv2]` | -0.090 | [-0.199, +0.020] | 0.1087 |
| `C(controller)[T.e-prop SNNv2]` | -0.052 | [-0.153, +0.048] | 0.3055 |
| `C(controller)[T.ThreshAdapt SNNv2]` | -1.174 | [-1.347, -1.002] | 0.0000 |
| `epz` | +0.149 | [-0.092, +0.390] | 0.2266 |
| `C(controller)[T.R-STDP SNNv2]:epz` | -0.171 | [-0.351, +0.009] | 0.0633 |
| `C(controller)[T.e-prop SNNv2]:epz` | +0.098 | [-0.073, +0.269] | 0.2624 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | -0.040 | [-0.302, +0.222] | 0.7634 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 47.0% | 26.2% | 25.8% | 0.8% | 0.2% |
| R-STDP SNNv2 | 42.7% | 30.5% | 25.4% | 1.1% | 0.3% |
| e-prop SNNv2 | 46.9% | 26.1% | 25.4% | 1.2% | 0.4% |
| ThreshAdapt SNNv2 | 21.2% | 50.4% | 25.2% | 1.3% | 1.9% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 2.3 pts** (SD of paired differences 7.8 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.