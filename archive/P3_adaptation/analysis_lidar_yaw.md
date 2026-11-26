# P1 powered paired re-test: `lidar_yaw`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 53.6% | 9.4% | [51.9%, 55.3%] |
| R-STDP SNNv2 | 55.1% | 9.3% | [53.4%, 56.8%] |
| e-prop SNNv2 | 54.6% | 10.2% | [52.8%, 56.4%] |
| ThreshAdapt SNNv2 | 54.0% | 10.4% | [52.2%, 55.8%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| R-STDP SNNv2 vs Frozen SNNv2 | +1.5 pts | [-0.0, +3.0] | 0.0638 | 0.1913 | 0.1310 | 0.2248 | 0.0000 (equivalent) |
| e-prop SNNv2 vs Frozen SNNv2 | +1.0 pts | [-0.1, +2.1] | 0.0905 | 0.1913 | 0.0970 | 0.4295 | 0.0000 (equivalent) |
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +0.4 pts | [-1.1, +2.0] | 0.6000 | 0.6000 | 0.4853 | 0.7450 | 0.0000 (equivalent) |

## Per trained network

| net | Frozen SNNv2 | R-STDP SNNv2 | e-prop SNNv2 | ThreshAdapt SNNv2 |
|---|---|---|---|---|
| 0 | 54.4% | 55.9% | 54.4% | 53.5% |
| 1 | 54.7% | 53.8% | 55.5% | 55.0% |
| 2 | 51.7% | 55.5% | 53.9% | 53.6% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 52.0% | 55.5% | +3.5 pts | - | - | - |
| R-STDP SNNv2 | 54.7% | 56.8% | +2.0 pts | -1.5 pts | [-4.7, +1.8] | 0.3797 |
| e-prop SNNv2 | 53.5% | 57.1% | +3.6 pts | +0.1 pts | [-2.7, +2.9] | 0.9526 |
| ThreshAdapt SNNv2 | 54.4% | 56.9% | +2.5 pts | -1.0 pts | [-3.8, +1.9] | 0.4978 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | +0.065 | [-0.064, +0.193] | 0.3253 |
| `C(controller)[T.R-STDP SNNv2]` | +0.103 | [-0.007, +0.212] | 0.0668 |
| `C(controller)[T.e-prop SNNv2]` | +0.052 | [-0.034, +0.137] | 0.2379 |
| `C(controller)[T.ThreshAdapt SNNv2]` | +0.034 | [-0.061, +0.130] | 0.4843 |
| `epz` | +0.160 | [-0.080, +0.401] | 0.1908 |
| `C(controller)[T.R-STDP SNNv2]:epz` | -0.087 | [-0.268, +0.094] | 0.3481 |
| `C(controller)[T.e-prop SNNv2]:epz` | -0.022 | [-0.164, +0.119] | 0.7551 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | -0.035 | [-0.192, +0.122] | 0.6650 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 53.6% | 28.3% | 17.6% | 0.5% | -0.0% |
| R-STDP SNNv2 | 55.1% | 26.7% | 17.5% | 0.7% | 0.0% |
| e-prop SNNv2 | 54.6% | 27.3% | 17.6% | 0.6% | -0.0% |
| ThreshAdapt SNNv2 | 54.0% | 27.6% | 17.6% | 0.7% | -0.0% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 2.4 pts** (SD of paired differences 7.9 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.