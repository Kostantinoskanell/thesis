# P1 powered paired re-test: `e1_merged`

60 units (trained network x evaluation seed), 30 episodes each, 9000 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 27.4% | 19.1% | [22.6%, 32.3%] |
| ThreshAdapt SNNv2 | 46.0% | 35.2% | [37.3%, 55.1%] |
| ThreshAdapt SNNv2@DR | 41.1% | 26.7% | [34.3%, 47.7%] |
| Frozen SNNv2@DR | 35.8% | 24.9% | [29.7%, 42.1%] |
| Frozen SNNv2@ceil | 77.8% | 25.1% | [71.5%, 83.8%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +18.6 pts | [+10.7, +26.6] | 0.0000 | 0.0001 * | 0.0007 | 0.0005 | 0.9992 |
| ThreshAdapt SNNv2@DR vs Frozen SNNv2 | +13.6 pts | [+5.6, +21.7] | 0.0017 | 0.0034 * | 0.0031 | 0.0017 | 0.9792 |
| Frozen SNNv2@DR vs Frozen SNNv2 | +8.3 pts | [+0.8, +16.1] | 0.0393 | 0.0393 * | 0.0601 | 0.0421 | 0.7988 |
| Frozen SNNv2@ceil vs Frozen SNNv2 | +50.4 pts | [+41.1, +59.7] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 | ThreshAdapt SNNv2@DR | Frozen SNNv2@DR | Frozen SNNv2@ceil |
|---|---|---|---|---|---|
| 0 | 29.2% | 50.0% | 42.5% | 40.5% | 82.0% |
| 1 | 29.3% | 53.2% | 34.8% | 33.8% | 73.8% |
| 2 | 23.8% | 34.8% | 45.8% | 33.0% | 77.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 29.0% | 27.8% | -1.2 pts | - | - | - |
| ThreshAdapt SNNv2 | 42.8% | 47.7% | +4.8 pts | +6.0 pts | [-2.3, +14.2] | 0.1584 |
| ThreshAdapt SNNv2@DR | 43.0% | 39.8% | -3.2 pts | -2.0 pts | [-11.0, +7.0] | 0.6654 |
| Frozen SNNv2@DR | 37.7% | 35.3% | -2.3 pts | -1.2 pts | [-7.5, +5.0] | 0.7196 |
| Frozen SNNv2@ceil | 78.8% | 77.7% | -1.2 pts | -0.0 pts | [-5.5, +5.5] | 1.0000 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.908 | [-1.201, -0.615] | 0.0000 |
| `C(controller)[T.ThreshAdapt SNNv2]` | +0.616 | [+0.209, +1.023] | 0.0030 |
| `C(controller)[T.ThreshAdapt SNNv2@DR]` | +0.635 | [+0.223, +1.048] | 0.0025 |
| `C(controller)[T.Frozen SNNv2@DR]` | +0.441 | [+0.028, +0.854] | 0.0365 |
| `C(controller)[T.Frozen SNNv2@ceil]` | +2.222 | [+1.638, +2.807] | 0.0000 |
| `epz` | -0.129 | [-0.495, +0.238] | 0.4920 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | +0.392 | [-0.112, +0.896] | 0.1273 |
| `C(controller)[T.ThreshAdapt SNNv2@DR]:epz` | -0.050 | [-0.648, +0.548] | 0.8706 |
| `C(controller)[T.Frozen SNNv2@DR]:epz` | -0.108 | [-0.550, +0.334] | 0.6307 |
| `C(controller)[T.Frozen SNNv2@ceil]:epz` | +0.013 | [-0.422, +0.448] | 0.9525 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 27.4% | 29.9% | 13.7% | 1.7% | 27.3% |
| ThreshAdapt SNNv2 | 46.0% | 34.7% | 13.4% | 1.4% | 4.6% |
| ThreshAdapt SNNv2@DR | 41.1% | 45.1% | 11.3% | 0.9% | 1.6% |
| Frozen SNNv2@DR | 35.8% | 37.1% | 11.3% | 1.6% | 14.3% |
| Frozen SNNv2@ceil | 77.8% | 4.8% | 12.4% | 1.8% | 3.1% |

**Minimum detectable paired effect at 80% power (alpha=0.0125): 14.5 pts** (SD of paired differences 32.8 pts, n=60 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.