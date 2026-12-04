# P1 powered paired re-test: `sensor_0.2_quant`

30 units (trained network x evaluation seed), 30 episodes each, 3600 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 75.2% | 8.9% | [72.0%, 78.3%] |
| FxP int8 SNNv2 | 73.7% | 8.3% | [70.8%, 76.7%] |
| FxP int6 SNNv2 | 75.1% | 7.8% | [72.4%, 77.8%] |
| FxP int4 SNNv2 | 64.1% | 9.5% | [60.8%, 67.6%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| FxP int8 SNNv2 vs Frozen SNNv2 | -1.6 pts | [-3.7, +0.6] | 0.1695 | 0.3391 | 0.1451 | 0.4853 | 0.0020 (equivalent) |
| FxP int6 SNNv2 vs Frozen SNNv2 | -0.1 pts | [-2.3, +2.1] | 0.9249 | 0.9249 | 0.7614 | 0.9591 | 0.0001 (equivalent) |
| FxP int4 SNNv2 vs Frozen SNNv2 | -11.1 pts | [-15.0, -7.4] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 0.9977 |

## Per trained network

| net | Frozen SNNv2 | FxP int8 SNNv2 | FxP int6 SNNv2 | FxP int4 SNNv2 |
|---|---|---|---|---|
| 0 | 76.3% | 74.0% | 76.0% | 55.3% |
| 1 | 76.3% | 73.7% | 75.3% | 69.7% |
| 2 | 73.0% | 73.3% | 74.0% | 67.3% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 75.3% | 69.0% | -6.3 pts | - | - | - |
| FxP int8 SNNv2 | 72.3% | 68.0% | -4.3 pts | +2.0 pts | [-5.0, +8.7] | 0.5829 |
| FxP int6 SNNv2 | 73.7% | 72.7% | -1.0 pts | +5.3 pts | [-0.7, +11.3] | 0.1071 |
| FxP int4 SNNv2 | 61.3% | 62.7% | +1.3 pts | +7.7 pts | [+1.7, +14.0] | 0.0220 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | +1.328 | [+1.039, +1.618] | 0.0000 |
| `C(controller)[T.FxP int8 SNNv2]` | -0.179 | [-0.407, +0.049] | 0.1240 |
| `C(controller)[T.FxP int6 SNNv2]` | -0.243 | [-0.496, +0.010] | 0.0600 |
| `C(controller)[T.FxP int4 SNNv2]` | -0.804 | [-1.095, -0.513] | 0.0000 |
| `epz` | -0.427 | [-0.880, +0.026] | 0.0646 |
| `C(controller)[T.FxP int8 SNNv2]:epz` | +0.188 | [-0.306, +0.683] | 0.4555 |
| `C(controller)[T.FxP int6 SNNv2]:epz` | +0.466 | [-0.001, +0.933] | 0.0506 |
| `C(controller)[T.FxP int4 SNNv2]:epz` | +0.540 | [+0.116, +0.964] | 0.0125 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 75.2% | 6.2% | 17.1% | 1.3% | 0.1% |
| FxP int8 SNNv2 | 73.7% | 6.7% | 18.9% | 0.7% | 0.1% |
| FxP int6 SNNv2 | 75.1% | 6.7% | 17.3% | 0.7% | 0.2% |
| FxP int4 SNNv2 | 64.1% | 12.9% | 21.9% | 1.0% | 0.1% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 4.8 pts** (SD of paired differences 7.8 pts, n=30 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.