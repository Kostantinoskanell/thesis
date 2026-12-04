# P1 powered paired re-test: `lidar_yaw_merged`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 53.9% | 10.4% | [52.1%, 55.7%] |
| ThreshAdapt SNNv2 | 53.5% | 9.8% | [51.7%, 55.2%] |
| Frozen SNNv2@DR | 53.4% | 9.4% | [51.7%, 55.0%] |
| Frozen SNNv2@ceil | 67.6% | 9.7% | [65.8%, 69.3%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | -0.4 pts | [-1.8, +0.9] | 0.5241 | 0.8376 | 0.4365 | 0.7337 | 0.0000 (equivalent) |
| Frozen SNNv2@DR vs Frozen SNNv2 | -0.6 pts | [-1.9, +0.7] | 0.4188 | 0.8376 | 0.6985 | 0.6634 | 0.0000 (equivalent) |
| Frozen SNNv2@ceil vs Frozen SNNv2 | +13.6 pts | [+11.8, +15.5] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 | Frozen SNNv2@DR | Frozen SNNv2@ceil |
|---|---|---|---|---|
| 0 | 55.2% | 54.1% | 53.8% | 71.1% |
| 1 | 54.5% | 54.5% | 52.8% | 64.7% |
| 2 | 52.1% | 51.8% | 53.6% | 66.9% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 53.0% | 54.8% | +1.8 pts | - | - | - |
| ThreshAdapt SNNv2 | 53.3% | 55.2% | +2.0 pts | +0.2 pts | [-3.1, +3.4] | 0.9210 |
| Frozen SNNv2@DR | 51.2% | 54.2% | +3.0 pts | +1.2 pts | [-2.6, +5.0] | 0.5476 |
| Frozen SNNv2@ceil | 68.7% | 68.2% | -0.4 pts | -2.3 pts | [-6.0, +1.5] | 0.2411 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | +0.114 | [-0.031, +0.260] | 0.1221 |
| `C(controller)[T.ThreshAdapt SNNv2]` | -0.010 | [-0.118, +0.097] | 0.8547 |
| `C(controller)[T.Frozen SNNv2@DR]` | -0.045 | [-0.169, +0.079] | 0.4766 |
| `C(controller)[T.Frozen SNNv2@ceil]` | +0.638 | [+0.503, +0.773] | 0.0000 |
| `epz` | +0.085 | [-0.178, +0.349] | 0.5269 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | -0.016 | [-0.192, +0.161] | 0.8618 |
| `C(controller)[T.Frozen SNNv2@DR]:epz` | +0.045 | [-0.173, +0.263] | 0.6841 |
| `C(controller)[T.Frozen SNNv2@ceil]:epz` | -0.124 | [-0.340, +0.092] | 0.2615 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 53.9% | 27.6% | 17.8% | 0.7% | -0.0% |
| ThreshAdapt SNNv2 | 53.5% | 27.8% | 18.2% | 0.6% | -0.0% |
| Frozen SNNv2@DR | 53.4% | 28.4% | 17.6% | 0.6% | -0.0% |
| Frozen SNNv2@ceil | 67.6% | 14.7% | 17.2% | 0.5% | 0.1% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 2.5 pts** (SD of paired differences 8.5 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.