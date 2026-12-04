# P1 powered paired re-test: `none_merged`

60 units (trained network x evaluation seed), 30 episodes each, 5400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 81.7% | 6.5% | [80.1%, 83.3%] |
| ThreshAdapt SNNv2 | 81.4% | 6.4% | [79.7%, 83.0%] |
| Frozen SNNv2@DR | 80.0% | 6.8% | [78.3%, 81.7%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | -0.3 pts | [-1.8, +1.1] | 0.6585 | 0.6585 | 0.5137 | 0.7785 | 0.0000 (equivalent) |
| Frozen SNNv2@DR vs Frozen SNNv2 | -1.7 pts | [-3.5, -0.0] | 0.0562 | 0.1123 | 0.0605 | 0.1593 | 0.0002 (equivalent) |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 | Frozen SNNv2@DR |
|---|---|---|---|
| 0 | 82.7% | 82.5% | 80.3% |
| 1 | 80.5% | 81.3% | 79.3% |
| 2 | 82.0% | 80.3% | 80.3% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 83.0% | 83.0% | +0.0 pts | - | - | - |
| ThreshAdapt SNNv2 | 82.0% | 83.8% | +1.8 pts | +1.8 pts | [-1.8, +5.7] | 0.3620 |
| Frozen SNNv2@DR | 79.8% | 81.8% | +2.0 pts | +2.0 pts | [-2.0, +6.2] | 0.3501 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | +1.448 | [+1.222, +1.674] | 0.0000 |
| `C(controller)[T.ThreshAdapt SNNv2]` | -0.082 | [-0.262, +0.099] | 0.3752 |
| `C(controller)[T.Frozen SNNv2@DR]` | -0.175 | [-0.363, +0.014] | 0.0698 |
| `epz` | +0.100 | [-0.350, +0.550] | 0.6627 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | +0.121 | [-0.202, +0.444] | 0.4638 |
| `C(controller)[T.Frozen SNNv2@DR]:epz` | +0.129 | [-0.222, +0.480] | 0.4728 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 81.7% | 1.8% | 16.1% | 0.4% | 0.0% |
| ThreshAdapt SNNv2 | 81.4% | 2.1% | 16.1% | 0.4% | 0.0% |
| Frozen SNNv2@DR | 80.0% | 2.9% | 16.4% | 0.7% | 0.1% |

**Minimum detectable paired effect at 80% power (alpha=0.0250): 2.6 pts** (SD of paired differences 6.3 pts, n=60 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.