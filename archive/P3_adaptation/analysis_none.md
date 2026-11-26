# P1 powered paired re-test: `none`

60 units (trained network x evaluation seed), 30 episodes each, 3600 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 80.4% | 6.9% | [78.7%, 82.2%] |
| ThreshAdapt SNNv2 | 81.9% | 7.1% | [80.1%, 83.7%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +1.5 pts | [-0.2, +3.2] | 0.0806 | 0.0806 | 0.0880 | 0.2452 | 0.0001 (equivalent) |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 |
|---|---|---|
| 0 | 79.7% | 83.2% |
| 1 | 79.8% | 81.7% |
| 2 | 81.8% | 81.0% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 81.2% | 82.5% | +1.3 pts | - | - | - |
| ThreshAdapt SNNv2 | 81.3% | 85.2% | +3.8 pts | +2.5 pts | [-1.2, +6.3] | 0.2059 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | +1.311 | [+1.110, +1.511] | 0.0000 |
| `C(controller)[T.ThreshAdapt SNNv2]` | -0.011 | [-0.208, +0.186] | 0.9119 |
| `epz` | +0.209 | [-0.204, +0.622] | 0.3206 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | +0.227 | [-0.125, +0.579] | 0.2058 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 80.4% | 1.7% | 17.6% | 0.3% | -0.1% |
| ThreshAdapt SNNv2 | 81.9% | 1.8% | 15.6% | 0.6% | 0.0% |

**Minimum detectable paired effect at 80% power (alpha=0.0500): 2.4 pts** (SD of paired differences 6.5 pts, n=60 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.