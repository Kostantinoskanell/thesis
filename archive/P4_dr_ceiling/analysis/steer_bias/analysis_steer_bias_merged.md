# P1 powered paired re-test: `steer_bias_merged`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 46.4% | 10.2% | [44.6%, 48.2%] |
| ThreshAdapt SNNv2 | 21.3% | 11.0% | [19.3%, 23.2%] |
| Frozen SNNv2@ceil | 69.9% | 8.9% | [68.3%, 71.4%] |
| Frozen SNNv2@DR | 46.8% | 9.4% | [45.1%, 48.5%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | -25.1 pts | [-26.9, -23.3] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |
| Frozen SNNv2@ceil vs Frozen SNNv2 | +23.5 pts | [+21.5, +25.5] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |
| Frozen SNNv2@DR vs Frozen SNNv2 | +0.4 pts | [-1.4, +2.1] | 0.6879 | 0.6879 | 0.7218 | 0.7754 | 0.0000 (equivalent) |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 | Frozen SNNv2@ceil | Frozen SNNv2@DR |
|---|---|---|---|---|
| 0 | 48.0% | 27.1% | 69.2% | 46.6% |
| 1 | 40.9% | 9.8% | 69.6% | 48.3% |
| 2 | 50.2% | 26.9% | 70.8% | 45.4% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 45.8% | 49.1% | +3.2 pts | - | - | - |
| ThreshAdapt SNNv2 | 21.5% | 21.9% | +0.4 pts | -2.8 pts | [-7.0, +1.3] | 0.1848 |
| Frozen SNNv2@ceil | 70.5% | 72.0% | +1.5 pts | -1.8 pts | [-6.9, +3.7] | 0.5178 |
| Frozen SNNv2@DR | 44.2% | 50.7% | +6.5 pts | +3.2 pts | [-0.0, +6.5] | 0.0528 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.201 | [-0.338, -0.064] | 0.0041 |
| `C(controller)[T.ThreshAdapt SNNv2]` | -1.114 | [-1.281, -0.946] | 0.0000 |
| `C(controller)[T.Frozen SNNv2@ceil]` | +0.989 | [+0.822, +1.156] | 0.0000 |
| `C(controller)[T.Frozen SNNv2@DR]` | -0.065 | [-0.179, +0.049] | 0.2612 |
| `epz` | +0.112 | [-0.127, +0.351] | 0.3603 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | -0.100 | [-0.363, +0.163] | 0.4562 |
| `C(controller)[T.Frozen SNNv2@ceil]:epz` | -0.008 | [-0.296, +0.281] | 0.9587 |
| `C(controller)[T.Frozen SNNv2@DR]:epz` | +0.159 | [-0.017, +0.336] | 0.0773 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 46.4% | 26.9% | 25.6% | 1.0% | 0.1% |
| ThreshAdapt SNNv2 | 21.3% | 50.2% | 25.0% | 1.5% | 2.0% |
| Frozen SNNv2@ceil | 69.9% | 5.5% | 23.7% | 0.9% | 0.1% |
| Frozen SNNv2@DR | 46.8% | 27.6% | 24.6% | 0.9% | 0.2% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 3.1 pts** (SD of paired differences 10.4 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.