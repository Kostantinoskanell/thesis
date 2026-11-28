# P1 powered paired re-test: `cmd_latency_merged`

120 units (trained network x evaluation seed), 30 episodes each, 18000 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 49.7% | 9.7% | [48.1%, 51.5%] |
| ThreshAdapt SNNv2 | 53.3% | 9.4% | [51.6%, 55.0%] |
| Frozen SNNv2@DR | 51.2% | 8.6% | [49.6%, 52.7%] |
| ThreshAdapt SNNv2@DR | 53.0% | 9.1% | [51.4%, 54.6%] |
| Frozen SNNv2@ceil | 56.9% | 8.9% | [55.3%, 58.5%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +3.6 pts | [+2.1, +5.1] | 0.0000 | 0.0000 * | 0.0000 | 0.0040 | 0.0317 (equivalent) |
| Frozen SNNv2@DR vs Frozen SNNv2 | +1.4 pts | [-0.1, +3.0] | 0.0761 | 0.0761 | 0.0570 | 0.2330 | 0.0000 (equivalent) |
| ThreshAdapt SNNv2@DR vs Frozen SNNv2 | +3.2 pts | [+1.6, +4.9] | 0.0001 | 0.0003 * | 0.0002 | 0.0079 | 0.0184 (equivalent) |
| Frozen SNNv2@ceil vs Frozen SNNv2 | +7.2 pts | [+5.6, +8.8] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 0.9956 |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 | Frozen SNNv2@DR | ThreshAdapt SNNv2@DR | Frozen SNNv2@ceil |
|---|---|---|---|---|---|
| 0 | 48.4% | 52.0% | 51.5% | 53.7% | 57.8% |
| 1 | 50.7% | 55.0% | 52.9% | 53.3% | 57.2% |
| 2 | 50.2% | 53.0% | 49.1% | 52.0% | 55.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 48.3% | 51.5% | +3.2 pts | - | - | - |
| ThreshAdapt SNNv2 | 52.7% | 55.2% | +2.6 pts | -0.6 pts | [-4.2, +3.0] | 0.7535 |
| Frozen SNNv2@DR | 51.5% | 51.7% | +0.2 pts | -2.9 pts | [-6.8, +1.0] | 0.1500 |
| ThreshAdapt SNNv2@DR | 51.9% | 53.4% | +1.5 pts | -1.7 pts | [-5.9, +2.6] | 0.4329 |
| Frozen SNNv2@ceil | 56.6% | 57.2% | +0.7 pts | -2.5 pts | [-5.9, +0.9] | 0.1610 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.096 | [-0.228, +0.035] | 0.1501 |
| `C(controller)[T.ThreshAdapt SNNv2]` | +0.146 | [+0.024, +0.268] | 0.0192 |
| `C(controller)[T.Frozen SNNv2@DR]` | +0.167 | [+0.041, +0.294] | 0.0094 |
| `C(controller)[T.ThreshAdapt SNNv2@DR]` | +0.205 | [+0.075, +0.335] | 0.0020 |
| `C(controller)[T.Frozen SNNv2@ceil]` | +0.346 | [+0.232, +0.459] | 0.0000 |
| `epz` | +0.173 | [-0.052, +0.398] | 0.1320 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | -0.004 | [-0.198, +0.189] | 0.9660 |
| `C(controller)[T.Frozen SNNv2@DR]:epz` | -0.221 | [-0.432, -0.011] | 0.0393 |
| `C(controller)[T.ThreshAdapt SNNv2@DR]:epz` | -0.150 | [-0.371, +0.072] | 0.1846 |
| `C(controller)[T.Frozen SNNv2@ceil]:epz` | -0.114 | [-0.302, +0.074] | 0.2341 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 49.8% | 21.9% | 26.5% | 1.5% | 0.3% |
| ThreshAdapt SNNv2 | 53.3% | 20.2% | 25.3% | 1.2% | 0.0% |
| Frozen SNNv2@DR | 51.2% | 23.2% | 24.4% | 1.1% | 0.1% |
| ThreshAdapt SNNv2@DR | 53.0% | 22.3% | 23.9% | 0.8% | -0.0% |
| Frozen SNNv2@ceil | 56.9% | 18.4% | 23.8% | 0.9% | -0.0% |

**Minimum detectable paired effect at 80% power (alpha=0.0125): 2.7 pts** (SD of paired differences 8.7 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.