# P1 powered paired re-test: `none_0`

60 units (trained network x evaluation seed), 30 episodes each, 3600 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNN | 49.6% | 8.6% | [47.5%, 51.8%] |
| e-prop SNN | 51.6% | 14.1% | [48.1%, 55.1%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| e-prop SNN vs Frozen SNN | +2.0 pts | [-0.9, +5.0] | 0.1993 | 0.1993 | 0.1192 | 0.3513 | 0.0281 (equivalent) |

## Per trained network

| net | Frozen SNN | e-prop SNN |
|---|---|---|
| 0 | 46.3% | 42.2% |
| 1 | 50.7% | 57.0% |
| 2 | 51.8% | 55.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNN | 48.5% | 53.0% | +4.5 pts | - | - | - |
| e-prop SNN | 52.5% | 50.3% | -2.2 pts | -6.7 pts | [-14.7, +1.2] | 0.1070 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.141 | [-0.342, +0.061] | 0.1706 |
| `C(controller)[T.e-prop SNN]` | +0.163 | [-0.052, +0.378] | 0.1373 |
| `epz` | +0.250 | [-0.065, +0.566] | 0.1203 |
| `C(controller)[T.e-prop SNN]:epz` | -0.166 | [-0.573, +0.241] | 0.4236 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNN | 49.6% | 3.0% | 35.2% | 3.2% | 9.0% |
| e-prop SNN | 51.6% | 8.8% | 30.8% | 2.5% | 6.3% |

**Minimum detectable paired effect at 80% power (alpha=0.0500): 4.4 pts** (SD of paired differences 11.9 pts, n=60 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.