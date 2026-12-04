# P1 powered paired re-test: `sensor_0.2_quant_all`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 74.0% | 9.2% | [72.3%, 75.6%] |
| FxP int8 SNNv2 | 73.6% | 8.9% | [72.0%, 75.2%] |
| FxP int6 SNNv2 | 73.4% | 8.7% | [71.8%, 74.9%] |
| FxP int4 SNNv2 | 63.7% | 10.6% | [61.9%, 65.6%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| FxP int8 SNNv2 vs Frozen SNNv2 | -0.4 pts | [-1.5, +0.7] | 0.4584 | 0.6182 | 0.3896 | 0.7215 | 0.0000 (equivalent) |
| FxP int6 SNNv2 vs Frozen SNNv2 | -0.6 pts | [-1.8, +0.6] | 0.3091 | 0.6182 | 0.3195 | 0.5979 | 0.0000 (equivalent) |
| FxP int4 SNNv2 vs Frozen SNNv2 | -10.3 pts | [-12.2, -8.4] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 1.0000 |

## Per trained network

| net | Frozen SNNv2 | FxP int8 SNNv2 | FxP int6 SNNv2 | FxP int4 SNNv2 |
|---|---|---|---|---|
| 0 | 74.1% | 74.9% | 73.7% | 56.6% |
| 1 | 74.5% | 73.2% | 74.9% | 69.1% |
| 2 | 73.4% | 72.7% | 71.6% | 65.5% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 73.6% | 72.1% | -1.5 pts | - | - | - |
| FxP int8 SNNv2 | 72.3% | 72.5% | +0.2 pts | +1.7 pts | [-1.3, +4.6] | 0.2756 |
| FxP int6 SNNv2 | 72.7% | 72.0% | -0.7 pts | +0.8 pts | [-2.1, +3.8] | 0.5886 |
| FxP int4 SNNv2 | 63.7% | 61.7% | -2.0 pts | -0.5 pts | [-4.4, +3.3] | 0.8014 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | +1.167 | [+1.015, +1.318] | 0.0000 |
| `C(controller)[T.FxP int8 SNNv2]` | -0.081 | [-0.187, +0.026] | 0.1366 |
| `C(controller)[T.FxP int6 SNNv2]` | -0.066 | [-0.182, +0.049] | 0.2582 |
| `C(controller)[T.FxP int4 SNNv2]` | -0.520 | [-0.679, -0.362] | 0.0000 |
| `epz` | -0.239 | [-0.463, -0.015] | 0.0364 |
| `C(controller)[T.FxP int8 SNNv2]:epz` | +0.117 | [-0.086, +0.320] | 0.2593 |
| `C(controller)[T.FxP int6 SNNv2]:epz` | +0.069 | [-0.144, +0.282] | 0.5275 |
| `C(controller)[T.FxP int4 SNNv2]:epz` | +0.074 | [-0.178, +0.325] | 0.5662 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 74.0% | 8.4% | 16.8% | 0.7% | 0.0% |
| FxP int8 SNNv2 | 73.6% | 8.5% | 17.2% | 0.6% | 0.1% |
| FxP int6 SNNv2 | 73.4% | 8.6% | 17.1% | 0.7% | 0.2% |
| FxP int4 SNNv2 | 63.7% | 14.5% | 20.8% | 1.0% | -0.0% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 2.3 pts** (SD of paired differences 7.8 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.