# P1 powered paired re-test: `sensor_0.2_pilot`

30 units (trained network x evaluation seed), 30 episodes each, 2700 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 73.7% | 8.6% | [70.7%, 76.7%] |
| e-prop SNNv2 | 73.2% | 8.8% | [70.1%, 76.3%] |
| e-prop SNNv2@matched | 59.2% | 9.1% | [55.9%, 62.3%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| e-prop SNNv2 vs Frozen SNNv2 | -0.4 pts | [-1.8, +0.9] | 0.5142 | 0.5142 | 0.6291 | 0.8436 | 0.0000 (equivalent) |
| e-prop SNNv2@matched vs Frozen SNNv2 | -14.4 pts | [-19.0, -10.1] | 0.0000 | 0.0000 * | 0.0000 | 0.0000 | 0.9999 |

## Per trained network

| net | Frozen SNNv2 | e-prop SNNv2 | e-prop SNNv2@matched |
|---|---|---|---|
| 0 | 74.7% | 74.0% | 56.0% |
| 1 | 73.0% | 73.0% | 64.0% |
| 2 | 73.3% | 72.7% | 57.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 74.3% | 68.3% | -6.0 pts | - | - | - |
| e-prop SNNv2 | 73.3% | 68.0% | -5.3 pts | +0.7 pts | [-4.3, +5.7] | 0.8012 |
| e-prop SNNv2@matched | 64.0% | 46.7% | -17.3 pts | -11.3 pts | [-18.3, -4.3] | 0.0042 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | +1.223 | [+0.943, +1.503] | 0.0000 |
| `C(controller)[T.e-prop SNNv2]` | -0.036 | [-0.248, +0.175] | 0.7368 |
| `C(controller)[T.e-prop SNNv2@matched]` | -0.311 | [-0.621, -0.000] | 0.0498 |
| `epz` | -0.381 | [-0.829, +0.067] | 0.0952 |
| `C(controller)[T.e-prop SNNv2]:epz` | +0.026 | [-0.319, +0.372] | 0.8822 |
| `C(controller)[T.e-prop SNNv2@matched]:epz` | -0.677 | [-1.171, -0.184] | 0.0071 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 73.7% | 8.1% | 17.1% | 1.1% | -0.0% |
| e-prop SNNv2 | 73.2% | 7.1% | 18.6% | 1.1% | -0.0% |
| e-prop SNNv2@matched | 59.2% | 19.1% | 20.6% | 0.8% | 0.3% |

**Minimum detectable paired effect at 80% power (alpha=0.0250): 4.8 pts** (SD of paired differences 8.1 pts, n=30 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.