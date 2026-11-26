# P1 powered paired re-test: `mech_e1_merged`

60 units (trained network x evaluation seed), 30 episodes each, 7200 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 28.3% | 18.9% | [23.6%, 33.2%] |
| ThreshAdapt SNNv2 | 48.2% | 34.4% | [39.7%, 56.9%] |
| ThreshAdapt shufneuron SNNv2 | 31.2% | 21.6% | [25.9%, 36.7%] |
| ThreshAdapt epreset SNNv2 | 35.3% | 23.8% | [29.4%, 41.4%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +19.9 pts | [+12.3, +27.6] | 0.0000 | 0.0000 * | 0.0000 | 0.0002 | 0.9998 |
| ThreshAdapt shufneuron SNNv2 vs Frozen SNNv2 | +2.9 pts | [-0.1, +6.0] | 0.0697 | 0.0697 | 0.1294 | 0.4375 | 0.0911 |
| ThreshAdapt epreset SNNv2 vs Frozen SNNv2 | +7.0 pts | [+2.2, +12.3] | 0.0092 | 0.0183 * | 0.0266 | 0.0772 | 0.7778 |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 | ThreshAdapt shufneuron SNNv2 | ThreshAdapt epreset SNNv2 |
|---|---|---|---|---|
| 0 | 30.2% | 53.5% | 31.5% | 33.7% |
| 1 | 30.7% | 53.5% | 37.3% | 40.5% |
| 2 | 24.2% | 37.7% | 24.8% | 31.8% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 30.0% | 28.3% | -1.7 pts | - | - | - |
| ThreshAdapt SNNv2 | 45.7% | 51.5% | +5.8 pts | +7.5 pts | [+0.3, +15.0] | 0.0536 |
| ThreshAdapt shufneuron SNNv2 | 31.8% | 29.7% | -2.2 pts | -0.5 pts | [-6.7, +5.8] | 0.8761 |
| ThreshAdapt epreset SNNv2 | 38.3% | 35.3% | -3.0 pts | -1.3 pts | [-7.0, +4.2] | 0.6447 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.841 | [-1.130, -0.552] | 0.0000 |
| `C(controller)[T.ThreshAdapt SNNv2]` | +0.629 | [+0.233, +1.025] | 0.0019 |
| `C(controller)[T.ThreshAdapt shufneuron SNNv2]` | +0.175 | [-0.092, +0.443] | 0.1994 |
| `C(controller)[T.ThreshAdapt epreset SNNv2]` | +0.351 | [+0.070, +0.632] | 0.0143 |
| `epz` | -0.175 | [-0.487, +0.137] | 0.2725 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | +0.458 | [+0.044, +0.871] | 0.0302 |
| `C(controller)[T.ThreshAdapt shufneuron SNNv2]:epz` | -0.075 | [-0.473, +0.324] | 0.7132 |
| `C(controller)[T.ThreshAdapt epreset SNNv2]:epz` | -0.056 | [-0.396, +0.284] | 0.7468 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 28.3% | 29.9% | 13.3% | 2.0% | 26.5% |
| ThreshAdapt SNNv2 | 48.2% | 31.9% | 14.2% | 1.6% | 4.2% |
| ThreshAdapt shufneuron SNNv2 | 31.2% | 31.0% | 12.9% | 1.9% | 22.9% |
| ThreshAdapt epreset SNNv2 | 35.3% | 44.7% | 13.2% | 1.8% | 4.9% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 9.0 pts** (SD of paired differences 21.0 pts, n=60 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.