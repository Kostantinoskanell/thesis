# P1 powered paired re-test: `e1`

60 units (trained network x evaluation seed), 30 episodes each, 7200 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 28.3% | 18.9% | [23.6%, 33.2%] |
| R-STDP SNNv2 | 32.2% | 20.8% | [27.0%, 37.5%] |
| e-prop SNNv2 | 30.4% | 20.8% | [25.4%, 35.8%] |
| ThreshAdapt SNNv2 | 48.2% | 34.4% | [39.6%, 56.7%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| R-STDP SNNv2 vs Frozen SNNv2 | +3.8 pts | [-0.1, +7.4] | 0.0487 | 0.0946 | 0.0160 | 0.2931 | 0.2713 |
| e-prop SNNv2 vs Frozen SNNv2 | +2.1 pts | [+0.2, +4.2] | 0.0473 | 0.0946 | 0.0738 | 0.5621 | 0.0037 (equivalent) |
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +19.9 pts | [+12.3, +27.7] | 0.0000 | 0.0000 * | 0.0000 | 0.0002 | 0.9998 |

## Per trained network

| net | Frozen SNNv2 | R-STDP SNNv2 | e-prop SNNv2 | ThreshAdapt SNNv2 |
|---|---|---|---|---|
| 0 | 30.2% | 29.7% | 31.0% | 53.5% |
| 1 | 30.7% | 37.7% | 36.2% | 53.5% |
| 2 | 24.2% | 29.2% | 24.2% | 37.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 30.0% | 28.3% | -1.7 pts | - | - | - |
| R-STDP SNNv2 | 32.7% | 31.3% | -1.3 pts | +0.3 pts | [-5.7, +6.7] | 0.9169 |
| e-prop SNNv2 | 31.3% | 29.2% | -2.2 pts | -0.5 pts | [-5.3, +4.2] | 0.8345 |
| ThreshAdapt SNNv2 | 45.7% | 51.5% | +5.8 pts | +7.5 pts | [+0.3, +15.0] | 0.0536 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.841 | [-1.130, -0.552] | 0.0000 |
| `C(controller)[T.R-STDP SNNv2]` | +0.180 | [-0.111, +0.471] | 0.2250 |
| `C(controller)[T.e-prop SNNv2]` | +0.102 | [-0.075, +0.279] | 0.2579 |
| `C(controller)[T.ThreshAdapt SNNv2]` | +0.628 | [+0.232, +1.024] | 0.0019 |
| `epz` | -0.175 | [-0.487, +0.137] | 0.2724 |
| `C(controller)[T.R-STDP SNNv2]:epz` | +0.004 | [-0.399, +0.406] | 0.9854 |
| `C(controller)[T.e-prop SNNv2]:epz` | -0.001 | [-0.295, +0.293] | 0.9950 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | +0.458 | [+0.044, +0.871] | 0.0302 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 28.3% | 29.9% | 13.3% | 2.0% | 26.5% |
| R-STDP SNNv2 | 32.2% | 33.2% | 12.3% | 2.0% | 20.3% |
| e-prop SNNv2 | 30.4% | 30.1% | 12.9% | 1.7% | 24.8% |
| ThreshAdapt SNNv2 | 48.2% | 31.9% | 14.2% | 1.6% | 4.2% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 7.7 pts** (SD of paired differences 17.9 pts, n=60 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.