# P1 powered paired re-test: `cmd_latency`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 49.4% | 10.0% | [47.6%, 51.1%] |
| R-STDP SNNv2 | 49.6% | 8.8% | [48.0%, 51.1%] |
| e-prop SNNv2 | 50.0% | 10.5% | [48.1%, 51.8%] |
| ThreshAdapt SNNv2 | 52.9% | 9.1% | [51.3%, 54.5%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| R-STDP SNNv2 vs Frozen SNNv2 | +0.2 pts | [-1.4, +1.8] | 0.8136 | 0.8136 | 0.9511 | 0.8732 | 0.0000 (equivalent) |
| e-prop SNNv2 vs Frozen SNNv2 | +0.6 pts | [-0.6, +1.8] | 0.3122 | 0.6244 | 0.2094 | 0.6438 | 0.0000 (equivalent) |
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +3.5 pts | [+1.9, +5.1] | 0.0000 | 0.0001 * | 0.0002 | 0.0045 | 0.0384 (equivalent) |

## Per trained network

| net | Frozen SNNv2 | R-STDP SNNv2 | e-prop SNNv2 | ThreshAdapt SNNv2 |
|---|---|---|---|---|
| 0 | 48.2% | 47.8% | 47.2% | 53.2% |
| 1 | 50.6% | 51.3% | 52.7% | 53.8% |
| 2 | 49.3% | 49.5% | 50.0% | 51.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 47.6% | 51.6% | +4.0 pts | - | - | - |
| R-STDP SNNv2 | 49.1% | 51.7% | +2.6 pts | -1.4 pts | [-5.4, +2.6] | 0.4903 |
| e-prop SNNv2 | 47.8% | 51.3% | +3.5 pts | -0.5 pts | [-3.7, +2.8] | 0.7644 |
| ThreshAdapt SNNv2 | 52.2% | 54.8% | +2.7 pts | -1.3 pts | [-4.9, +2.3] | 0.4757 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.141 | [-0.271, -0.011] | 0.0332 |
| `C(controller)[T.R-STDP SNNv2]` | +0.079 | [-0.044, +0.202] | 0.2061 |
| `C(controller)[T.e-prop SNNv2]` | +0.071 | [-0.029, +0.171] | 0.1666 |
| `C(controller)[T.ThreshAdapt SNNv2]` | +0.179 | [+0.074, +0.285] | 0.0009 |
| `epz` | +0.231 | [+0.013, +0.448] | 0.0374 |
| `C(controller)[T.R-STDP SNNv2]:epz` | -0.143 | [-0.347, +0.062] | 0.1712 |
| `C(controller)[T.e-prop SNNv2]:epz` | -0.092 | [-0.265, +0.080] | 0.2950 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | -0.076 | [-0.277, +0.125] | 0.4577 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 49.4% | 22.2% | 26.5% | 1.3% | 0.6% |
| R-STDP SNNv2 | 49.6% | 21.5% | 27.3% | 1.4% | 0.2% |
| e-prop SNNv2 | 50.0% | 21.9% | 26.2% | 1.4% | 0.5% |
| ThreshAdapt SNNv2 | 52.9% | 20.5% | 25.5% | 1.1% | -0.0% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 2.5 pts** (SD of paired differences 8.2 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.