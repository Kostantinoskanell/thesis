# P1 powered paired re-test: `sensor_bias_3`

60 units (trained network x evaluation seed), 30 episodes each, 5400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNN | 16.3% | 6.1% | [14.7%, 17.8%] |
| R-STDP SNN | 16.1% | 6.4% | [14.5%, 17.7%] |
| e-prop SNN | 13.4% | 6.3% | [11.9%, 15.0%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| R-STDP SNN vs Frozen SNN | -0.2 pts | [-2.2, +1.9] | 0.8754 | 0.8754 | 0.9408 | 0.8841 | 0.0000 (equivalent) |
| e-prop SNN vs Frozen SNN | -2.8 pts | [-5.1, -0.6] | 0.0177 | 0.0532 | 0.0174 | 0.0139 | 0.0335 (equivalent) |
| e-prop SNN vs R-STDP SNN | -2.7 pts | [-4.8, -0.4] | 0.0227 | 0.0532 | 0.0169 | 0.0232 | 0.0225 (equivalent) |

## Per trained network

| net | Frozen SNN | R-STDP SNN | e-prop SNN |
|---|---|---|---|
| 0 | 19.3% | 17.3% | 12.7% |
| 1 | 15.3% | 16.0% | 12.0% |
| 2 | 14.2% | 15.0% | 15.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNN | 15.3% | 15.7% | +0.3 pts | - | - | - |
| R-STDP SNN | 15.5% | 16.3% | +0.8 pts | +0.5 pts | [-3.8, +4.7] | 0.8218 |
| e-prop SNN | 13.7% | 13.0% | -0.7 pts | -1.0 pts | [-7.2, +4.8] | 0.7500 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -1.672 | [-1.917, -1.428] | 0.0000 |
| `C(controller)[T.R-STDP SNN]` | -0.092 | [-0.348, +0.165] | 0.4846 |
| `C(controller)[T.e-prop SNN]` | -0.157 | [-0.531, +0.217] | 0.4107 |
| `epz` | +0.069 | [-0.362, +0.499] | 0.7547 |
| `C(controller)[T.R-STDP SNN]:epz` | +0.156 | [-0.266, +0.577] | 0.4684 |
| `C(controller)[T.e-prop SNN]:epz` | -0.135 | [-0.787, +0.517] | 0.6845 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNN | 16.3% | 48.5% | 28.6% | 3.0% | 3.6% |
| R-STDP SNN | 16.1% | 48.6% | 27.6% | 3.1% | 4.6% |
| e-prop SNN | 13.4% | 50.8% | 27.3% | 3.4% | 5.1% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 3.7 pts** (SD of paired differences 8.7 pts, n=60 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.