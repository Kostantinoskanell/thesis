# P1 powered paired re-test: `mech_cmd_latency_merged`

120 units (trained network x evaluation seed), 30 episodes each, 14400 episodes total. Networks: [np.int64(0), np.int64(1), np.int64(2)].

## Success rate (unit means)

| controller | mean | SD across units | 95% CI (bootstrap) |
|---|---|---|---|
| Frozen SNNv2 | 49.4% | 10.0% | [47.6%, 51.1%] |
| ThreshAdapt SNNv2 | 52.9% | 9.1% | [51.2%, 54.5%] |
| ThreshAdapt epreset SNNv2 | 53.6% | 8.9% | [52.1%, 55.2%] |
| ThreshAdapt shufneuron SNNv2 | 50.2% | 8.8% | [48.7%, 51.8%] |

## Paired comparisons (Holm across the rows of this table)

| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |
|---|---|---|---|---|---|---|---|
| ThreshAdapt SNNv2 vs Frozen SNNv2 | +3.5 pts | [+1.9, +5.2] | 0.0000 | 0.0001 * | 0.0002 | 0.0045 | 0.0384 (equivalent) |
| ThreshAdapt epreset SNNv2 vs Frozen SNNv2 | +4.2 pts | [+2.8, +5.7] | 0.0000 | 0.0000 * | 0.0000 | 0.0006 | 0.1487 |
| ThreshAdapt shufneuron SNNv2 vs Frozen SNNv2 | +0.9 pts | [-0.4, +2.2] | 0.1820 | 0.1820 | 0.3523 | 0.4651 | 0.0000 (equivalent) |

## Per trained network

| net | Frozen SNNv2 | ThreshAdapt SNNv2 | ThreshAdapt epreset SNNv2 | ThreshAdapt shufneuron SNNv2 |
|---|---|---|---|---|
| 0 | 48.2% | 53.2% | 53.8% | 47.9% |
| 1 | 50.6% | 53.8% | 53.4% | 52.1% |
| 2 | 49.3% | 51.7% | 53.6% | 50.7% |

## Learning over the adaptation block

Gain = success(last 10 eps) - success(first 10 eps). The frozen controller cannot learn, so its gain measures map difficulty; the plastic controllers' learning is their gain MINUS the frozen gain (difference-in-differences, paired).

| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |
|---|---|---|---|---|---|---|
| Frozen SNNv2 | 47.6% | 51.6% | +4.0 pts | - | - | - |
| ThreshAdapt SNNv2 | 52.2% | 54.8% | +2.7 pts | -1.3 pts | [-5.0, +2.4] | 0.4757 |
| ThreshAdapt epreset SNNv2 | 53.0% | 55.4% | +2.4 pts | -1.6 pts | [-4.7, +1.6] | 0.3260 |
| ThreshAdapt shufneuron SNNv2 | 48.7% | 52.1% | +3.4 pts | -0.6 pts | [-4.1, +2.9] | 0.7454 |

## GEE logistic model: reached ~ controller x episode (exchangeable within unit)

Interaction terms = change in the log-odds slope over the block relative to the frozen SNN (positive = learns).

| term | coef | 95% CI | p |
|---|---|---|---|
| `Intercept` | -0.141 | [-0.271, -0.011] | 0.0332 |
| `C(controller)[T.ThreshAdapt SNNv2]` | +0.179 | [+0.074, +0.285] | 0.0009 |
| `C(controller)[T.ThreshAdapt epreset SNNv2]` | +0.213 | [+0.110, +0.316] | 0.0001 |
| `C(controller)[T.ThreshAdapt shufneuron SNNv2]` | +0.057 | [-0.040, +0.153] | 0.2503 |
| `epz` | +0.231 | [+0.013, +0.448] | 0.0374 |
| `C(controller)[T.ThreshAdapt SNNv2]:epz` | -0.076 | [-0.277, +0.125] | 0.4577 |
| `C(controller)[T.ThreshAdapt epreset SNNv2]:epz` | -0.085 | [-0.254, +0.084] | 0.3250 |
| `C(controller)[T.ThreshAdapt shufneuron SNNv2]:epz` | -0.042 | [-0.223, +0.138] | 0.6465 |

## Failure composition (share of all episodes)

| controller | reached | static collision | dynamic collision | fell | timeout |
|---|---|---|---|---|---|
| Frozen SNNv2 | 49.4% | 22.2% | 26.5% | 1.3% | 0.6% |
| ThreshAdapt SNNv2 | 52.9% | 20.5% | 25.5% | 1.1% | -0.0% |
| ThreshAdapt epreset SNNv2 | 53.6% | 20.9% | 24.5% | 1.0% | -0.0% |
| ThreshAdapt shufneuron SNNv2 | 50.2% | 21.9% | 26.1% | 1.4% | 0.3% |

**Minimum detectable paired effect at 80% power (alpha=0.0167): 2.4 pts** (SD of paired differences 8.0 pts, n=120 units). The old design (10 seeds, unpaired) could detect ~13-20 pts.