| checkpoint | T | mode | val acc (whole episodes) | votes / decision | all-zero votes | tied max | rate per spiking layer (L1 / L2 / vote-out) |
|---|---|---|---|---|---|---|---|
| snn_nomotion_seed0 | 20 | reset | 0.627 | 4.72 | 4.5% | 49.5% | 0.0484 / 0.0052 / 0.0037 |
| seq_T20_reset | 20 | reset | 0.634 | 1.13 | 14.5% | 36.0% | 0.0991 / 0.0282 / 0.0009 |
| seq_T10_reset | 10 | reset | 0.620 | 0.63 | 50.9% | 59.2% | 0.0714 / 0.0194 / 0.0010 |
| seq_T5_reset | 5 | reset | 0.614 | 1.11 | 23.2% | 47.6% | 0.0806 / 0.0304 / 0.0035 |
| seq_T20_reset_long | 20 | reset | 0.631 | 3.73 | 3.2% | 52.8% | 0.0743 / 0.0103 / 0.0029 |
| seq_T20_carry | 20 | carry | 0.602 | 0.63 | 61.9% | 63.7% | 0.1136 / 0.0161 / 0.0005 |
| seq_T10_carry | 10 | carry | 0.596 | 0.43 | 70.8% | 71.2% | 0.1424 / 0.0113 / 0.0007 |
| seq_T5_carry | 5 | carry | 0.579 | 0.19 | 83.5% | 83.5% | 0.1807 / 0.0076 / 0.0006 |
| seq_T20_carrymem | 20 | carry-mem | 0.650 | 5.75 | 1.0% | 39.0% | 0.0135 / 0.0093 / 0.0045 |
| seq_T10_carrymem | 10 | carry-mem | 0.659 | 0.98 | 18.3% | 30.9% | 0.0156 / 0.0080 / 0.0015 |
| seq_T5_carrymem | 5 | carry-mem | 0.611 | 0.87 | 47.1% | 51.6% | 0.0260 / 0.0066 / 0.0027 |
| seq_T20_reset_dm | 20 | reset/direct+membrane | 0.709 | nan | nan% | 0.0% | 0.0120 / 0.0069 |
| seq_T10_reset_dm | 10 | reset/direct+membrane | 0.709 | nan | nan% | 0.0% | 0.0270 / 0.0147 |
| seq_T5_reset_dm | 5 | reset/direct+membrane | 0.707 | nan | nan% | 0.3% | 0.0670 / 0.0352 |
| seq_T2_reset_dm | 2 | reset/direct+membrane | 0.700 | nan | nan% | 0.7% | 0.0988 / 0.1045 |
| seq_T1_reset_dm | 1 | reset/direct+membrane | 0.709 | nan | nan% | 0.6% | 0.1118 / 0.0927 |
| seq_T20_reset_dmtet | 20 | reset/direct+membrane | 0.708 | nan | nan% | 0.0% | 0.0169 / 0.0041 |
| seq_T20_carry_dm | 20 | carry/direct+membrane | 0.701 | nan | nan% | 0.0% | 0.0283 / 0.0055 |
| seq_T10_carry_dm | 10 | carry/direct+membrane | 0.697 | nan | nan% | 0.0% | 0.0376 / 0.0094 |
| seq_T5_carry_dm | 5 | carry/direct+membrane | 0.695 | nan | nan% | 0.0% | 0.0353 / 0.0101 |
| seq_T1_carry_dm | 1 | carry/direct+membrane | 0.681 | nan | nan% | 0.0% | 0.0989 / 0.0233 |
