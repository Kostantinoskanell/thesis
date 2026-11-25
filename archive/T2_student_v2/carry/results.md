| controller | n | success | collision | fall | hidden rate | Δ success vs SNN T=20 (paired, 95% CI) | Δ vs MLP r9 |
|---|---|---|---|---|---|---|---|
| MLP r9 + motion (mlp_r9_motion) | 150 | 81.3% | 18.0% | 0.0% | — | +27.3 pts [+18.7, +36.0] (n=150) | — |
| old SNN (A* teacher, M3) | 150 | 40.0% | 42.7% | 2.0% | 0.0157 | -14.0 pts [-24.0, -4.0] (n=150) | -41.3 pts [-50.0, -32.7] (n=150) |
| SNN T=20 reset + motion (snn_motion_seed0) | 150 | 51.3% | 46.7% | 0.0% | 0.0308 | -2.7 pts [-10.7, +5.3] (n=150) | -30.0 pts [-38.7, -21.3] (n=150) |
| SNN T=20 reset (snn_nomotion_seed0, old trainer) | 150 | 54.0% | 41.3% | 0.7% | 0.0278 | — | -27.3 pts [-36.0, -18.7] (n=150) |
| SNN T=20 carry (membrane + adaptation) | 75 | 13.3% | 86.7% | 0.0% | 0.0674 | -37.3 pts [-49.3, -25.3] (n=75) | -65.3 pts [-77.3, -53.3] (n=75) |
| SNN T=10 carry (membrane + adaptation) | 75 | 5.3% | 89.3% | 5.3% | 0.0806 | -45.3 pts [-57.3, -33.3] (n=75) | -73.3 pts [-84.0, -61.3] (n=75) |
| SNN T=5 carry (membrane + adaptation) | 75 | 0.0% | 100.0% | 0.0% | 0.1014 | -50.7 pts [-62.7, -38.7] (n=75) | -78.7 pts [-88.0, -69.3] (n=75) |
| SNN T=20 carry, direct input + membrane readout | 150 | 53.3% | 46.0% | 0.7% | 0.0174 | -0.7 pts [-11.3, +10.0] (n=150) | -28.0 pts [-36.7, -19.3] (n=150) |
| SNN T=10 carry, direct input + membrane readout | 150 | 48.7% | 47.3% | 2.0% | 0.0249 | -5.3 pts [-16.0, +5.3] (n=150) | -32.7 pts [-42.0, -23.3] (n=150) |
| SNN T=5 carry, direct input + membrane readout | 150 | 46.0% | 49.3% | 1.3% | 0.0236 | -8.0 pts [-18.7, +3.3] (n=150) | -35.3 pts [-44.0, -26.7] (n=150) |
| SNN T=1 carry, direct input + membrane readout | 150 | 35.3% | 61.3% | 0.7% | 0.0654 | -18.7 pts [-30.0, -7.3] (n=150) | -46.0 pts [-54.7, -37.3] (n=150) |
| SNN T=20 carry membrane only | 77 | 16.9% | 79.2% | 2.6% | 0.0124 | -33.8 pts [-46.8, -20.8] (n=77) | -62.3 pts [-72.7, -50.6] (n=77) |
| SNN T=10 carry membrane only | 150 | 52.0% | 48.0% | 0.0% | 0.0123 | -2.0 pts [-12.0, +8.0] (n=150) | -29.3 pts [-38.0, -20.7] (n=150) |
| SNN T=5 carry membrane only | 75 | 20.0% | 80.0% | 0.0% | 0.0163 | -30.7 pts [-44.0, -17.3] (n=75) | -58.7 pts [-69.3, -46.7] (n=75) |
| SNN T=20 reset | 150 | 48.0% | 50.7% | 0.7% | 0.0657 | -6.0 pts [-15.3, +3.3] (n=150) | -33.3 pts [-42.0, -24.7] (n=150) |
| SNN T=10 reset | 150 | 34.0% | 63.3% | 0.7% | 0.0471 | -20.0 pts [-28.7, -11.3] (n=150) | -47.3 pts [-56.7, -38.0] (n=150) |
| SNN T=5 reset | 150 | 38.7% | 57.3% | 0.0% | 0.0576 | -15.3 pts [-24.7, -6.0] (n=150) | -42.7 pts [-51.3, -34.0] (n=150) |
| SNN T=20 reset, direct input + membrane readout | 150 | 74.0% | 26.0% | 0.0% | 0.0087 | +20.0 pts [+10.0, +30.0] (n=150) | -7.3 pts [-14.7, +0.0] (n=150) |
| SNN T=20 reset, direct input + membrane readout (seed 1) | 150 | 76.0% | 23.3% | 0.7% | 0.0094 | +22.0 pts [+12.0, +32.0] (n=150) | -5.3 pts [-12.7, +2.0] (n=150) |
| SNN T=10 reset, direct input + membrane readout | 150 | 72.7% | 26.7% | 0.7% | 0.0201 | +18.7 pts [+8.7, +28.7] (n=150) | -8.7 pts [-15.3, -2.0] (n=150) |
| SNN T=5 reset, direct input + membrane readout | 150 | 65.3% | 34.0% | 0.7% | 0.0503 | +11.3 pts [+1.3, +22.0] (n=150) | -16.0 pts [-24.0, -8.7] (n=150) |
| SNN T=2 reset, direct input + membrane readout | 150 | 72.7% | 26.0% | 1.3% | 0.1015 | +18.7 pts [+8.7, +28.7] (n=150) | -8.7 pts [-16.0, -1.3] (n=150) |
| SNN T=1 reset, direct input + membrane readout | 150 | 78.7% | 20.7% | 0.7% | 0.1012 | +24.7 pts [+14.7, +34.0] (n=150) | -2.7 pts [-8.7, +3.3] (n=150) |
| SNN T=1 reset, direct input + membrane readout (seed 1) | 150 | 68.0% | 31.3% | 0.7% | 0.0910 | +14.0 pts [+4.0, +24.0] (n=150) | -13.3 pts [-21.3, -5.3] (n=150) |
| SNN T=20 reset, direct + membrane + TET | 150 | 66.7% | 33.3% | 0.0% | 0.0100 | +12.7 pts [+2.7, +22.7] (n=150) | -14.7 pts [-22.7, -7.3] (n=150) |
| SNN T=20 reset, old sampling, 30 ep | 150 | 34.0% | 62.7% | 0.7% | 0.0445 | -20.0 pts [-30.0, -10.0] (n=150) | -47.3 pts [-56.0, -38.0] (n=150) |

Success by fault family:

| controller | dropout | goal_drift | none | sensor_bias | sensor_range |
|---|---|---|---|---|---|
| MLP r9 + motion (mlp_r9_motion) | 76% (34) | 93% (28) | 85% (34) | 80% (35) | 68% (19) |
| old SNN (A* teacher, M3) | 32% (34) | 54% (28) | 47% (34) | 31% (35) | 37% (19) |
| SNN T=20 reset + motion (snn_motion_seed0) | 56% (34) | 71% (28) | 59% (34) | 29% (35) | 42% (19) |
| SNN T=20 reset (snn_nomotion_seed0, old trainer) | 65% (34) | 64% (28) | 53% (34) | 49% (35) | 32% (19) |
| SNN T=20 carry (membrane + adaptation) | 0% (13) | 33% (15) | 0% (17) | 23% (22) | 0% (8) |
| SNN T=10 carry (membrane + adaptation) | 0% (13) | 7% (15) | 0% (17) | 14% (22) | 0% (8) |
| SNN T=5 carry (membrane + adaptation) | 0% (13) | 0% (15) | 0% (17) | 0% (22) | 0% (8) |
| SNN T=20 carry, direct input + membrane readout | 53% (34) | 57% (28) | 47% (34) | 49% (35) | 68% (19) |
| SNN T=10 carry, direct input + membrane readout | 59% (34) | 43% (28) | 47% (34) | 40% (35) | 58% (19) |
| SNN T=5 carry, direct input + membrane readout | 29% (34) | 57% (28) | 53% (34) | 37% (35) | 63% (19) |
| SNN T=1 carry, direct input + membrane readout | 29% (34) | 43% (28) | 32% (34) | 37% (35) | 37% (19) |
| SNN T=20 carry membrane only | 23% (13) | 35% (17) | 18% (17) | 0% (22) | 12% (8) |
| SNN T=10 carry membrane only | 50% (34) | 61% (28) | 50% (34) | 49% (35) | 53% (19) |
| SNN T=5 carry membrane only | 15% (13) | 40% (15) | 6% (17) | 18% (22) | 25% (8) |
| SNN T=20 reset | 44% (34) | 64% (28) | 56% (34) | 31% (35) | 47% (19) |
| SNN T=10 reset | 35% (34) | 39% (28) | 32% (34) | 40% (35) | 16% (19) |
| SNN T=5 reset | 38% (34) | 43% (28) | 47% (34) | 43% (35) | 11% (19) |
| SNN T=20 reset, direct input + membrane readout | 76% (34) | 61% (28) | 82% (34) | 66% (35) | 89% (19) |
| SNN T=20 reset, direct input + membrane readout (seed 1) | 79% (34) | 68% (28) | 79% (34) | 77% (35) | 74% (19) |
| SNN T=10 reset, direct input + membrane readout | 76% (34) | 75% (28) | 71% (34) | 71% (35) | 68% (19) |
| SNN T=5 reset, direct input + membrane readout | 59% (34) | 50% (28) | 76% (34) | 77% (35) | 58% (19) |
| SNN T=2 reset, direct input + membrane readout | 68% (34) | 79% (28) | 79% (34) | 69% (35) | 68% (19) |
| SNN T=1 reset, direct input + membrane readout | 71% (34) | 82% (28) | 94% (34) | 71% (35) | 74% (19) |
| SNN T=1 reset, direct input + membrane readout (seed 1) | 71% (34) | 68% (28) | 65% (34) | 63% (35) | 79% (19) |
| SNN T=20 reset, direct + membrane + TET | 68% (34) | 61% (28) | 74% (34) | 63% (35) | 68% (19) |
| SNN T=20 reset, old sampling, 30 ep | 41% (34) | 39% (28) | 29% (34) | 37% (35) | 16% (19) |

Offline (held-out validation episodes; val majority-class accuracy = 0.577; the seed-1 run uses its own split):

| checkpoint | T | encoding / readout | carry | kept epoch | val (run mode) | val reset | val carried | final-epoch loss |
|---|---|---|---|---|---|---|---|---|
| seq_T20_carry | 20 | rate / vote | yes | 8/12 | 0.605 | 0.582 | 0.605 | 0.359 |
| seq_T10_carry | 10 | rate / vote | yes | 10/12 | 0.596 | 0.612 | 0.596 | 0.326 |
| seq_T5_carry | 5 | rate / vote | yes | 10/12 | 0.579 | 0.576 | 0.579 | 0.327 |
| seq_T20_carry_dm | 20 | direct / membrane | yes | 6/12 | 0.701 | 0.702 | 0.701 | 0.219 |
| seq_T10_carry_dm | 10 | direct / membrane | yes | 9/12 | 0.697 | 0.694 | 0.697 | 0.224 |
| seq_T5_carry_dm | 5 | direct / membrane | yes | 4/12 | 0.695 | 0.702 | 0.695 | 0.226 |
| seq_T1_carry_dm | 1 | direct / membrane | yes | 6/12 | 0.681 | 0.647 | 0.681 | 0.230 |
| seq_T20_carrymem | 20 | rate / vote | membrane only | 2/12 | 0.650 | 0.597 | 0.650 | 0.293 |
| seq_T10_carrymem | 10 | rate / vote | membrane only | 4/12 | 0.657 | 0.585 | 0.657 | 0.280 |
| seq_T5_carrymem | 5 | rate / vote | membrane only | 7/12 | 0.614 | 0.580 | 0.614 | 0.358 |
| seq_T20_reset | 20 | rate / vote | no | 4/12 | 0.632 | 0.632 | 0.579 | 0.279 |
| seq_T10_reset | 10 | rate / vote | no | 6/12 | 0.621 | 0.621 | 0.578 | 0.286 |
| seq_T5_reset | 5 | rate / vote | no | 7/12 | 0.612 | 0.612 | 0.580 | 0.279 |
| seq_T20_reset_dm | 20 | direct / membrane | no | 6/12 | 0.709 | 0.709 | 0.684 | 0.184 |
| seq_T20_reset_dm_seed1 | 20 | direct / membrane | no | 4/12 | 0.709 | 0.709 | 0.699 | 0.185 |
| seq_T10_reset_dm | 10 | direct / membrane | no | 4/12 | 0.709 | 0.709 | 0.678 | 0.184 |
| seq_T5_reset_dm | 5 | direct / membrane | no | 2/12 | 0.707 | 0.707 | 0.656 | 0.186 |
| seq_T2_reset_dm | 2 | direct / membrane | no | 4/12 | 0.700 | 0.700 | 0.641 | 0.188 |
| seq_T1_reset_dm | 1 | direct / membrane | no | 11/12 | 0.709 | 0.709 | 0.637 | 0.198 |
| seq_T1_reset_dm_seed1 | 1 | direct / membrane | no | 5/12 | 0.710 | 0.710 | 0.544 | 0.200 |
| seq_T20_reset_dmtet | 20 | direct / membrane + TET | no | 2/12 | 0.708 | 0.708 | 0.692 | 0.307 |
| seq_T20_reset_long | 20 | rate / vote | no | 4/30 | 0.628 | 0.628 | 0.578 | 0.325 |
| snn_nomotion_seed0 (old trainer) | 20 | rate / vote | no | 12/12 | 0.629 | 0.629 | — | 0.288 |
