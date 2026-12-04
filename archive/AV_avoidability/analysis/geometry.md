# AV geometric avoidability of Frozen SNN v2 moving collisions (scripted VO test)

Sample: every Frozen SNN v2 moving collision in net 0 x seeds 53000-53009 (E4 evaluation units, replay bit-identical), all 4 conditions; 465 collisions. Survive until t_imp + 1.0 s.

Calibration: model (two-circle) clearance of the logged pose at the impact decision: median -0.101 m, p10-p90 [-0.12, -0.057]; sensitivity margin 0.000 m.

| condition | n | lead | unavoidable, unicycle (4 actions) | same, margin | unavoidable, holonomic (optimistic) |
|---|---|---|---|---|---|
| none | 47 | 0.5 s | 91.5 [80.1, 96.6] | 91.5 [80.1, 96.6] | 76.6 [62.8, 86.4] |
| none | 47 | 1.0 s | 68.1 [53.8, 79.6] | 68.1 [53.8, 79.6] | 25.5 [15.3, 39.5] |
| none | 46 | 1.5 s | 23.9 [13.9, 37.9] | 23.9 [13.9, 37.9] | 15.2 [7.6, 28.2] |
| none | 45 | 2.0 s | 8.9 [3.5, 20.7] | 8.9 [3.5, 20.7] | 8.9 [3.5, 20.7] |
| fast_movers | 170 | 0.5 s | 99.4 [96.7, 99.9] | 99.4 [96.7, 99.9] | 49.4 [42.0, 56.9] |
| fast_movers | 170 | 1.0 s | 77.6 [70.8, 83.3] | 77.6 [70.8, 83.3] | 7.1 [4.1, 11.9] |
| fast_movers | 169 | 1.5 s | 49.7 [42.3, 57.2] | 49.7 [42.3, 57.2] | 0.6 [0.1, 3.3] |
| fast_movers | 168 | 2.0 s | 19.6 [14.3, 26.3] | 19.6 [14.3, 26.3] | 1.8 [0.6, 5.1] |
| pursuer | 125 | 0.5 s | 96.0 [91.0, 98.3] | 96.0 [91.0, 98.3] | 41.6 [33.3, 50.4] |
| pursuer | 125 | 1.0 s | 86.4 [79.3, 91.3] | 86.4 [79.3, 91.3] | 8.8 [5.0, 15.1] |
| pursuer | 124 | 1.5 s | 34.7 [26.9, 43.4] | 34.7 [26.9, 43.4] | 0.8 [0.1, 4.4] |
| pursuer | 123 | 2.0 s | 9.8 [5.7, 16.3] | 9.8 [5.7, 16.3] | 2.4 [0.8, 6.9] |
| crowd | 123 | 0.5 s | 88.6 [81.8, 93.1] | 88.6 [81.8, 93.1] | 66.7 [57.9, 74.4] |
| crowd | 123 | 1.0 s | 61.8 [53.0, 69.9] | 61.8 [53.0, 69.9] | 18.7 [12.8, 26.5] |
| crowd | 122 | 1.5 s | 23.8 [17.1, 32.1] | 23.8 [17.1, 32.1] | 8.2 [4.5, 14.4] |
| crowd | 121 | 2.0 s | 7.4 [4.0, 13.5] | 7.4 [4.0, 13.5] | 5.0 [2.3, 10.4] |
| pooled | 465 | 0.5 s | 94.8 [92.4, 96.5] | | 54.6 [50.1, 59.1] |
| pooled | 465 | 1.0 s | 74.8 [70.7, 78.6] | | 12.5 [9.8, 15.8] |
| pooled | 461 | 1.5 s | 36.2 [32.0, 40.7] | | 4.1 [2.7, 6.3] |
| pooled | 457 | 2.0 s | 12.7 [9.9, 16.1] | | 3.5 [2.2, 5.6] |
(np.float64(...) wrappers stripped from this file with sed after generation; numbers unchanged — geometry.json is the source)
