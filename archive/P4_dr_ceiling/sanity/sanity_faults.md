# P4 sanity: trained-fault protocol (SNN v2 evaluation, 150 faulted seeds 30000–30149 per net)

`scripts/p4_sanity_eval.py` (episode loop = `t2_eval_students.run`, unchanged), PC 2. Per family n per net: none 34, dropout 34, sensor_bias 35, sensor_range 19, goal_drift 28. Δ = paired over (net, seed) vs SNN v2 of the same seed, bootstrap 95% CI.

| nets (3 seeds) | none | dropout | sensor_bias | sensor_range | goal_drift | all | per seed | Δ vs SNN v2 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| snn_v2 | 86.3 | 79.4 | 78.1 | 82.5 | 83.3 | **81.8** | 80.7 / 80.0 / 84.7 | — |
| snn_v2_dr | 79.4 | 77.5 | 73.3 | 68.4 | 84.5 | **77.1** | 80.0 / 74.7 / 76.7 | -4.7 [-8.4, -0.9] |
| ceil_steer_bias | 74.5 | 78.4 | 69.5 | 75.4 | 79.8 | **75.3** | 76.0 / 78.7 / 71.3 | -6.4 [-10.7, -2.2] |
| ceil_cmd_latency | 82.4 | 73.5 | 71.4 | 75.4 | 82.1 | **76.9** | 74.7 / 75.3 / 80.7 | -4.9 [-8.4, -1.6] |
| ceil_lidar_yaw | 87.3 | 79.4 | 68.6 | 77.2 | 77.4 | **78.0** | 76.7 / 78.0 / 79.3 | -3.8 [-7.8, +0.2] |
| ceil_trap | 82.4 | 79.4 | 71.4 | 78.9 | 83.3 | **78.9** | 78.0 / 80.0 / 78.7 | -2.9 [-6.7, +0.7] |

SNN v2 on PC 2: 81.8% vs 80.9% archived on PC 1 (Windows; `../P2_snn_v2`), same seeds — another distributional replication (episodes are not bit-identical across platforms).
