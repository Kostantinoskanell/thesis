# T1-S exploratory paired contrasts on the FINAL seeds (NOT pre-registered hypotheses; no multiplicity correction)

Paired by (terrain seed, cell, env slot); bootstrap 10,000 over terrain seed then episode (same as t1s_analyze). Success difference A - B [95 % CI].

| contrast | cell(s) | A | B | A - B [95 % CI] |
|---|---|---|---|---|
| S_star − teacher | stairs_up_15 | 0.39 | 0.24 | 0.15 [-0.02, 0.30] |
| S_star − teacher | boxes_15 | 0.80 | 0.78 | 0.02 [-0.12, 0.16] |
| S_star − teacher | gap_10 | 0.79 | 0.72 | 0.07 [-0.09, 0.25] |
| S_star − teacher | gap_20 | 0.17 | 0.10 | 0.06 [-0.09, 0.25] |
| S_star − teacher | slope_up_40 | 1.00 | 0.91 | 0.09 [0.02, 0.19] |
| S_star − teacher | stairs_down_25 | 0.82 | 0.83 | -0.01 [-0.15, 0.11] |
| S_star − teacher | obstacles_15 | 0.93 | 0.91 | 0.02 [-0.08, 0.12] |
| S_star − teacher | all 32 cells | 0.84 | 0.82 | 0.01 [-0.00, 0.03] |
| S_star − p_mlp_ref | stairs_up_15 | 0.39 | 0.19 | 0.20 [0.02, 0.38] |
| S_star − p_mlp_ref | boxes_15 | 0.80 | 0.69 | 0.11 [-0.03, 0.25] |
| S_star − p_mlp_ref | gap_10 | 0.79 | 0.91 | -0.11 [-0.28, 0.03] |
| S_star − p_mlp_ref | gap_20 | 0.17 | 0.30 | -0.14 [-0.31, 0.03] |
| S_star − p_mlp_ref | slope_up_40 | 1.00 | 0.95 | 0.05 [0.00, 0.17] |
| S_star − p_mlp_ref | stairs_down_25 | 0.82 | 0.84 | -0.02 [-0.18, 0.14] |
| S_star − p_mlp_ref | obstacles_15 | 0.93 | 0.86 | 0.06 [-0.03, 0.19] |
| S_star − p_mlp_ref | all 32 cells | 0.84 | 0.83 | 0.00 [-0.01, 0.02] |
| S_star − blind_s1 | stairs_up_15 | 0.39 | 0.00 | 0.39 [0.23, 0.54] |
| S_star − blind_s1 | boxes_15 | 0.80 | 0.60 | 0.20 [-0.08, 0.45] |
| S_star − blind_s1 | gap_10 | 0.79 | 0.86 | -0.07 [-0.25, 0.10] |
| S_star − blind_s1 | gap_20 | 0.17 | 0.19 | -0.02 [-0.22, 0.22] |
| S_star − blind_s1 | slope_up_40 | 1.00 | 1.00 | 0.00 [0.00, 0.00] |
| S_star − blind_s1 | stairs_down_25 | 0.82 | 0.01 | 0.81 [0.69, 0.92] |
| S_star − blind_s1 | obstacles_15 | 0.93 | 0.97 | -0.04 [-0.12, 0.02] |
| S_star − blind_s1 | all 32 cells | 0.84 | 0.77 | 0.06 [0.04, 0.08] |
| S_star − s3a | stairs_up_15 | 0.39 | 0.10 | 0.28 [0.06, 0.48] |
| S_star − s3a | boxes_15 | 0.80 | 0.59 | 0.21 [0.00, 0.41] |
| S_star − s3a | gap_10 | 0.79 | 0.75 | 0.04 [-0.14, 0.19] |
| S_star − s3a | gap_20 | 0.17 | 0.20 | -0.03 [-0.30, 0.22] |
| S_star − s3a | slope_up_40 | 1.00 | 0.69 | 0.31 [0.17, 0.48] |
| S_star − s3a | stairs_down_25 | 0.82 | 0.70 | 0.12 [-0.04, 0.29] |
| S_star − s3a | obstacles_15 | 0.93 | 0.91 | 0.02 [-0.06, 0.12] |
| S_star − s3a | all 32 cells | 0.84 | 0.80 | 0.04 [0.02, 0.05] |
