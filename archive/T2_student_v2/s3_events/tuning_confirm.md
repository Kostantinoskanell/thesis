| config | ev/dec | ev_static | ev_mover | detect@1 | detect@3 | detect@5 | det_appr@3 | masked_mv | lgmd/dec | lgmd_prec | lgmd_appr@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sd:theta=0.01` | 12.473 | 9.354 | 3.119 | 0.620 | 0.914 | 0.975 | 0.948 | 0.000 | 0.000 | 0.000 | 0.000 |
| `ego:theta=0.005,edge_mode=interval,edge=0.05` | 6.890 | 4.778 | 2.112 | 0.510 | 0.824 | 0.918 | 0.869 | 0.000 | 0.000 | 0.000 | 0.000 |
| `ego_lgmd:theta=0.005,edge_mode=interval,edge=0.05,theta_l=0.5` | 6.890 | 4.778 | 2.112 | 0.510 | 0.824 | 0.918 | 0.869 | 0.000 | 0.722 | 0.441 | 0.635 |
| `ego:theta=0.01,edge_mode=nearest,edge=0.1` | 9.590 | 6.797 | 2.793 | 0.528 | 0.826 | 0.925 | 0.864 | 0.000 | 0.000 | 0.000 | 0.000 |
| `ego:theta=0.005,edge_mode=mask,edge=0.1` | 4.966 | 3.734 | 1.232 | 0.397 | 0.681 | 0.789 | 0.768 | 0.527 | 0.000 | 0.000 | 0.000 |

Dense Ä (MLP motion channels, gain 25, lag 4): nonzero/dec 31.13, sum/dec 11.63, rate_spikes_T5 11.63, rate_spikes_T20 46.52
