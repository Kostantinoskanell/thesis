| config | ev/dec | ev_static | ev_mover | detect@1 | detect@3 | detect@5 | det_appr@3 | masked_mv | lgmd/dec | lgmd_prec | lgmd_appr@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sd:theta=0.01` | 12.238 | 9.115 | 3.123 | 0.595 | 0.885 | 0.953 | 0.932 | 0.000 | 0.000 | 0.000 | 0.000 |
| `ego:theta=0.005,edge_mode=interval,edge=0.05` | 7.291 | 5.015 | 2.276 | 0.505 | 0.800 | 0.889 | 0.864 | 0.000 | 0.000 | 0.000 | 0.000 |
| `ego_lgmd:theta=0.005,edge_mode=interval,edge=0.05,theta_l=0.5` | 7.291 | 5.015 | 2.276 | 0.505 | 0.800 | 0.889 | 0.864 | 0.000 | 0.817 | 0.418 | 0.638 |

Dense Ä (MLP motion channels, gain 25, lag 4): nonzero/dec 29.97, sum/dec 11.35, rate_spikes_T5 11.35, rate_spikes_T20 45.39
