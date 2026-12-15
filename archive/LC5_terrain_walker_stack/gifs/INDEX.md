# L-C5 clips (PLAN §6 rule; every clip is replayed and matches its logged row: `replay_check.json`)

Every clip is 360 px wide: a chase camera over a top-down arena view, with the trail in red and the goal ring in green.
Each has a 6-frame strip PNG. Every strip below was viewed by eye.

| clip | arm, net, seed | logged outcome | verdict (EYE) |
|---|---|---|---|
| `success_c_sstar_n0_s170000.gif` | S_star, n0, 170000 | reached 9.76 s | Steady trot. It follows the navigator's left turn and a smooth S-curve to the goal, with no stumble or drift. |
| `failure_c_sstar_n0_s170013.gif` | S_star, n0, 170013 | dynamic collision 3.20 s | Navigation failure, not a gait failure. The navigator threads between a static and a moving cylinder, and the mover closes on the upright, walking robot. |
| `failure_sameseed_b_l9_n0_s170013.gif` | L9 t2c_sp, n0, 170013 | dynamic collision 4.24 s | Same squeeze and same mover. L9 arrives later because it is slower. |
| `ice_c_sstar_ice_n0_s170000.gif` | S_star, ice μ 0.15, n0, 170000 | fall 1.68 s | The feet slide out during the first in-place left turn and S_star rolls onto its side before walking anywhere. This is the expected trouble: it never trained below μ 0.3. |
| `ice_sameseed_b_l9_ice_n0_s170000.gif` | L9, ice, n0, 170000 | fall 11.76 s | Slips through a wobbly walk of about 2.5 m, then falls during a left turn. |
| `weak_c_sstar_weak_n0_s170000.gif` | S_star, weak RL ×0.6, n0, 170000 | reached 10.56 s | Hard to tell from nominal: same route, 0.8 s slower, no visible limp. |
| `weak_sameseed_b_l9_weak_n0_s170000.gif` | L9, weak RL ×0.6, n0, 170000 | reached 17.88 s | Visibly limping, with a jagged, zig-zag trail. Gets there, 7 s after S_star. |

The smoke-test clips (seeds 179900–179903, not in the evaluation) are in `../smoke/`.
