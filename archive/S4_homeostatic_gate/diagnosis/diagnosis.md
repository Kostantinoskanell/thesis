# S4' diagnosis: why does ThreshAdapt hurt under steer_bias? (screening units only)

## A. Outcomes (10 episodes per unit, state carried across episodes)

| shift | arm | units | success_x | dynamic_coll | other | static_coll | success_y | timeout |
|---|---|---|---|---|---|---|---|---|
| cmd_latency | Frozen | 6 | 0.483 | 0.25 | 0.033 | 0.233 | 0.483 | 0 |
| cmd_latency | ThreshAdapt | 6 | 0.65 | 0.133 | 0.017 | 0.2 | 0.65 | 0 |
| none | Frozen | 6 | 0.9 | 0.083 | 0 | 0.017 | 0.9 | 0 |
| none | ThreshAdapt | 6 | 0.85 | 0.117 | 0.017 | 0.017 | 0.85 | 0 |
| steer_bias | Frozen | 6 | 0.433 | 0.217 | 0 | 0.35 | 0.433 | 0 |
| steer_bias | ThreshAdapt | 6 | 0.067 | 0.3 | 0 | 0.6 | 0.067 | 0.033 |
| trap | Frozen | 6 | 0.55 | 0 | 0 | 0.25 | 0.55 | 0.2 |
| trap | ThreshAdapt | 6 | 0.517 | 0 | 0.067 | 0.367 | 0.517 | 0.05 |

## B. Per-decision statistics after onset (mean over units)

| shift | arm | rate0 | rate1 | events | omega | minr_front | p_fwd | p_left | p_right | dth0 | dth1 | adth0 | adth1 | loom_gt0.25 | loom_gt0.4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cmd_latency | Frozen | 0.0606 | 0.027 | 20.46 | 0.0123 | 1.871 | 0.3469 | 0.3319 | 0.3192 | 0 | 0 | 0 | 0 | 0.5578 | 0.3706 |
| cmd_latency | ThreshAdapt | 0.06 | 0.0278 | 18.04 | -0.0016 | 1.909 | 0.4674 | 0.2659 | 0.2649 | -0.0036 | -0.0028 | 0.0188 | 0.0077 | 0.5976 | 0.3973 |
| none | Frozen | 0.0597 | 0.0287 | 12.41 | -0.0059 | 2.072 | 0.7604 | 0.1167 | 0.1225 | 0 | 0 | 0 | 0 | 0.6246 | 0.4365 |
| none | ThreshAdapt | 0.0599 | 0.0286 | 12.64 | -0.0035 | 2.12 | 0.7477 | 0.1244 | 0.1278 | -0.0047 | -0.0018 | 0.0173 | 0.0073 | 0.6141 | 0.4337 |
| steer_bias | Frozen | 0.06 | 0.0287 | 12.86 | 0.0318 | 1.676 | 0.2243 | 0.0457 | 0.7288 | 0 | 0 | 0 | 0 | 0.4125 | 0.2253 |
| steer_bias | ThreshAdapt | 0.0627 | 0.0293 | 14.05 | 0.0824 | 1.571 | 0.2322 | 0.0645 | 0.7033 | -0.0013 | -0.0014 | 0.0307 | 0.0161 | 0.3996 | 0.2141 |
| trap | Frozen | 0.0652 | 0.0325 | 10.51 | 0.0494 | 2.083 | 0.6148 | 0.1745 | 0.1314 | 0 | 0 | 0 | 0 | 0.4971 | 0.2965 |
| trap | ThreshAdapt | 0.0651 | 0.0317 | 10.94 | 0.0372 | 2.04 | 0.6901 | 0.1637 | 0.134 | 0.0015 | 0.0019 | 0.0275 | 0.0115 | 0.5666 | 0.3304 |

### ThreshAdapt: adapted vs counterfactual (dth = 0) action on the identical input

| shift | disagree | dis_near<0.8 | dis_0.8-1.6 | dis_far>1.6 | cf_turn_a_fwd_near | cf_fwd_a_turn_near | left_when_cf_right | fwd_when_cf_right | right_when_cf_other |
|---|---|---|---|---|---|---|---|---|---|
| cmd_latency | 0.0914 | 0.0741 | 0.0967 | 0.0918 | 0.0428 | 0.0107 | 0.0047 | 0.0345 | 0.0113 |
| none | 0.0386 | 0.0554 | 0.0426 | 0.036 | 0.0182 | 0.0222 | 0.0016 | 0.0119 | 0.007 |
| steer_bias | 0.1692 | 0.1795 | 0.175 | 0.159 | 0.166 | 0.0028 | 0.0107 | 0.1506 | 0.0041 |
| trap | 0.1339 | 0.1838 | 0.1721 | 0.1077 | 0.1252 | 0.0173 | 0.0135 | 0.0382 | 0.0164 |

## C. Final layer-0 threshold shifts per neuron vs the neuron's input weights
Pearson r over the 512 layer-0 neurons between final dth_j and the summed input weight from a channel group (mean over units).

| index | cmd_latency | none | steer_bias | trap |
|---|---|---|---|---|
| mean | 0.002 | -0 | 0.003 | 0.005 |
| frac_up | 0.374 | 0.33 | 0.394 | 0.4 |
| frac_down | 0.346 | 0.392 | 0.402 | 0.41 |
| abs | 0.016 | 0.017 | 0.031 | 0.03 |
| corr w_on(39) | 0.15 | 0.014 | 0.066 | 0.047 |
| corr w_off(40) | 0.04 | -0.045 | 0.072 | 0.011 |
| corr h_on(36) | -0.1 | -0.215 | -0.162 | 0.002 |
| corr h_off(37) | 0.197 | 0.075 | 0.545 | 0.178 |
| corr near_left(16-31 rays) | 0.1 | 0.181 | 0.29 | 0.202 |
| corr near_right(1-15) | -0.089 | -0.128 | -0.336 | -0.052 |
| corr near_front(12-20) | 0.089 | -0.006 | 0.061 | 0.299 |
| corr ev_on(41-72) | 0.167 | 0.027 | 0.052 | -0.015 |
| corr ev_off(73-104) | 0.2 | 0.063 | 0.005 | -0.044 |

## D. Closing speed of the nearest front obstacle in the last second, by outcome

| shift | arm | fail | n | loom_mean | loom_max | loom_frac_ep |
|---|---|---|---|---|---|---|
| cmd_latency | Frozen | dynamic_coll | 15 | 0.135 | 6.239 | 0.581 |
| cmd_latency | Frozen | other | 2 | -0.493 | 10.7 | 0.51 |
| cmd_latency | Frozen | static_coll | 14 | 0.052 | 4.357 | 0.551 |
| cmd_latency | Frozen | success | 29 | 0.257 | 2.931 | 0.59 |
| cmd_latency | ThreshAdapt | dynamic_coll | 8 | 0.177 | 0.641 | 0.631 |
| cmd_latency | ThreshAdapt | other | 1 | -1.592 | 0.45 | 0.512 |
| cmd_latency | ThreshAdapt | static_coll | 12 | -0.249 | 0.596 | 0.545 |
| cmd_latency | ThreshAdapt | success | 39 | 0.147 | 2.811 | 0.61 |
| none | Frozen | dynamic_coll | 5 | 0.031 | 9.096 | 0.656 |
| none | Frozen | static_coll | 1 | 0.367 | 0.556 | 0.583 |
| none | Frozen | success | 54 | 0.357 | 2.215 | 0.627 |
| none | ThreshAdapt | dynamic_coll | 7 | 0.377 | 2.793 | 0.644 |
| none | ThreshAdapt | other | 1 | -0.695 | 1.654 | 0.477 |
| none | ThreshAdapt | static_coll | 1 | 0.459 | 0.567 | 0.616 |
| none | ThreshAdapt | success | 51 | 0.366 | 2.637 | 0.619 |
| steer_bias | Frozen | dynamic_coll | 13 | 0.149 | 2.495 | 0.522 |
| steer_bias | Frozen | static_coll | 21 | 0.006 | 0.546 | 0.449 |
| steer_bias | Frozen | success | 26 | 0.109 | 2.076 | 0.423 |
| steer_bias | ThreshAdapt | dynamic_coll | 18 | 0.342 | 2.189 | 0.515 |
| steer_bias | ThreshAdapt | static_coll | 36 | 0.125 | 0.396 | 0.407 |
| steer_bias | ThreshAdapt | success | 4 | 0.028 | 0.384 | 0.414 |
| steer_bias | ThreshAdapt | timeout | 2 | 0.242 | 0.813 | 0.325 |
| trap | Frozen | static_coll | 15 | 0.38 | 2.989 | 0.584 |
| trap | Frozen | success | 33 | 0.245 | 0.507 | 0.551 |
| trap | Frozen | timeout | 12 | 0.082 | 1.416 | 0.345 |
| trap | ThreshAdapt | other | 4 | 0.327 | 6.458 | 0.512 |
| trap | ThreshAdapt | static_coll | 22 | 0.275 | 0.566 | 0.595 |
| trap | ThreshAdapt | success | 31 | 0.121 | 0.47 | 0.593 |
| trap | ThreshAdapt | timeout | 3 | -0.177 | 0.899 | 0.443 |
