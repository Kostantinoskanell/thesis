# L-C4 step 0 result (pre-registered threshold D >= 0.15, CI lower > 0.05)

| arm | turn ticks | turn fraction | mean bout (ticks) | yaw toward command in turns, rad/s | vx in turns (cmd 0.3) | vx forward (cmd 0.6) |
|---|---|---|---|---|---|---|
| b_teacher | 42984 | 0.238 | 13.3 | 1.030 | 0.284 | 0.510 |
| c_snn | 58410 | 0.280 | 7.8 | 0.814 | 0.262 | 0.429 |
| e_lc2 | 54586 | 0.274 | 8.3 | 0.738 | 0.282 | 0.451 |

Yaw toward command by ticks since turn onset (bins [0, 2, 5, 10, 25]):
* b_teacher: 0.54 (n 6458), 1.05 (n 5603), 1.13 (n 6091), 1.14 (n 9054), 1.13 (n 15778)
* c_snn: 0.28 (n 15000), 0.59 (n 8377), 1.06 (n 7767), 1.13 (n 11029), 1.08 (n 16237)
* e_lc2: 0.22 (n 13152), 0.55 (n 7172), 0.94 (n 6720), 1.00 (n 9684), 0.98 (n 17858)

| arm | yaw deficit D [95 % CI] | turn vx ratio vs teacher [95 % CI] |
|---|---|---|
| c_snn | 0.210 [0.197, 0.225] | 0.925 [0.909, 0.942] |
| e_lc2 | 0.283 [0.270, 0.297] | 0.993 [0.978, 1.008] |

**Decision: CONTINUE** (decisive arm e_lc2)
