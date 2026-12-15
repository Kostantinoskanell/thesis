# C3 int8 check: results (T1 protocol, terrain seed 7102, spawn seed 7202, 32 episodes per cell)

success / falls (episodes of 32); act dev = mean |action - float S_star action| on the arm's own states

| arm | flat | rough_04 | slope_up_20 | stairs_up_10 | stairs_up_15 | mean act dev |
|---|---|---|---|---|---|---|
| S_star | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 15/32 succ, 0 falls | 0.0000 |
| ptq_int8 | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 13/32 succ, 0 falls | 0.1079 |
| qat_int8 | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 12/32 succ, 1 falls | 0.1237 |
| qat_float | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 32/32 succ, 0 falls | 9/32 succ, 0 falls | 0.1231 |

Pre-set bar (each cell: success >= float - 0.05 and falls <= float + 0.05):

* **qat_int8: FAIL** - flat dS +0.000 dF +0.000; rough_04 dS +0.000 dF +0.000; slope_up_20 dS +0.000 dF +0.000; stairs_up_10 dS +0.000 dF +0.000; stairs_up_15 dS -0.094 dF +0.031 (fails)
* **ptq_int8: FAIL** - flat dS +0.000 dF +0.000; rough_04 dS +0.000 dF +0.000; slope_up_20 dS +0.000 dF +0.000; stairs_up_10 dS +0.000 dF +0.000; stairs_up_15 dS -0.062 dF +0.000 (fails)
* **qat_float: FAIL** - flat dS +0.000 dF +0.000; rough_04 dS +0.000 dF +0.000; slope_up_20 dS +0.000 dF +0.000; stairs_up_10 dS +0.000 dF +0.000; stairs_up_15 dS -0.188 dF +0.000 (fails)
