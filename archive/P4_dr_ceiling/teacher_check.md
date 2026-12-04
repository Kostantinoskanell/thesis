# P4 teacher check (label source), before training

Teacher-driven episodes (β = 1), `scripts/p4_teacher_check.sh`, 20 episodes per row, env seeds 9,980,000–9,983,019 (not training data). Shift at the R4_CHOSEN severity, onset 3 s, random training maps; `trap` = random training trap layouts. `aware` = `ShiftAwareMPCTeacher`, `nominal` = the unchanged T1 `MPCTeacher` (`P4_NOMINAL_TEACHER=1`).

| run | condition | episodes | success | collisions | falls |
|---|---|---|---|---|---|
| steer_aware | fixed:steer_bias | 20 | 95% | 1 | 0 |
| steer_nominal | fixed:steer_bias | 20 | 65% | 7 | 0 |
| latency_aware | fixed:cmd_latency | 20 | 100% | 0 | 0 |
| latency_nominal | fixed:cmd_latency | 20 | 65% | 7 | 0 |
| yaw_aware | fixed:lidar_yaw | 20 | 100% | 0 | 0 |
| trap_aware | trap | 20 | 95% | 0 | 0 |

Reading: with a nominal model the teacher's own success drops to 65% under steer_bias 0.7 and cmd_latency 25, so its labels would be systematically wrong after the onset; the shift-aware teacher solves 95–100%. lidar_yaw does not affect the teacher (privileged state; 100%). Training trap layouts: 95% (the T1 MPC reached 98.3% on the E1 layouts, `../R4_shifts`).
