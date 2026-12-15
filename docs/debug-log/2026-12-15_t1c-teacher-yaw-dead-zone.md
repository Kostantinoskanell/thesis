# 2026-12-15: T1C C1. The terrain teacher does not turn in place at -0.5 rad/s; S_star wobbles in yaw

Found in the C1 command-tracking test (`archive/T1C_walker_checks/c1_results.md`; seeds 7101 / 7201, 32 episodes per cell).

**Teacher dead zone.** With vx = vy = 0 and yaw rate -0.5 rad/s, the MLP teacher stands still in 32/32 episodes on
flat, slope_up_20, stairs_up_10 and stairs_down_10: achieved -0.03 rad/s, planar error 0.005 m/s, all feet planted. On
rough_04 it turns (-0.31). At -1.0 rad/s it reaches only -0.41 on flat; at +0.5 / +1.0 it tracks well (0.55 / 1.03).
* Likely cause: during training the yaw command came from the heading controller, clip(0.5 x heading error, +-1), so a
  small, constant negative yaw rate with zero linear velocity is rare. The teacher learned an asymmetric stand-still
  response. Not investigated further.
* **Consequence for the pre-set C1 bar:** in that cell the teacher's planar error is near zero, so S_star's ratio is
  9.4 and p_mlp_ref's 9.9. That cell fails on a teacher quirk, not on a student defect. S_star turns better than the
  teacher here (-0.27 / -0.75 rad/s at -0.5 / -1.0).

**S_star yaw wobble.** When no turn is commanded, S_star's mean absolute yaw-rate error is 0.058-0.064 rad/s on flat + rough_04
(mean yaw rate about 0, so this is an oscillation, about 3.5 deg/s), vs 0.02-0.04 for the teacher and p_mlp_ref
(except fwd03, where all three wobble: teacher 0.072, p_mlp_ref 0.056, S_star 0.064). This
is the main reason S_star fails the 1.5x-teacher yaw bar in the forward, backward and sideways cells. In place,
S_star turns 76 % / 90 % of a +0.5 / +1.0 command (teacher 110 % / 103 %).

**Gait.** Backward, sideways and turn-in-place on flat: both S_star and the teacher step with swing feet < 1 cm off
the floor (C1 video gate, `clips/index_c1_7101.md`). The stock Go2 rough reward has almost no air-time incentive
(feet_air_time 0.01), the same root cause as the low front-foot swing noted in T1.
