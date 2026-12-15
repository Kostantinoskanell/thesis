# T1C C1 video gate: clips and verdicts (EYE = viewed by me)

Selection rule (PLAN.md, fixed before viewing): the first recorded episode (k = 0) of each listed cell, terrain seed 7101.
MuJoCo kinematic replay of the Isaac states on the same tile; GIF 360x270, stride 5 (10 fps of a 50 Hz rollout).
Each GIF has a 6-frame overview strip (`*_strip.png`) and an 8-frame side-view close-up 0.08 s apart from mid-clip
(`closeup_*.png`, `scripts/t1c_footcheck.py`), because foot lift is not visible at overview scale.
Foot numbers per FL, FR, RL, RR (after 2 s): swing clearance p95 (cm); planted fraction (foot speed < 0.15 m/s);
lift-offs per second. Gate rule: FAIL if it spins / pivots without stepping, shuffles (feet sliding, no visible lift on
some legs), moves the wrong way or falls.

| clip | cmd (vx, vy, wz) | achieved | clearance p95 cm | planted | lift-offs /s | verdict (EYE) |
|---|---|---|---|---|---|---|
| [c1_7101_S_star_flat__yawp10.gif](c1_7101_S_star_flat__yawp10.gif) | (0.0, 0.0, 1.0) | (+0.01, +0.02, +0.87) | 0.8 / 0.2 / 0.5 / 2.6 | 0.86 / 0.8 / 0.7 / 0.76 | 1.11 / 1.5 / 2.39 / 1.28 | FAIL (shuffle-turn): turns at 0.87 rad/s (996 deg in 20 s), no fall, feet re-placed 1-2.4 times/s but swing clearance <1 cm on FL/FR/RL (only RR lifts, 2.6 cm); same pattern as the teacher. |
| [c1_7101_S_star_flat__yawm05.gif](c1_7101_S_star_flat__yawm05.gif) | (0.0, 0.0, -0.5) | (-0.00, +0.02, -0.29) | 0.0 / 0.0 / 8.1 / 0.0 | 0.95 / 0.95 / 0.72 / 0.82 | 0.28 / 0.39 / 1.78 / 1.11 | FAIL (pivot): turns at -0.29 of -0.5 rad/s by pivoting on planted front feet (planted 95 %, 0.3-0.4 lift-offs/s); only the rear-left leg steps visibly (8 cm). The teacher does not turn at all here (stands still). |
| [c1_7101_S_star_flat__bwd06.gif](c1_7101_S_star_flat__bwd06.gif) | (-0.6, 0.0, 0.0) | (-0.58, -0.01, +0.03) | 0.4 / 0.0 / 0.0 / 0.0 | 0.59 / 0.62 / 0.55 / 0.5 | 3.12 / 3.12 / 3.12 / 3.12 | FAIL (shuffle by the pre-set rule): backs up at -0.58 m/s in a regular 3.1 Hz trot rhythm with stationary stance feet, but swing feet skim the floor (clearance p95 <=0.4 cm on all legs); the teacher's backward gait is identical (p95 0.0 cm). |
| [c1_7101_S_star_flat__latp03.gif](c1_7101_S_star_flat__latp03.gif) | (0.0, 0.3, 0.0) | (-0.00, +0.24, +0.02) | 1.5 / 0.5 / 3.9 / 1.4 | 0.74 / 0.7 / 0.59 / 0.7 | 2.05 / 2.68 / 2.13 / 2.13 | FAIL (shuffle by the pre-set rule): side-steps left at 0.24 m/s, all feet re-placed 2-2.7 times/s, but FR and FL barely leave the floor (p95 0.5 / 1.5 cm); rear-left lifts 3.9 cm. Teacher: same (FR, RR 0 cm). |
| [c1_7101_S_star_flat__latm03.gif](c1_7101_S_star_flat__latm03.gif) | (0.0, -0.3, 0.0) | (-0.01, -0.27, +0.01) | 0.1 / 1.2 / 2.5 / 1.0 | 0.65 / 0.72 / 0.64 / 0.63 | 2.57 / 1.86 / 2.21 / 2.04 | FAIL (shuffle by the pre-set rule): side-steps right at -0.27 m/s, rhythmic 1.9-2.6 Hz, but FL does not lift (p95 0.1 cm), others 1.0-2.5 cm. Teacher: same (three feet 0 cm). |
| [c1_7101_S_star_flat__fwdyawp.gif](c1_7101_S_star_flat__fwdyawp.gif) | (0.5, 0.0, 0.5) | (+0.49, +0.01, +0.47) | 1.4 / 3.4 / 5.7 / 5.2 | 0.77 / 0.65 / 0.54 / 0.59 | 1.78 / 2.22 / 2.56 / 2.06 | PASS: walks a 1 m-radius circle (0.49 m/s, 0.47 rad/s) in a trot, rear feet lift 5-6 cm, front 1.4-3.4 cm, no fall. |
| [c1_7101_S_star_stairs_down_10__bwd03.gif](c1_7101_S_star_stairs_down_10__bwd03.gif) | (-0.3, 0.0, 0.0) | (-0.22, +0.00, +0.03) | 0.6 / 2.0 / 0.7 / 0.0 | 0.65 / 0.67 / 0.74 / 0.71 | 2.41 / 2.41 / 1.9 / 2.26 | FAIL (shuffle by the pre-set rule, applied as on flat): backs down the 10 cm flight tread by tread at -0.22 m/s with no fall and all four feet stepping ~2 Hz, but the feet slide off each tread edge rather than lift (p95 0 / 0.6 / 0.7 cm on RR / FL / RL); the teacher does the same. |
| [c1_7101_S_star_stairs_down_10__bwd06.gif](c1_7101_S_star_stairs_down_10__bwd06.gif) | (-0.6, 0.0, 0.0) | (-0.51, -0.01, +0.02) | 6.8 / 5.3 / 3.0 / 3.4 | 0.53 / 0.56 / 0.59 / 0.6 | 3.19 / 3.01 / 2.84 / 2.84 | PASS: backs down the flight at -0.51 m/s, all feet stepping ~3 Hz with 3-7 cm clearance, no fall. |
| [c1_7101_teacher_flat__yawp10.gif](c1_7101_teacher_flat__yawp10.gif) | (0.0, 0.0, 1.0) | (+0.04, +0.04, +1.03) | 1.4 / 0.1 / 2.3 / 9.4 | 0.83 / 0.83 / 0.73 / 0.64 | 1.22 / 1.39 / 1.17 / 1.17 | reference: turns at 1.03 rad/s with low steps (RR lifts 9 cm, others <=2.3 cm), no fall. |
| [c1_7101_teacher_flat__yawm05.gif](c1_7101_teacher_flat__yawm05.gif) | (0.0, 0.0, -0.5) | (+0.00, -0.00, -0.04) | 0.0 / 0.0 / 0.0 / -0.0 | 0.99 / 1.0 / 1.0 / 1.0 | 0.06 / 0.0 / 0.0 / 0.0 | reference: does NOT turn (-0.04 rad/s), stands still with all feet planted (dead zone; 32/32 episodes ~0). |
| [c1_7101_teacher_flat__bwd06.gif](c1_7101_teacher_flat__bwd06.gif) | (-0.6, 0.0, 0.0) | (-0.56, -0.01, -0.01) | -0.0 / -0.0 / -0.0 / 0.0 | 0.61 / 0.62 / 0.59 / 0.55 | 3.26 / 3.26 / 3.26 / 3.26 | reference: same ground-skimming 3.3 Hz backward trot as S_star (p95 clearance 0 cm). |
| [c1_7101_teacher_flat__latp03.gif](c1_7101_teacher_flat__latp03.gif) | (0.0, 0.3, 0.0) | (+0.01, +0.24, -0.01) | 0.9 / 0.0 / 3.9 / 0.0 | 0.74 / 0.65 / 0.49 / 0.72 | 2.01 / 1.93 / 1.93 / 2.01 | reference: side-steps with skimming feet (only RL lifts 3.9 cm). |
| [c1_7101_teacher_flat__latm03.gif](c1_7101_teacher_flat__latm03.gif) | (0.0, -0.3, 0.0) | (+0.02, -0.25, +0.01) | 0.0 / 0.0 / 0.0 / 1.2 | 0.6 / 0.75 / 0.65 / 0.63 | 2.13 / 2.05 / 2.05 / 2.05 | reference: side-steps with skimming feet (p95 <=1.2 cm). |
| [c1_7101_teacher_flat__fwdyawp.gif](c1_7101_teacher_flat__fwdyawp.gif) | (0.5, 0.0, 0.5) | (+0.50, +0.03, +0.51) | 0.4 / 1.9 / 5.0 / 4.4 | 0.78 / 0.72 / 0.53 / 0.58 | 2.0 / 1.95 / 1.95 / 2.0 | reference: walks the circle, rear feet 4-5 cm. |
| [c1_7101_teacher_stairs_down_10__bwd03.gif](c1_7101_teacher_stairs_down_10__bwd03.gif) | (-0.3, 0.0, 0.0) | (-0.20, -0.01, +0.02) | 0.0 / 0.0 / 1.6 / 0.0 | 0.69 / 0.75 / 0.73 / 0.75 | 2.01 / 1.8 / 2.01 / 1.87 | reference: backs down tread by tread, low clearance. |
| [c1_7101_teacher_stairs_down_10__bwd06.gif](c1_7101_teacher_stairs_down_10__bwd06.gif) | (-0.6, 0.0, 0.0) | (-0.52, -0.01, -0.00) | 4.2 / 5.3 / 2.6 / 3.3 | 0.55 / 0.57 / 0.6 / 0.62 | 2.73 / 2.73 / 3.09 / 2.73 | reference: backs down, 3-5 cm clearance. |

Reference (not a gate clip): flat fwd06 (the T1 command) clearance p95 S_star 2.0 / 2.6 / 5.5 / 5.7 cm, teacher 1.9 / 3.4 / 4.1 / 4.4 cm (`closeup_c1_7101_*_flat__fwd06.png`).

**Gate result (S_star): FAIL** - 2 of 8 clips pass (flat fwdyawp, stairs_down_10 bwd06). S_star moves in every
commanded direction without falling and keeps a stepping rhythm with stationary stance feet (no skidding), but on flat
ground it backs up, side-steps and turns in place with feet that barely leave the floor (shuffle by the pre-set rule), and
at -0.5 rad/s it pivots on its front feet. **The teacher moves the same way in every one of these clips** (and does not
turn at all at -0.5 rad/s), so this is a property of the stock-reward teacher that the spiking student copied, not
something spiking added; it still fails the pre-set gate.
