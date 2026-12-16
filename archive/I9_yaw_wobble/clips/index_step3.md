# I9 Step 3 clips: verdicts (main seed, terrain 9103 / spawn 9203, env 0, flat)

Rendered with `scripts/i9_clips.py --dir assets/t1_terrain/i9/main --tag i9main_9103`. Every arm runs on the same
episode (same terrain, spawn, command). Two cells: `fwd06` (0.6 m/s straight, no turn, 6.4 s) and `yawp05`
(turn in place at +0.5 rad/s, 20 s). Each arm has a side view (`<arm>_flat__<cell>.gif` / `_strip.png`) and a
top-down view with a trail and a heading arrow (`_top.gif` / `_top_strip.png`). The overlays are
`i9main_9103_flat__fwd06_trails.png` and `i9main_9103_flat__yawp05_trails.png` (path, heading, yaw rate).
Metrics come from `clips_i9main_9103.json`. "Swing" is the p90 foot clearance in cm (FL, FR, RL, RR).

**Gait check (PLAN):** FAIL if the robot freezes, falls or moves the wrong way, or on a shuffle exploit
(p90 swing < 50 % of S_star's on at least 2 legs). None of the 12 clips falls.

| arm | cell | numbers | verdict (viewed) |
|---|---|---|---|
| S_star | fwd06 | wz rms err 0.055, heading range 1.7 deg, total -1.8 deg; swing 3.1/5.6/5.7/6.0 | Straight trail with visible small heading oscillation (+2.3 -> -1.5 deg, yaw-rate spikes in the trails plot); normal trot. **Wobble visible; gait OK.** |
| S_star | yawp05 | 446 deg in 20 s (wz 0.384), drift 0.07 m; swing 0.0/3.5/4.1/5.3 | Pivots in place with short steps, as the teacher does, but slower; the yaw rate stalls to about 0 several times (trails plot). **Under-turn visible; gait OK.** |
| teacher | fwd06 | rms 0.023, range 0.3 deg, total -3.4 deg | Smooth, nearly straight; slow steady drift of -3 deg. **Reference.** |
| teacher | yawp05 | 628 deg (wz 0.561), drift 0.08 m | Steady pivot, no stalls. **Reference.** |
| S_ema (a) | fwd06 | rms 0.066, total -9.1 deg; swing 3.0/4.3/6.6/6.9 | Trot looks normal, but the heading drifts steadily to -9 deg (yaw rate about -0.13 rad/s from t = 4 s); the trail curves visibly. **Worse than S_star (slow drift added); gait OK.** |
| S_ema (a) | yawp05 | 412 deg (wz 0.349), drift 0.15 m; swing 5.4/0.0/0.0/9.0 | Slower than S_star, with stalls; FR and RL hardly lift, so it pivots on them and the trail wanders. **FAIL (shuffle rule: 2 legs < 50 % of S_star's swing); under-turn not fixed.** |
| S_pi (b) | fwd06 | rms 0.052, range 2.8 deg, total -1.0 deg; swing 3.9/4.9/6.2/6.1 | Straight; heading ends near 0, but the same small oscillation as S_star remains (one early spike to -0.47 rad/s at t = 0.5 s while the integrator winds up). **Wobble about as S_star; gait OK.** |
| S_pi (b) | yawp05 | 568 deg (wz 0.498), drift 0.07 m; swing 2.3/3.2/0.0/7.1 | Pivots in place at close to the commanded rate (teacher-like); fewer stalls than S_star. RL lift 0 (1 leg; S_star's FL is also 0). **Under-turn fixed; gait OK.** |
| S_ema_pi | fwd06 | rms 0.059, total -0.5 deg; swing 3.5/5.3/7.9/5.4 | Straight, normal trot; small oscillation still present. **Gait OK; wobble about as S_star.** |
| S_ema_pi | yawp05 | 569 deg (wz 0.499), drift **0.53 m**; swing 8.1/2.9/14.0/11.6 | Turns at the commanded rate but walks off its spot in a large loop (0.53 m vs 0.07 for S_star); high, irregular steps (RL 14 cm). **Turns, but sloppy: drifts.** (Not a PLAN failure criterion.) |
| S_carry (c) | fwd06 | rms 0.062, total -9.6 deg; swing 4.3/6.9/6.9/5.4 | Normal trot; heading drifts steadily to -9.5 deg (as S_ema); the trail curves. **No wobble improvement; slow drift added; gait OK.** |
| S_carry (c) | yawp05 | 519 deg (wz 0.452), drift 0.31 m; swing 0.0/4.5/8.2/8.4 | Turns faster than S_star (519 vs 446 deg) but less than S_pi; wanders 0.31 m. FL lift 0, as S_star. **Partial under-turn fix; gait OK.** |

**Summary.** The videos match the numbers:
* No arm removes the straight-line wobble. S_ema and S_carry add a slow heading drift (-9 to -10 deg over 3.9 m against
  the teacher's -3.4 deg).
* The yaw PI (b), alone or with the EMA, restores the turn rate. Alone, it does so without leaving its spot.
* The EMA arm fails the gait rule when turning in place.
* Nothing freezes or falls.

These are single episodes, so they are illustrations only. The statistics are in `../step3_results.md`.
