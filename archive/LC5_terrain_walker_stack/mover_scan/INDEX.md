# LC5 follow-up: clips with a real moving-obstacle encounter (descriptive, post hoc)

**Why.** The headline success clip (`../gifs/success_c_sstar_n0_s170000.gif`) was picked by the PLAN §6 rule
"first successful episode". In it the three moving cylinders stay in the far corner and never come near the robot,
so the clip shows nothing about movers (spotted by the user, 15 Dec).

**What.** `scripts/lc5_mover_scan.py` replays the first 120 logged successful S_star nominal episodes (net 0) and
logs, every decision, the distance from the robot to the nearest mover (minus 0.4 m cylinder radius and a 0.35 m
robot half-length, so slightly negative = brushed past). Every replay matched its logged outcome (120/120 reached,
same times). This is not a new evaluation; it only selects clips.

**How often movers matter in successful runs** (nearest mover, approximate surface gap):
< 0.25 m in 18 %, < 0.5 m in 33 %, < 1 m in 67 %, < 2 m in 92 % (median 0.67 m). In the full evaluation,
moving-cylinder hits are S_star's main failure: 14.5 % of nominal episodes (README, table 1).

| clip | outcome (replay = logged) | verdict (EYE, from the 6-frame strip) |
|---|---|---|
| `mover_c_sstar_n0_s170039.gif` | reached 8.44 s | A mover drifts into the corridor to the goal. S_star squeezes past it with a small left jog, almost brushing it (~7.9 s). Mostly a timing pass, not a clear dodge. |
| `mover_b_l9_n0_s170039.gif` | **dynamic collision 7.68 s** | Same seed, same mover. L9 is slower, arrives when the mover fills the gap, and is hit. |
| `mover_c_sstar_n0_s170010.gif` | reached 18.92 s | Clear avoidance: a mover crosses in front at ~4 s, the navigator turns away (hook in the trail), then takes a wide arc around the cluster to the goal. |
| `mover_b_l9_n0_s170010_strip.png` | reached 17.24 s | Same seed with L9, for comparison (GIF kept local only). |

**Honest reading.** The navigator does react to movers (s170010), but part of S_star's edge over L9 on movers
(−5.2 pts moving-collision rate) is simply that it walks faster and gets through gaps before they close (s170039).
The navigator's own moving-obstacle weakness (M12, imitation gap vs the MPC teacher) is unchanged by the walker.

## High-quality versions (user favourites, 15 Dec)
The user picked s170010 (dodge) and s170039 (pass) as favourite clips. `scripts/lc5_render_hq.py` re-runs the same
episodes (outcomes identical: reached 18.92 s / 8.44 s; L9 hit at 7.68 s) at 1280x720 chase + 720x720 map, 25 fps,
with the navigator command, moving cylinders ringed with a 3-s heading arrow, and a live nearest-mover distance.
- MP4 (git-ignored, local only): `media/hq_clips/fav1_dodge_sstar_s170010.mp4`, `fav2_pass_sstar_s170039.mp4`,
  `fav2b_hit_l9_s170039.mp4`.
- Strips (committed): `hq/*_strip.png`. Smaller GIFs in `hq/` are kept local (16 MB each).
- "nearest mover 0.00 m" means the gap went below the rough 0.35 m robot half-length used for the readout; no
  contact was logged (the episode's collision check is MuJoCo contact).
