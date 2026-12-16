# I9 Step 2 clips (seed 9101 / 9201, first recorded episode k = 0 of each cell, same spawn for every driver)

MuJoCo kinematic replays of the Isaac episodes (`scripts/i9_clips.py`). Per clip: side-view GIF + 6-frame strip
(`<name>.gif`, `_strip.png`) and a top-down GIF + strip with the base trail and a yellow heading arrow (`_top.gif`,
`_top_strip.png`). Trail figures with heading and yaw rate vs time: `i9s2_9101_flat__fwd06_trails.png`,
`i9s2_9101_flat__yawp05_trails.png`. Numbers: wz mean, rms (wz - command) after 2 s, heading range after removing the
linear trend, foot touch-down rate and 90th-percentile swing clearance (FL, FR, RL, RR). Viewed by me.

| clip | numbers | verdict |
|---|---|---|
| S_star flat fwd06 (straight) | wz -0.016, rms err 0.058, heading range 2.3 deg; swing 5.0 / 7.7 / 7.5 / 6.2 cm | Walks straight at 0.61 m/s in a regular trot, feet lift. The trail looks straight at this scale; the trail figure shows the wobble: heading swings +3.3 to -1.9 deg with sharp yaw-rate spikes (to +-0.15 rad/s, one 0.47 at start), where the teacher's and p_mlp_ref's yaw rate is smooth. Wobble confirmed, gait normal. |
| teacher flat fwd06 | wz -0.013, rms err 0.023, range 0.3 deg | Smooth trot; slow steady heading drift (-3.4 deg over 6 s), no jitter. Reference. |
| p_mlp_ref flat fwd06 | wz -0.005, rms err 0.012, range 0.2 deg | Smooth, straight. FL foot barely leaves the ground in this episode (inherited skimming, as T1C). |
| S_star flat yawp05 (turn in place) | wz +0.37, rms err 0.22; 431 deg in 20 s (teacher 617) | Turns in place, pivoting with small steps (front-right foot planted, as T1C). The yaw rate repeatedly stalls to ~0 and even negative for fractions of a second (trail figure); the under-turn is these stalls, not a uniformly slower turn. Shuffle-turn as in T1C (teacher the same). |
| teacher flat yawp05 | wz +0.55, rms err 0.14 | Turns steadily in place, same pivot pattern. Reference. |
| p_mlp_ref flat yawp05 | wz +0.52, rms err 0.10 | Turns steadily. |
| S_hyb_hipab flat fwd06 (diagnostic: hip abduction from the teacher) | wz -0.010, rms err 0.028, range 0.8 deg | Straight trot, yaw jitter mostly gone. Confirms the hip-abduction channel. |
| S_hyb_hipab flat yawp05 | wz +0.52, 585 deg | Turns steadily like the teacher; stalls gone. |
| S_dither flat fwd06 (diagnostic: 16-copy dither average) | wz -0.013, rms err 0.037 | Straight, smoother than S_star; FL foot does not lift (skims). |
| S_dither flat yawp05 | wz +0.008, 59 deg in 20 s; no foot lifts at all | **Freezes**: turns 59 deg in the first ~4 s, then stands still with all feet planted. The smoothed policy has a stand-still basin. |
| S_int8 flat fwd06 | wz -0.008, rms err 0.055, range 2.1 deg | Same as float S_star: trot, same jitter. |
| S_int8 flat yawp05 | wz +0.37, 427 deg | Same as float S_star: under-turn with stalls. |
